"""
Streamlit Analytics Dashboard (v2.0)
======================================
Full-featured dashboard for the AI Attention & Drowsiness Detection System.

Features:
- Live webcam feed with detection overlays
- Real-time metrics (EAR, blinks, attention, emotion, phone, productivity)
- Time-series charts (attention score, EAR over time)
- Productivity score with letter grade and feedback
- Pomodoro timer integration
- Multi-session history from SQLite database
- Session report download (text/CSV)
- Session comparison over time

Usage:
    streamlit run dashboard.py
    python -m streamlit run dashboard.py
"""

import streamlit as st
import cv2
import numpy as np
import time
import pandas as pd

from detection.detector import DrowsinessDetector
from utils.productivity import calculate_productivity_score, get_grade_color
from utils.pomodoro import PomodoroTimer
from analytics.database import save_session, get_all_sessions, get_weekly_stats
from analytics.report import generate_report, generate_csv_report


# ── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Attention & Drowsiness Monitor v2.0",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px; padding: 15px;
        backdrop-filter: blur(10px);
    }
    [data-testid="stMetricLabel"] { color: #a0aec0 !important; font-size: 0.85rem !important; }
    [data-testid="stMetricValue"] { color: #e2e8f0 !important; font-size: 1.6rem !important; font-weight: 700 !important; }
    h1, h2, h3 { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    .grade-card {
        text-align: center; padding: 20px; border-radius: 16px;
        margin: 10px 0; font-weight: 700;
    }
    .status-card { padding: 12px 20px; border-radius: 10px;
        text-align: center; font-weight: 700; font-size: 1.1rem; margin: 10px 0; }
    .status-alert { background: linear-gradient(135deg, #38a169, #2f855a); color: white; }
    .status-drowsy { background: linear-gradient(135deg, #e53e3e, #c53030); color: white;
        animation: pulse 1s ease-in-out infinite alternate; }
    .status-phone { background: linear-gradient(135deg, #dd6b20, #c05621); color: white; }
    @keyframes pulse { from { opacity: 0.8; } to { opacity: 1; } }
    .pomodoro-timer { text-align: center; font-size: 3rem; font-weight: 700;
        color: #e2e8f0; padding: 10px; font-family: monospace; }
</style>
""", unsafe_allow_html=True)


def init_state():
    """Set up session state."""
    defaults = {
        "detector": None, "running": False, "cap": None,
        "pomodoro": PomodoroTimer(), "page": "live"
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def sidebar():
    """Sidebar with settings and navigation."""
    with st.sidebar:
        st.markdown("## 🧭 Navigation")
        page = st.radio("", ["🔴 Live Detection", "📊 Session History",
                              "🍅 Pomodoro Timer"],
                        label_visibility="collapsed")
        st.session_state.page = page

        st.markdown("---")
        st.markdown("## ⚙️ Settings")

        ear_threshold = st.slider("EAR Threshold", 0.15, 0.35, 0.22, 0.01)
        drowsy_frames = st.slider("Drowsy Frames", 10, 60, 30, 5)
        enable_sound = st.checkbox("Sound Alerts", True)
        enable_voice = st.checkbox("Voice Alerts (TTS)", True)
        adaptive = st.checkbox("Adaptive Calibration", True)
        max_faces = st.slider("Max Faces", 1, 4, 1)
        record = st.checkbox("Record Session", False)

        st.markdown("---")
        st.markdown("## 📊 Quick Stats")
        try:
            weekly = get_weekly_stats()
            st.metric("Sessions This Week", weekly.get("total_sessions", 0))
            st.metric("Avg Productivity",
                      f"{weekly.get('avg_productivity', 0):.0f}/100")
        except Exception:
            st.info("No session history yet.")

        return {
            "ear_threshold": ear_threshold, "drowsy_frames": drowsy_frames,
            "enable_sound": enable_sound, "enable_voice": enable_voice,
            "adaptive": adaptive, "max_faces": max_faces, "record": record,
        }


def render_metrics(summary, productivity=None):
    """Render metrics row."""
    cols = st.columns(7)
    labels = [
        ("Total Blinks", summary["total_blinks"]),
        ("Blinks/min", summary["blinks_per_minute"]),
        ("Avg Attention", f"{summary['avg_attention_score']}%"),
        ("Focus %", f"{summary['focus_percentage']}%"),
        ("Drowsy Eps", summary["drowsy_episodes"]),
        ("📱 Phone Eps", summary.get("phone_episodes", 0)),
    ]
    if productivity:
        labels.append(("Grade", f"{productivity['grade']} ({productivity['score']})"))
    else:
        labels.append(("Duration", f"{summary['session_duration']}s"))

    for col, (label, val) in zip(cols, labels):
        with col:
            st.metric(label, val)


def render_charts(history):
    """Time-series charts."""
    if not history or len(history) < 5:
        st.info("📊 Charts appear after enough data is collected...")
        return

    df = pd.DataFrame(history)
    df["time_seconds"] = df["elapsed"].round(1)
    if len(df) > 500:
        df = df.tail(500)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 📈 Attention Score")
        st.line_chart(df.set_index("time_seconds")["attention_score"],
                      color="#667eea")
    with c2:
        st.markdown("### 👁️ Eye Aspect Ratio")
        st.line_chart(df.set_index("time_seconds")["ear"], color="#48bb78")


def render_breakdown(summary):
    """Session duration breakdown."""
    st.markdown("### ⏱️ Duration Breakdown")
    cols = st.columns(5)
    items = [
        ("Session", f"{summary['session_duration']}s"),
        ("Focused", f"{summary['focused_time']}s"),
        ("Inattentive", f"{summary['inattentive_time']}s"),
        ("Drowsy", f"{summary['drowsy_time']}s"),
        ("📱 Phone", f"{summary.get('phone_time', 0)}s"),
    ]
    for col, (label, val) in zip(cols, items):
        with col:
            st.metric(label, val)

    focus_pct = summary["focus_percentage"] / 100
    st.progress(min(focus_pct, 1.0), text=f"Focus: {summary['focus_percentage']}%")


def render_productivity(productivity):
    """Render productivity score card."""
    grade = productivity["grade"]
    score = productivity["score"]
    color = get_grade_color(grade)
    feedback = productivity.get("feedback", [])

    st.markdown(f"""
    <div class="grade-card" style="background: linear-gradient(135deg, {color}88, {color}44);
         border: 2px solid {color};">
        <div style="font-size: 3rem; color: white;">{grade}</div>
        <div style="font-size: 1.5rem; color: white; opacity: 0.9;">{score}/100</div>
        <div style="font-size: 0.9rem; color: white; opacity: 0.7;">Productivity Score</div>
    </div>
    """, unsafe_allow_html=True)

    if feedback:
        st.markdown("### 💡 Feedback")
        for tip in feedback:
            st.markdown(f"- {tip}")


def page_live(settings):
    """Live detection page."""
    st.markdown("# 👁️ AI Attention & Drowsiness Monitor v2.0")
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        start = st.button("▶️ Start Detection", use_container_width=True,
                          type="primary")
    with c2:
        stop = st.button("⏹️ Stop Detection", use_container_width=True)

    if start:
        st.session_state.running = True
        st.session_state.detector = DrowsinessDetector(
            ear_threshold=settings["ear_threshold"],
            drowsy_frames=settings["drowsy_frames"],
            enable_sound=settings["enable_sound"],
            enable_voice=settings["enable_voice"],
            adaptive_threshold=settings["adaptive"],
            max_faces=settings["max_faces"],
            record_session=settings["record"],
        )
        st.session_state.cap = cv2.VideoCapture(0)
        if not st.session_state.cap.isOpened():
            st.error("❌ Could not open webcam.")
            st.session_state.running = False
            return

    if stop and st.session_state.running:
        st.session_state.running = False
        if st.session_state.cap:
            st.session_state.cap.release()

        if st.session_state.detector:
            det = st.session_state.detector
            summary = det.get_session_summary()
            productivity = calculate_productivity_score(summary)

            st.markdown("## 📋 Session Complete!")

            # Productivity grade
            render_productivity(productivity)
            render_metrics(summary, productivity)
            render_breakdown(summary)

            history = det.tracker.get_history()
            render_charts(history)

            # Save to database
            try:
                sid = save_session(summary, productivity, history)
                st.success(f"✅ Session #{sid} saved to database!")
            except Exception as e:
                st.warning(f"Could not save: {e}")

            # Generate reports
            try:
                rpt = generate_report(summary, productivity)
                csv = generate_csv_report(summary, productivity)
                c1, c2 = st.columns(2)
                with c1:
                    with open(rpt, "r") as f:
                        st.download_button("📄 Download Report",
                                           f.read(), file_name="session_report.txt",
                                           use_container_width=True)
                with c2:
                    with open(csv, "r") as f:
                        st.download_button("📊 Download CSV",
                                           f.read(), file_name="session_data.csv",
                                           use_container_width=True)
            except Exception:
                pass

            det.release()
            st.session_state.detector = None
        return

    # ── Live loop ───────────────────────────────────────────────────────
    if st.session_state.running and st.session_state.cap:
        status_ph = st.empty()
        video_ph = st.empty()
        metrics_ph = st.empty()
        prod_ph = st.empty()
        charts_ph = st.empty()
        breakdown_ph = st.empty()

        det = st.session_state.detector
        cap = st.session_state.cap
        fc = 0

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Camera feed lost!")
                break

            frame = cv2.flip(frame, 1)
            frame = det.process_frame(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Status banner
            if det.is_drowsy:
                status_ph.markdown(
                    '<div class="status-card status-drowsy">'
                    '⚠️ DROWSINESS DETECTED</div>',
                    unsafe_allow_html=True)
            elif det.is_using_phone:
                status_ph.markdown(
                    '<div class="status-card status-phone">'
                    '📱 PHONE USAGE DETECTED</div>',
                    unsafe_allow_html=True)
            else:
                status_ph.markdown(
                    '<div class="status-card status-alert">'
                    f'✅ Alert — {det.current_emotion_emoji} {det.current_emotion}</div>',
                    unsafe_allow_html=True)

            video_ph.image(rgb, channels="RGB", use_column_width=True)

            fc += 1
            if fc % 10 == 0:
                summary = det.get_session_summary()
                productivity = calculate_productivity_score(summary)
                with metrics_ph.container():
                    render_metrics(summary, productivity)
                with prod_ph.container():
                    cols = st.columns([1, 2])
                    with cols[0]:
                        grade = productivity["grade"]
                        color = get_grade_color(grade)
                        st.markdown(f"""
                        <div class="grade-card" style="background: {color}44;
                             border: 2px solid {color}; padding: 10px;">
                            <span style="font-size: 2rem; color: white;">{grade}</span>
                            <span style="color: white; opacity: 0.8;"> {productivity['score']}/100</span>
                        </div>
                        """, unsafe_allow_html=True)
                    with cols[1]:
                        for tip in productivity.get("feedback", [])[:2]:
                            st.caption(tip)

            if fc % 30 == 0:
                with charts_ph.container():
                    render_charts(det.tracker.get_history())
                with breakdown_ph.container():
                    render_breakdown(det.get_session_summary())

            time.sleep(0.03)

    else:
        # Welcome screen
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px;
                    background: rgba(255,255,255,0.03); border-radius: 16px;
                    border: 1px solid rgba(255,255,255,0.08); margin: 20px 0;">
            <h2 style="color: #e2e8f0;">👋 Welcome to AI Attention Monitor v2.0</h2>
            <p style="color: #a0aec0; font-size: 1.1rem;">
                Click <b>▶️ Start Detection</b> to begin.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔧 Features")
        cols = st.columns(4)
        features = [
            ("👁️ Blink & Drowsiness", "EAR-based with adaptive calibration"),
            ("🎯 Attention & Emotion", "Head pose + emotion classification"),
            ("📱 Phone Detection", "Alerts on sustained phone usage"),
            ("🏆 Productivity Score", "Letter grade with A+ to F feedback"),
        ]
        for col, (title, desc) in zip(cols, features):
            with col:
                st.markdown(f"**{title}**\n\n{desc}")


def page_history():
    """Session history page."""
    st.markdown("# 📊 Session History")
    st.markdown("---")

    try:
        sessions = get_all_sessions(limit=50)
    except Exception:
        sessions = []

    if not sessions:
        st.info("No sessions recorded yet. Run a detection session first!")
        return

    # Weekly summary
    weekly = get_weekly_stats()
    cols = st.columns(4)
    weekly_items = [
        ("Sessions This Week", weekly.get("total_sessions", 0)),
        ("Avg Productivity", f"{weekly.get('avg_productivity', 0):.0f}/100"),
        ("Total Focus Time", f"{weekly.get('total_focus_time', 0):.0f}s"),
        ("Avg Focus %", f"{weekly.get('avg_focus_percentage', 0):.0f}%"),
    ]
    for col, (label, val) in zip(cols, weekly_items):
        with col:
            st.metric(label, val)

    st.markdown("---")

    # Sessions table
    df = pd.DataFrame(sessions)
    display_cols = [
        "id", "start_time", "duration_seconds", "productivity_score",
        "grade", "total_blinks", "focus_percentage",
        "drowsy_episodes", "phone_episodes"
    ]
    available = [c for c in display_cols if c in df.columns]
    st.dataframe(df[available], use_container_width=True)

    # Productivity trend chart
    if "productivity_score" in df.columns and len(df) > 1:
        st.markdown("### 📈 Productivity Trend")
        chart_df = df[["start_time", "productivity_score"]].copy()
        chart_df = chart_df.iloc[::-1]  # chronological order
        st.line_chart(chart_df.set_index("start_time")["productivity_score"],
                      color="#667eea")


def page_pomodoro():
    """Pomodoro timer page."""
    st.markdown("# 🍅 Pomodoro Timer")
    st.markdown("---")

    pom = st.session_state.pomodoro

    cols = st.columns(3)
    with cols[0]:
        if st.button("🍅 Start Focus", use_container_width=True, type="primary"):
            pom.start_focus()
    with cols[1]:
        if st.button("☕ Start Break", use_container_width=True):
            pom.start_break()
    with cols[2]:
        if st.button("⏹️ Stop", use_container_width=True):
            pom.stop()

    status = pom.update()
    timer_ph = st.empty()
    info_ph = st.empty()

    emoji = pom.get_status_emoji()
    label = pom.get_status_label()

    timer_ph.markdown(f"""
    <div style="text-align: center; padding: 40px;
                background: rgba(255,255,255,0.05); border-radius: 16px;
                border: 1px solid rgba(255,255,255,0.1); margin: 20px 0;">
        <div style="font-size: 1.5rem; color: #a0aec0;">{emoji} {label}</div>
        <div class="pomodoro-timer">{status['time_remaining_str']}</div>
        <div style="color: #718096;">Completed: {status['completed']} 🍅</div>
    </div>
    """, unsafe_allow_html=True)

    if status["state"] == "focus":
        info_ph.info("🎯 Stay focused! Detection is recommended during focus sessions.")
    elif status["state"] in ("short_break", "long_break"):
        info_ph.success("☕ Take a break! Stretch and rest your eyes.")
    else:
        info_ph.markdown("Click **🍅 Start Focus** to begin a 25-minute Pomodoro session.")

    # Auto-refresh for timer
    if status["state"] != "idle":
        time.sleep(1)
        st.rerun()


def main():
    """Main dashboard."""
    init_state()
    settings = sidebar()

    page = st.session_state.page

    if "Live" in page:
        page_live(settings)
    elif "History" in page:
        page_history()
    elif "Pomodoro" in page:
        page_pomodoro()


if __name__ == "__main__":
    main()
