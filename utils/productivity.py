"""
Productivity Score Algorithm
=============================
Combines multiple detection signals into a single weighted productivity
score with a letter grade (A+ to F).

Signals used:
- Attention score (head pose + eye openness)
- Drowsiness state and episodes
- Phone usage state and episodes
- Blink rate (unusual rates indicate fatigue)
- Focus vs inattentive time ratio

The algorithm produces a 0-100 score and maps it to a letter grade.
"""


# ── Grade thresholds ────────────────────────────────────────────────────────
GRADE_MAP = [
    (95, "A+"), (90, "A"), (85, "A-"),
    (80, "B+"), (75, "B"), (70, "B-"),
    (65, "C+"), (60, "C"), (55, "C-"),
    (50, "D+"), (45, "D"), (40, "D-"),
    (0, "F"),
]

# ── Weight configuration ───────────────────────────────────────────────────
WEIGHTS = {
    "attention": 0.30,       # Base attention score weight
    "focus_ratio": 0.25,     # Focus time / total time
    "drowsy_penalty": 0.20,  # Penalty for drowsiness
    "phone_penalty": 0.15,   # Penalty for phone usage
    "blink_health": 0.10,    # Blink rate in healthy range
}

# Healthy blink rate: 15-20 per minute (too low = staring, too high = fatigue)
HEALTHY_BLINK_MIN = 10
HEALTHY_BLINK_MAX = 25


def calculate_productivity_score(session_summary: dict) -> dict:
    """
    Calculate a weighted productivity score from session analytics.

    Parameters
    ----------
    session_summary : dict
        Output from SessionTracker.get_summary().

    Returns
    -------
    dict
        Keys:
        - score: float (0-100)
        - grade: str (A+ to F)
        - breakdown: dict of component scores
        - feedback: list of str suggestions
    """
    # ── Component 1: Average attention score (0-100) ────────────────────
    attention_score = session_summary.get("avg_attention_score", 0)

    # ── Component 2: Focus ratio (0-100) ────────────────────────────────
    focused = session_summary.get("focused_time", 0)
    total = (
        focused +
        session_summary.get("inattentive_time", 0) +
        session_summary.get("drowsy_time", 0) +
        session_summary.get("phone_time", 0)
    )
    focus_ratio_score = (focused / total * 100) if total > 0 else 0

    # ── Component 3: Drowsiness penalty (100 = no drowsiness) ──────────
    drowsy_time = session_summary.get("drowsy_time", 0)
    drowsy_episodes = session_summary.get("drowsy_episodes", 0)
    duration = session_summary.get("session_duration", 1)

    drowsy_ratio = drowsy_time / duration if duration > 0 else 0
    drowsy_score = max(0, 100 - (drowsy_ratio * 300) - (drowsy_episodes * 10))

    # ── Component 4: Phone usage penalty (100 = no phone) ──────────────
    phone_time = session_summary.get("phone_time", 0)
    phone_episodes = session_summary.get("phone_episodes", 0)

    phone_ratio = phone_time / duration if duration > 0 else 0
    phone_score = max(0, 100 - (phone_ratio * 300) - (phone_episodes * 8))

    # ── Component 5: Blink health (100 = healthy range) ────────────────
    bpm = session_summary.get("blinks_per_minute", 15)
    if HEALTHY_BLINK_MIN <= bpm <= HEALTHY_BLINK_MAX:
        blink_score = 100
    elif bpm < HEALTHY_BLINK_MIN:
        blink_score = max(0, 100 - (HEALTHY_BLINK_MIN - bpm) * 10)
    else:
        blink_score = max(0, 100 - (bpm - HEALTHY_BLINK_MAX) * 10)

    # ── Weighted final score ───────────────────────────────────────────
    final_score = (
        attention_score * WEIGHTS["attention"] +
        focus_ratio_score * WEIGHTS["focus_ratio"] +
        drowsy_score * WEIGHTS["drowsy_penalty"] +
        phone_score * WEIGHTS["phone_penalty"] +
        blink_score * WEIGHTS["blink_health"]
    )
    final_score = max(0, min(100, final_score))

    # ── Letter grade ───────────────────────────────────────────────────
    grade = "F"
    for threshold, letter in GRADE_MAP:
        if final_score >= threshold:
            grade = letter
            break

    # ── Feedback suggestions ───────────────────────────────────────────
    feedback = _generate_feedback(
        attention_score, focus_ratio_score, drowsy_score,
        phone_score, blink_score, session_summary
    )

    breakdown = {
        "attention": round(attention_score, 1),
        "focus_ratio": round(focus_ratio_score, 1),
        "drowsy_penalty": round(drowsy_score, 1),
        "phone_penalty": round(phone_score, 1),
        "blink_health": round(blink_score, 1),
    }

    return {
        "score": round(final_score, 1),
        "grade": grade,
        "breakdown": breakdown,
        "feedback": feedback,
    }


def _generate_feedback(attention: float, focus: float, drowsy: float,
                       phone: float, blink: float, summary: dict) -> list:
    """Generate personalized feedback based on component scores."""
    feedback = []

    if attention < 60:
        feedback.append("💡 Try to face the screen directly — your head was often turned away.")
    if focus < 50:
        feedback.append("🎯 Your focus time was low. Try shorter focus sessions (25 min Pomodoro).")
    if drowsy < 70:
        feedback.append("😴 You showed signs of drowsiness. Consider taking a break or getting fresh air.")
    if phone < 70:
        feedback.append("📱 Phone usage was detected frequently. Keep your phone out of reach.")
    if blink < 70:
        bpm = summary.get("blinks_per_minute", 0)
        if bpm < HEALTHY_BLINK_MIN:
            feedback.append("👁️ You're blinking less than normal. Remember to blink to avoid eye strain.")
        else:
            feedback.append("👁️ High blink rate detected — possible eye fatigue. Rest your eyes.")

    if not feedback:
        feedback.append("🌟 Excellent session! Keep up the great focus.")

    return feedback


def get_grade_color(grade: str) -> str:
    """Return a hex color for the grade for UI display."""
    if grade.startswith("A"):
        return "#38a169"  # Green
    elif grade.startswith("B"):
        return "#3182ce"  # Blue
    elif grade.startswith("C"):
        return "#d69e2e"  # Yellow
    elif grade.startswith("D"):
        return "#dd6b20"  # Orange
    else:
        return "#e53e3e"  # Red
