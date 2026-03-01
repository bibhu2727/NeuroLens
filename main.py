"""
Real-Time AI Attention & Drowsiness Detection System (v2.0)
=============================================================
Main entry point — runs the OpenCV video loop with full detection.

Features:
- EAR-based blink & drowsiness detection (adaptive threshold)
- Head pose attention tracking & scoring
- Phone usage detection (MediaPipe Hands)
- Emotion detection (Face Mesh landmark geometry)
- Productivity score with letter grades
- Voice alerts via TTS
- Session recording to video file
- Session saved to SQLite database
- PDF/CSV report generation
- Email notification (optional)

Usage:
    python main.py
    python main.py --no-voice --no-record

Controls:
    q — Quit and show session summary + generate report
    s — Toggle sound alerts
    v — Toggle voice alerts
    r — Reset stats
"""

import cv2
import sys
import time
import argparse

from detection.detector import DrowsinessDetector
from utils.productivity import calculate_productivity_score, get_grade_color
from analytics.database import save_session
from analytics.report import generate_report, generate_csv_report
from utils.notifications import send_email_notification


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="AI Attention & Drowsiness Detection System"
    )
    parser.add_argument("--no-voice", action="store_true",
                        help="Disable voice alerts (TTS)")
    parser.add_argument("--no-sound", action="store_true",
                        help="Disable all sound alerts")
    parser.add_argument("--no-record", action="store_true",
                        help="Disable session video recording")
    parser.add_argument("--no-calibration", action="store_true",
                        help="Disable adaptive EAR threshold calibration")
    parser.add_argument("--max-faces", type=int, default=1,
                        help="Maximum faces to track (default: 1)")
    parser.add_argument("--no-email", action="store_true",
                        help="Skip email notification on session end")
    return parser.parse_args()


def main():
    """Run the real-time detection system."""
    args = parse_args()

    print("=" * 60)
    print("  AI Attention & Drowsiness Detection System v2.0")
    print("=" * 60)
    print()
    print("Features: EAR | Head Pose | Emotion | Phone | Productivity")
    print()
    print("Controls:")
    print("  [q] Quit  [s] Sound  [v] Voice  [r] Reset")
    print()

    # ── Initialize webcam ───────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera: {actual_w}x{actual_h}")

    # ── Initialize detector ─────────────────────────────────────────────
    record_path = f"session_{int(time.time())}.avi" if not args.no_record else None

    detector = DrowsinessDetector(
        enable_sound=not args.no_sound,
        enable_voice=not args.no_voice,
        max_faces=args.max_faces,
        adaptive_threshold=not args.no_calibration,
        record_session=not args.no_record,
        record_path=record_path,
    )

    if not args.no_calibration:
        print("[CALIBRATION] Keep eyes open for 3 seconds...")
    else:
        print("Starting detection...")
    print()

    # ── FPS tracking ────────────────────────────────────────────────────
    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Lost camera feed.")
                break

            frame = cv2.flip(frame, 1)

            # ── Detection pipeline ──────────────────────────────────────
            frame = detector.process_frame(frame)

            # ── FPS display ─────────────────────────────────────────────
            now = time.time()
            fps = 1.0 / (now - prev_time + 1e-10)
            prev_time = now
            cv2.putText(frame, f"FPS: {int(fps)}", (frame.shape[1] - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                        cv2.LINE_AA)

            # ── Show frame ──────────────────────────────────────────────
            cv2.imshow("AI Attention & Drowsiness Detection v2.0", frame)

            # ── Keyboard input ──────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                detector.enable_sound = not detector.enable_sound
                print(f"Sound: {'ON' if detector.enable_sound else 'OFF'}")
            elif key == ord('v'):
                detector.enable_voice = not detector.enable_voice
                print(f"Voice: {'ON' if detector.enable_voice else 'OFF'}")
            elif key == ord('r'):
                detector.blink_count = 0
                detector.tracker = __import__(
                    'analytics.tracker', fromlist=['SessionTracker']
                ).SessionTracker()
                print("Stats reset.")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

        # ── Generate results ────────────────────────────────────────────
        summary = detector.get_session_summary()
        productivity = calculate_productivity_score(summary)

        detector.release()

        # ── Print summary ───────────────────────────────────────────────
        print()
        print("=" * 60)
        print("  SESSION SUMMARY")
        print("=" * 60)
        print(f"  Duration:           {summary['session_duration']}s")
        print(f"  Total Blinks:       {summary['total_blinks']}")
        print(f"  Blinks/min:         {summary['blinks_per_minute']}")
        print(f"  Avg Attention:      {summary['avg_attention_score']}%")
        print(f"  Avg EAR:            {summary['avg_ear']}")
        print(f"  Focused Time:       {summary['focused_time']}s")
        print(f"  Inattentive Time:   {summary['inattentive_time']}s")
        print(f"  Drowsy Time:        {summary['drowsy_time']}s")
        print(f"  Drowsy Episodes:    {summary['drowsy_episodes']}")
        print(f"  Phone Time:         {summary['phone_time']}s")
        print(f"  Phone Episodes:     {summary['phone_episodes']}")
        print(f"  Focus Percentage:   {summary['focus_percentage']}%")
        print()
        print(f"  PRODUCTIVITY SCORE: {productivity['score']}/100")
        print(f"  GRADE:              {productivity['grade']}")
        print()
        print("  Feedback:")
        for tip in productivity['feedback']:
            print(f"    {tip}")
        print("=" * 60)

        # ── Save to database ────────────────────────────────────────────
        try:
            history = detector.tracker.get_history()
            session_id = save_session(summary, productivity, history)
            print(f"\n[SAVED] Session #{session_id} saved to database.")
        except Exception as e:
            print(f"[WARNING] Could not save to database: {e}")

        # ── Generate reports ────────────────────────────────────────────
        try:
            report_path = generate_report(summary, productivity)
            csv_path = generate_csv_report(summary, productivity)
            print(f"[REPORT] Text report: {report_path}")
            print(f"[REPORT] CSV report:  {csv_path}")
        except Exception as e:
            print(f"[WARNING] Could not generate report: {e}")

        # ── Send email notification ─────────────────────────────────────
        if not args.no_email:
            try:
                send_email_notification(summary, productivity)
            except Exception as e:
                print(f"[WARNING] Email notification failed: {e}")

        if record_path and not args.no_record:
            print(f"[RECORDING] Session video: {record_path}")


if __name__ == "__main__":
    main()
