"""
Drowsiness & Attention Detector Engine (v2.0)
===============================================
Enhanced detection engine with:
- Face Mesh landmark detection (multi-person support)
- EAR-based blink and drowsiness detection
- Head pose estimation and attention scoring
- Phone usage detection (MediaPipe Hands)
- Emotion detection (landmark geometry)
- Adaptive EAR threshold calibration
- Voice alerts via TTS
- Session recording
- Productivity scoring with letter grades
"""

import cv2
import numpy as np
import mediapipe as mp
import time

from utils.ear import (
    calculate_average_ear, is_blinking, extract_eye_landmarks,
    LEFT_EYE_INDICES, RIGHT_EYE_INDICES,
    EAR_THRESHOLD, CONSEC_FRAMES_BLINK, CONSEC_FRAMES_DROWSY
)
from utils.head_pose import (
    estimate_head_pose, get_attention_direction, calculate_attention_score
)
from utils.alerts import (
    draw_alert, draw_metrics, draw_eye_contours, play_alert_sound,
    COLOR_RED, COLOR_GREEN, COLOR_YELLOW, COLOR_ORANGE
)
from utils.phone_detector import PhoneDetector
from utils.emotion import EmotionDetector
from utils.productivity import calculate_productivity_score
from analytics.tracker import SessionTracker


# ── Adaptive threshold calibration ─────────────────────────────────────────
CALIBRATION_FRAMES = 90   # ~3 seconds at 30fps


class DrowsinessDetector:
    """
    Real-time drowsiness, attention, emotion, and phone detection engine.

    Enhanced with adaptive EAR calibration, multi-person support,
    emotion detection, voice alerts, and session recording.
    """

    def __init__(self, ear_threshold: float = EAR_THRESHOLD,
                 blink_frames: int = CONSEC_FRAMES_BLINK,
                 drowsy_frames: int = CONSEC_FRAMES_DROWSY,
                 enable_sound: bool = True,
                 enable_voice: bool = True,
                 max_faces: int = 1,
                 adaptive_threshold: bool = True,
                 record_session: bool = False,
                 record_path: str = None):
        """
        Initialize the detector.

        Parameters
        ----------
        ear_threshold : float
            Default EAR threshold (overridden if adaptive_threshold=True).
        blink_frames : int
            Min consecutive frames for a blink.
        drowsy_frames : int
            Consecutive frames to trigger drowsiness alert.
        enable_sound : bool
            Enable beep sound alerts.
        enable_voice : bool
            Enable TTS voice alerts (requires pyttsx3).
        max_faces : int
            Maximum number of faces to track (1 = single person, >1 = multi).
        adaptive_threshold : bool
            Auto-calibrate EAR threshold from first few seconds.
        record_session : bool
            Record the annotated session to a video file.
        record_path : str
            Path for the recorded video file.
        """
        # ── Configuration ───────────────────────────────────────────────
        self.ear_threshold = ear_threshold
        self.blink_frames = blink_frames
        self.drowsy_frames = drowsy_frames
        self.enable_sound = enable_sound
        self.enable_voice = enable_voice
        self.max_faces = max_faces
        self.adaptive_threshold = adaptive_threshold

        # ── State tracking ──────────────────────────────────────────────
        self.blink_count = 0
        self.consecutive_frames = 0
        self.is_drowsy = False
        self.is_using_phone = False
        self.current_ear = 0.0
        self.current_direction = "N/A"
        self.current_attention_score = 0
        self.current_emotion = "Neutral"
        self.current_emotion_emoji = "😐"

        # ── Adaptive calibration ────────────────────────────────────────
        self._calibration_ears = []
        self._calibrated = False
        self._calibrating = adaptive_threshold

        # ── Sound/voice cooldown ────────────────────────────────────────
        self._last_sound_time = 0
        self._sound_cooldown = 3.0

        # ── TTS engine (lazy init) ──────────────────────────────────────
        self._tts_engine = None
        if enable_voice:
            try:
                import pyttsx3
                self._tts_engine = pyttsx3.init()
                self._tts_engine.setProperty('rate', 160)
                self._tts_engine.setProperty('volume', 0.9)
            except Exception:
                self._tts_engine = None

        # ── MediaPipe Face Mesh ─────────────────────────────────────────
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # ── Sub-detectors ───────────────────────────────────────────────
        self.phone_detector = PhoneDetector()
        self.emotion_detector = EmotionDetector()

        # ── Analytics ───────────────────────────────────────────────────
        self.tracker = SessionTracker()

        # ── Session recording ───────────────────────────────────────────
        self.record_session = record_session
        self._video_writer = None
        if record_session:
            self._record_path = record_path or f"session_{int(time.time())}.avi"

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single video frame through the full detection pipeline.

        Returns the frame with all overlays drawn.
        """
        h, w = frame.shape[:2]

        # Convert BGR → RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True

        if results.multi_face_landmarks:
            # Process each detected face (supports multi-person)
            for face_idx, face_landmarks in enumerate(results.multi_face_landmarks):
                frame = self._process_face(
                    frame, rgb_frame, face_landmarks, w, h, face_idx
                )
        else:
            draw_alert(frame, "No face detected — Please face the camera",
                       COLOR_YELLOW, "top")
            self.tracker.update(
                blink=False, attention_score=0, direction="No Face",
                ear=0.0, is_drowsy=False, is_using_phone=False
            )

        # Initialize video writer on first frame
        if self.record_session and self._video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self._video_writer = cv2.VideoWriter(
                self._record_path, fourcc, 20.0, (w, h)
            )

        # Write frame to recording
        if self._video_writer is not None:
            self._video_writer.write(frame)

        return frame

    def _process_face(self, frame: np.ndarray, rgb_frame: np.ndarray,
                      face_landmarks, w: int, h: int,
                      face_idx: int) -> np.ndarray:
        """Process detections for a single face."""

        # ── 1. Extract eye landmarks ────────────────────────────────────
        left_eye = extract_eye_landmarks(
            face_landmarks, w, h, LEFT_EYE_INDICES
        )
        right_eye = extract_eye_landmarks(
            face_landmarks, w, h, RIGHT_EYE_INDICES
        )

        # ── 2. Calculate EAR ────────────────────────────────────────────
        self.current_ear = calculate_average_ear(left_eye, right_eye)

        # ── 3. Adaptive calibration ─────────────────────────────────────
        if self._calibrating and not self._calibrated:
            self._calibration_ears.append(self.current_ear)
            if len(self._calibration_ears) >= CALIBRATION_FRAMES:
                baseline_ear = np.mean(self._calibration_ears)
                # Set threshold at 75% of baseline open-eye EAR
                self.ear_threshold = round(baseline_ear * 0.75, 3)
                self._calibrated = True
                print(f"[CALIBRATION] Adaptive EAR threshold: {self.ear_threshold} "
                      f"(baseline: {baseline_ear:.3f})")

            # Show calibration progress
            progress = len(self._calibration_ears) / CALIBRATION_FRAMES * 100
            draw_alert(frame, f"Calibrating... Keep eyes open ({progress:.0f}%)",
                       (200, 200, 0), "top")
            return frame

        # ── 4. Blink & drowsiness detection ─────────────────────────────
        blink_detected = False
        if is_blinking(self.current_ear, self.ear_threshold):
            self.consecutive_frames += 1
            if self.consecutive_frames >= self.drowsy_frames:
                self.is_drowsy = True
                self._trigger_alert("drowsy")
        else:
            if self.blink_frames <= self.consecutive_frames < self.drowsy_frames:
                self.blink_count += 1
                blink_detected = True
            self.consecutive_frames = 0
            self.is_drowsy = False

        # ── 5. Head pose estimation ─────────────────────────────────────
        try:
            yaw, pitch, roll = estimate_head_pose(face_landmarks, frame.shape)
            self.current_direction = get_attention_direction(yaw, pitch)
        except Exception:
            self.current_direction = "Unknown"

        # ── 6. Phone usage detection ────────────────────────────────────
        # Only run for primary face (face_idx == 0)
        if face_idx == 0:
            self.is_using_phone = self.phone_detector.detect(
                rgb_frame, face_landmarks, w, h
            )

        # ── 7. Emotion detection ────────────────────────────────────────
        self.current_emotion, _ = self.emotion_detector.detect(
            face_landmarks, w, h
        )
        self.current_emotion_emoji = self.emotion_detector.get_emoji()

        # ── 8. Attention score ──────────────────────────────────────────
        self.current_attention_score = calculate_attention_score(
            self.current_direction, self.current_ear
        )
        if self.is_using_phone:
            self.current_attention_score = max(
                0, self.current_attention_score - 40
            )

        # ── 9. Draw overlays ───────────────────────────────────────────
        contour_color = COLOR_RED if self.is_drowsy else COLOR_GREEN
        draw_eye_contours(frame, left_eye, right_eye, contour_color)

        status = "DROWSY" if self.is_drowsy else "ALERT"
        phone_status = "IN USE" if self.is_using_phone else "None"
        metrics = {
            "EAR": self.current_ear,
            "Threshold": self.ear_threshold,
            "Blinks": self.blink_count,
            "Direction": self.current_direction,
            "Emotion": f"{self.current_emotion_emoji} {self.current_emotion}",
            "Attention": f"{self.current_attention_score}%",
            "Phone": phone_status,
            "Status": status,
        }

        # Offset metrics panel for multi-person
        draw_metrics(frame, metrics)

        # Alert banners
        if self.is_drowsy:
            draw_alert(frame, "⚠ DROWSINESS DETECTED — WAKE UP! ⚠",
                       COLOR_RED, "top")
        elif self.is_using_phone:
            draw_alert(frame, "⚠ PHONE USAGE DETECTED — PUT IT DOWN! ⚠",
                       COLOR_ORANGE, "top")
            self._trigger_alert("phone")

        if (self.current_direction != "Focused" and
                not self.is_drowsy and not self.is_using_phone):
            draw_alert(frame, f"Attention: {self.current_direction}",
                       COLOR_YELLOW, "bottom")

        # ── 10. Update analytics ────────────────────────────────────────
        self.tracker.update(
            blink=blink_detected,
            attention_score=self.current_attention_score,
            direction=self.current_direction,
            ear=self.current_ear,
            is_drowsy=self.is_drowsy,
            is_using_phone=self.is_using_phone
        )

        return frame

    def _trigger_alert(self, alert_type: str = "drowsy"):
        """Trigger audio/voice alert with cooldown."""
        current_time = time.time()
        if current_time - self._last_sound_time < self._sound_cooldown:
            return

        self._last_sound_time = current_time

        # Voice alert
        if self.enable_voice and self._tts_engine:
            try:
                messages = {
                    "drowsy": "Wake up! You seem drowsy. Take a break.",
                    "phone": "Phone detected. Please put it away and focus.",
                }
                msg = messages.get(alert_type, "Stay focused!")
                self._tts_engine.say(msg)
                self._tts_engine.runAndWait()
            except Exception:
                pass

        # Beep fallback
        elif self.enable_sound:
            play_alert_sound()

    def get_session_summary(self) -> dict:
        """Get the complete session analytics summary."""
        return self.tracker.get_summary()

    def get_productivity_score(self) -> dict:
        """Calculate productivity score from current session data."""
        summary = self.get_session_summary()
        return calculate_productivity_score(summary)

    def release(self):
        """Release all resources."""
        self.face_mesh.close()
        self.phone_detector.release()
        if self._video_writer is not None:
            self._video_writer.release()
        if self._tts_engine:
            try:
                self._tts_engine.stop()
            except Exception:
                pass
