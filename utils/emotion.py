"""
Emotion Detection Module
=========================
Classifies facial emotions using MediaPipe Face Mesh landmark geometry.

Analyzes the spatial relationships between key facial landmarks to
detect emotions without requiring a separate ML model. Uses mouth
openness, eyebrow position, and lip curvature as features.

Detected emotions:
- Happy (smile detected)
- Sad (mouth corners down, eyebrows low)
- Surprised (mouth open wide, eyebrows raised)
- Confused (asymmetric eyebrows)
- Neutral (default state)
- Stressed (tense jaw, furrowed brows)
"""

import numpy as np


# ── MediaPipe landmark indices for emotion analysis ────────────────────────
# Mouth landmarks
UPPER_LIP_TOP = 13
LOWER_LIP_BOTTOM = 14
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291
UPPER_LIP_CENTER = 0

# Eyebrow landmarks
LEFT_EYEBROW_INNER = 107
LEFT_EYEBROW_OUTER = 70
RIGHT_EYEBROW_INNER = 336
RIGHT_EYEBROW_OUTER = 300

# Eye landmarks (for reference height)
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

# Nose (reference point)
NOSE_TIP = 1

# Chin
CHIN = 152

# Forehead reference
FOREHEAD = 10


class EmotionDetector:
    """
    Detects facial emotions from MediaPipe Face Mesh landmarks.

    Uses geometric ratios between facial features to classify emotions
    without a separate ML model.

    Attributes
    ----------
    current_emotion : str
        The most recently detected emotion.
    emotion_confidence : float
        Confidence score (0-1) of the detection.
    emotion_history : list
        Recent emotion labels for smoothing.
    """

    def __init__(self, smoothing_window: int = 10):
        """
        Parameters
        ----------
        smoothing_window : int
            Number of frames to average for temporal smoothing.
        """
        self.current_emotion = "Neutral"
        self.emotion_confidence = 0.0
        self._history = []
        self._smoothing_window = smoothing_window

    def detect(self, face_landmarks, frame_width: int,
               frame_height: int) -> tuple:
        """
        Detect emotion from face landmarks.

        Parameters
        ----------
        face_landmarks : mediapipe NormalizedLandmarkList
        frame_width : int
        frame_height : int

        Returns
        -------
        tuple of (str, float)
            (emotion_label, confidence)
        """
        if face_landmarks is None:
            return ("Neutral", 0.0)

        # Extract landmark positions as numpy arrays
        lm = face_landmarks.landmark

        # ── Compute facial feature ratios ──────────────────────────────
        # Face height for normalization
        face_height = self._dist(lm[FOREHEAD], lm[CHIN], frame_width, frame_height)
        if face_height == 0:
            return ("Neutral", 0.0)

        # Mouth openness (vertical distance between lips / face height)
        mouth_open = self._dist(
            lm[UPPER_LIP_TOP], lm[LOWER_LIP_BOTTOM], frame_width, frame_height
        ) / face_height

        # Mouth width
        mouth_width = self._dist(
            lm[LEFT_MOUTH_CORNER], lm[RIGHT_MOUTH_CORNER], frame_width, frame_height
        ) / face_height

        # Mouth corner height relative to mouth center
        # Positive = smile (corners up), Negative = frown (corners down)
        mouth_center_y = (lm[UPPER_LIP_TOP].y + lm[LOWER_LIP_BOTTOM].y) / 2
        left_corner_lift = mouth_center_y - lm[LEFT_MOUTH_CORNER].y
        right_corner_lift = mouth_center_y - lm[RIGHT_MOUTH_CORNER].y
        avg_corner_lift = (left_corner_lift + right_corner_lift) / 2

        # Eyebrow height relative to eyes (higher = surprised/raised)
        left_brow_height = (
            lm[LEFT_EYE_TOP].y - lm[LEFT_EYEBROW_INNER].y
        ) / face_height * 10
        right_brow_height = (
            lm[RIGHT_EYE_TOP].y - lm[RIGHT_EYEBROW_INNER].y
        ) / face_height * 10

        avg_brow_height = (left_brow_height + right_brow_height) / 2
        brow_asymmetry = abs(left_brow_height - right_brow_height)

        # Eye openness
        left_eye_open = self._dist(
            lm[LEFT_EYE_TOP], lm[LEFT_EYE_BOTTOM], frame_width, frame_height
        ) / face_height
        right_eye_open = self._dist(
            lm[RIGHT_EYE_TOP], lm[RIGHT_EYE_BOTTOM], frame_width, frame_height
        ) / face_height
        avg_eye_open = (left_eye_open + right_eye_open) / 2

        # ── Classify emotion ───────────────────────────────────────────
        emotion, confidence = self._classify(
            mouth_open, mouth_width, avg_corner_lift,
            avg_brow_height, brow_asymmetry, avg_eye_open
        )

        # Temporal smoothing
        self._history.append(emotion)
        if len(self._history) > self._smoothing_window:
            self._history.pop(0)

        # Find most common emotion in window
        from collections import Counter
        counts = Counter(self._history)
        smoothed_emotion = counts.most_common(1)[0][0]

        self.current_emotion = smoothed_emotion
        self.emotion_confidence = confidence

        return (smoothed_emotion, confidence)

    def _classify(self, mouth_open: float, mouth_width: float,
                  corner_lift: float, brow_height: float,
                  brow_asymmetry: float, eye_open: float) -> tuple:
        """
        Rule-based emotion classification from facial feature ratios.

        Returns (emotion, confidence).
        """
        # Surprised: mouth wide open + eyebrows raised
        if mouth_open > 0.06 and brow_height > 0.25:
            return ("Surprised", min(1.0, mouth_open * 10))

        # Happy: mouth corners lifted (smile) + wide mouth
        if corner_lift > 0.005 and mouth_width > 0.28:
            return ("Happy", min(1.0, corner_lift * 50))

        # Sad: mouth corners down + low eyebrows
        if corner_lift < -0.003 and brow_height < 0.15:
            return ("Sad", min(1.0, abs(corner_lift) * 50))

        # Confused: asymmetric eyebrows
        if brow_asymmetry > 0.08:
            return ("Confused", min(1.0, brow_asymmetry * 5))

        # Stressed: low brows + tense (small) mouth + narrow eyes
        if brow_height < 0.12 and mouth_width < 0.25 and eye_open < 0.025:
            return ("Stressed", 0.6)

        # Default: Neutral
        return ("Neutral", 0.8)

    def _dist(self, lm_a, lm_b, w: int, h: int) -> float:
        """Euclidean distance between two landmarks in pixel space."""
        dx = (lm_a.x - lm_b.x) * w
        dy = (lm_a.y - lm_b.y) * h
        return np.sqrt(dx * dx + dy * dy)

    def get_emoji(self) -> str:
        """Return an emoji for the current emotion."""
        emoji_map = {
            "Happy": "😊",
            "Sad": "😢",
            "Surprised": "😮",
            "Confused": "🤔",
            "Stressed": "😰",
            "Neutral": "😐",
        }
        return emoji_map.get(self.current_emotion, "😐")
