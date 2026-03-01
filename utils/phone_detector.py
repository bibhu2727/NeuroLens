"""
Phone Usage Detection Module
==============================
Detects when the user is holding a mobile phone using MediaPipe Hands.

Approach: If a hand is visible in the webcam frame for a SUSTAINED
duration (4+ seconds), it is flagged as phone usage. Brief hand
appearances (drinking water, scratching face, adjusting glasses)
are ignored because they last only 1-3 seconds.

Phone scrolling/texting keeps the hand in frame for much longer,
making the time-based threshold a reliable differentiator.
"""

import numpy as np
import mediapipe as mp
import time


# ── Configuration ───────────────────────────────────────────────────────────
PHONE_TIME_THRESHOLD = 4.0      # Seconds hand must be visible to trigger alert
COOLDOWN_TIME = 2.0             # Seconds without hand before clearing the alert


class PhoneDetector:
    """
    Detects phone usage by checking if a hand is visible for a sustained period.

    Brief appearances (drinking, scratching) are ignored.
    Only sustained hand visibility (4+ seconds) triggers the alert.

    Attributes
    ----------
    is_using_phone : bool
        Whether the user is currently detected using a phone.
    """

    def __init__(self, time_threshold: float = PHONE_TIME_THRESHOLD):
        self.time_threshold = time_threshold
        self.is_using_phone = False

        # Time tracking
        self._hand_visible_since = None   # When hand first appeared
        self._hand_gone_since = None      # When hand disappeared

        # ── MediaPipe Hands initialization ──────────────────────────────
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.4
        )

    def detect(self, rgb_frame: np.ndarray, face_landmarks,
               frame_width: int, frame_height: int) -> bool:
        """
        Detect phone usage in the current frame.

        A hand must be visible for 4+ continuous seconds to trigger.
        Brief appearances (water, scratching) are filtered out.

        Parameters
        ----------
        rgb_frame : np.ndarray
            RGB frame (already converted for MediaPipe).
        face_landmarks : mediapipe NormalizedLandmarkList or None
            Face landmarks (unused, kept for API compatibility).
        frame_width : int
        frame_height : int

        Returns
        -------
        bool
            True if phone usage is confirmed.
        """
        now = time.time()

        # Run hand detection
        hand_results = self.hands.process(rgb_frame)

        hand_detected = (
            hand_results.multi_hand_landmarks is not None and
            len(hand_results.multi_hand_landmarks) > 0
        )

        if hand_detected:
            self._hand_gone_since = None

            # Start timing if hand just appeared
            if self._hand_visible_since is None:
                self._hand_visible_since = now

            # Check if hand has been visible long enough
            elapsed = now - self._hand_visible_since
            if elapsed >= self.time_threshold:
                self.is_using_phone = True

        else:
            # Hand gone — start cooldown
            if self._hand_gone_since is None:
                self._hand_gone_since = now

            gone_duration = now - self._hand_gone_since

            if gone_duration >= COOLDOWN_TIME:
                # Hand has been gone long enough — clear alert
                self.is_using_phone = False
                self._hand_visible_since = None
                self._hand_gone_since = None

        return self.is_using_phone

    def release(self):
        """Release MediaPipe Hands resources."""
        self.hands.close()
