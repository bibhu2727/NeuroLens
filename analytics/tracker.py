"""
Session Analytics Tracker
==========================
Records real-time detection events and computes session-level statistics
including blink count, attention averages, focus/inattentive durations,
and drowsiness episodes.

Data is stored in memory as timestamped records for efficient
real-time processing and later export to Streamlit dashboard.
"""

import time
from collections import deque


class SessionTracker:
    """
    Tracks and aggregates session analytics for attention & drowsiness detection.

    Records are stored as timestamped snapshots captured each frame.
    Provides methods to query current statistics and export history.

    Attributes
    ----------
    total_blinks : int
        Total blink count for the session.
    drowsy_episodes : int
        Number of distinct drowsiness episodes detected.
    """

    def __init__(self, history_max_seconds: int = 300):
        """
        Initialize the session tracker.

        Parameters
        ----------
        history_max_seconds : int
            Maximum seconds of history to keep in the sliding window.
            Default is 300 (5 minutes). Older records are discarded.
        """
        self.start_time = time.time()

        # ── Counters ────────────────────────────────────────────────────
        self.total_blinks = 0
        self.drowsy_episodes = 0
        self.phone_episodes = 0
        self._was_drowsy = False         # Track drowsiness state transitions
        self._was_using_phone = False    # Track phone state transitions

        # ── Duration tracking (in seconds) ──────────────────────────────
        self.focused_time = 0.0
        self.inattentive_time = 0.0
        self.drowsy_time = 0.0
        self.phone_time = 0.0
        self._last_update_time = time.time()

        # ── History for time-series analysis ────────────────────────────
        # Each record: (timestamp, attention_score, direction, ear, is_drowsy)
        self._history = deque()
        self._history_max_seconds = history_max_seconds

        # ── Running averages ────────────────────────────────────────────
        self._attention_scores = deque(maxlen=300)  # Last 300 frames (~10s at 30fps)
        self._ear_values = deque(maxlen=300)

    def update(self, blink: bool, attention_score: int, direction: str,
               ear: float, is_drowsy: bool, is_using_phone: bool = False):
        """
        Record a single frame's detection results.

        Called once per frame by the DrowsinessDetector.

        Parameters
        ----------
        blink : bool
            Whether a blink was detected this frame.
        attention_score : int
            Current attention score (0-100).
        direction : str
            Current head direction label.
        ear : float
            Current Eye Aspect Ratio value.
        is_drowsy : bool
            Whether drowsiness is active.
        is_using_phone : bool
            Whether phone usage is detected.
        """
        current_time = time.time()
        dt = current_time - self._last_update_time
        self._last_update_time = current_time

        # Count blinks
        if blink:
            self.total_blinks += 1

        # Track drowsiness episode transitions
        if is_drowsy and not self._was_drowsy:
            self.drowsy_episodes += 1
        self._was_drowsy = is_drowsy

        # Track phone usage episode transitions
        if is_using_phone and not self._was_using_phone:
            self.phone_episodes += 1
        self._was_using_phone = is_using_phone

        # Accumulate duration by category
        if is_using_phone:
            self.phone_time += dt
        elif is_drowsy:
            self.drowsy_time += dt
        elif direction == "Focused":
            self.focused_time += dt
        else:
            self.inattentive_time += dt

        # Store running values
        self._attention_scores.append(attention_score)
        self._ear_values.append(ear)

        # Append to history
        record = {
            "timestamp": current_time,
            "elapsed": current_time - self.start_time,
            "attention_score": attention_score,
            "direction": direction,
            "ear": ear,
            "is_drowsy": is_drowsy,
            "is_using_phone": is_using_phone,
            "blink": blink,
            "total_blinks": self.total_blinks,
        }
        self._history.append(record)

        # Trim old history records
        cutoff = current_time - self._history_max_seconds
        while self._history and self._history[0]["timestamp"] < cutoff:
            self._history.popleft()

    def get_summary(self) -> dict:
        """
        Generate a complete session summary.

        Returns
        -------
        dict
            Keys:
            - session_duration: total seconds elapsed
            - total_blinks: blink count
            - blinks_per_minute: blink rate
            - avg_attention_score: mean attention score
            - avg_ear: mean EAR
            - focused_time: seconds spent focused
            - inattentive_time: seconds spent inattentive
            - drowsy_time: seconds spent drowsy
            - drowsy_episodes: distinct drowsy episodes count
            - focus_percentage: percentage of time focused
        """
        elapsed = time.time() - self.start_time
        elapsed = max(elapsed, 0.001)  # Avoid division by zero

        avg_attention = (
            sum(self._attention_scores) / len(self._attention_scores)
            if self._attention_scores else 0
        )
        avg_ear = (
            sum(self._ear_values) / len(self._ear_values)
            if self._ear_values else 0
        )

        total_active = self.focused_time + self.inattentive_time + self.drowsy_time + self.phone_time
        focus_pct = (self.focused_time / total_active * 100) if total_active > 0 else 0

        return {
            "session_duration": round(elapsed, 1),
            "total_blinks": self.total_blinks,
            "blinks_per_minute": round(self.total_blinks / (elapsed / 60), 1),
            "avg_attention_score": round(avg_attention, 1),
            "avg_ear": round(avg_ear, 3),
            "focused_time": round(self.focused_time, 1),
            "inattentive_time": round(self.inattentive_time, 1),
            "drowsy_time": round(self.drowsy_time, 1),
            "drowsy_episodes": self.drowsy_episodes,
            "phone_time": round(self.phone_time, 1),
            "phone_episodes": self.phone_episodes,
            "focus_percentage": round(focus_pct, 1),
        }

    def get_history(self) -> list:
        """
        Get the recorded history as a list of dictionaries.

        Suitable for conversion to a pandas DataFrame for Streamlit charts.

        Returns
        -------
        list of dict
            Each dict contains: timestamp, elapsed, attention_score,
            direction, ear, is_drowsy, blink, total_blinks.
        """
        return list(self._history)

    def get_recent_blink_rate(self, window_seconds: float = 60.0) -> float:
        """
        Calculate the blink rate over a recent time window.

        Parameters
        ----------
        window_seconds : float
            How many seconds back to look.

        Returns
        -------
        float
            Blinks per minute in the window.
        """
        if not self._history:
            return 0.0

        current_time = time.time()
        cutoff = current_time - window_seconds
        recent_blinks = sum(
            1 for r in self._history
            if r["timestamp"] >= cutoff and r["blink"]
        )
        # Scale to per-minute rate
        actual_window = min(window_seconds, current_time - self.start_time)
        if actual_window <= 0:
            return 0.0

        return round(recent_blinks / (actual_window / 60), 1)
