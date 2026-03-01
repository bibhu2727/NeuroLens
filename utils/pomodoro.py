"""
Pomodoro Timer Module
======================
Built-in Pomodoro technique timer that integrates with the detection
system for structured focus sessions.

Features:
- 25-minute focus sessions with 5-minute breaks
- Auto-starts detection when focus session begins
- Generates session report at the end of each Pomodoro
- Tracks completed Pomodoros for the day
- Configurable focus/break durations
"""

import time


# ── Default configuration ──────────────────────────────────────────────────
DEFAULT_FOCUS_MINUTES = 25
DEFAULT_SHORT_BREAK_MINUTES = 5
DEFAULT_LONG_BREAK_MINUTES = 15
POMODOROS_BEFORE_LONG_BREAK = 4


class PomodoroTimer:
    """
    Pomodoro technique timer with detection integration.

    Attributes
    ----------
    state : str
        Current state: "idle", "focus", "short_break", "long_break"
    time_remaining : float
        Seconds remaining in current phase.
    completed_pomodoros : int
        Number of completed focus sessions today.
    """

    def __init__(self, focus_minutes: int = DEFAULT_FOCUS_MINUTES,
                 short_break_minutes: int = DEFAULT_SHORT_BREAK_MINUTES,
                 long_break_minutes: int = DEFAULT_LONG_BREAK_MINUTES):
        self.focus_duration = focus_minutes * 60
        self.short_break_duration = short_break_minutes * 60
        self.long_break_duration = long_break_minutes * 60

        self.state = "idle"
        self.completed_pomodoros = 0
        self._phase_start_time = None
        self._phase_duration = 0
        self.time_remaining = 0

    def start_focus(self):
        """Start a focus session."""
        self.state = "focus"
        self._phase_start_time = time.time()
        self._phase_duration = self.focus_duration
        self.time_remaining = self.focus_duration

    def start_break(self):
        """Start a break (short or long based on completed Pomodoros)."""
        if self.completed_pomodoros % POMODOROS_BEFORE_LONG_BREAK == 0 and self.completed_pomodoros > 0:
            self.state = "long_break"
            self._phase_duration = self.long_break_duration
        else:
            self.state = "short_break"
            self._phase_duration = self.short_break_duration

        self._phase_start_time = time.time()
        self.time_remaining = self._phase_duration

    def update(self) -> dict:
        """
        Update timer state. Call this each frame.

        Returns
        -------
        dict
            Keys:
            - state: current phase
            - time_remaining: seconds left
            - time_remaining_str: formatted MM:SS
            - completed: number completed today
            - phase_finished: bool, True if the current phase just ended
        """
        phase_finished = False

        if self.state in ("focus", "short_break", "long_break"):
            elapsed = time.time() - self._phase_start_time
            self.time_remaining = max(0, self._phase_duration - elapsed)

            if self.time_remaining <= 0:
                phase_finished = True
                if self.state == "focus":
                    self.completed_pomodoros += 1
                    self.start_break()
                else:
                    self.state = "idle"

        minutes = int(self.time_remaining // 60)
        seconds = int(self.time_remaining % 60)

        return {
            "state": self.state,
            "time_remaining": self.time_remaining,
            "time_remaining_str": f"{minutes:02d}:{seconds:02d}",
            "completed": self.completed_pomodoros,
            "phase_finished": phase_finished,
        }

    def stop(self):
        """Stop the timer and return to idle."""
        self.state = "idle"
        self.time_remaining = 0
        self._phase_start_time = None

    def get_status_emoji(self) -> str:
        """Get an emoji representing current state."""
        return {
            "idle": "⏸️",
            "focus": "🍅",
            "short_break": "☕",
            "long_break": "🌴",
        }.get(self.state, "⏸️")

    def get_status_label(self) -> str:
        """Get a human-readable status label."""
        return {
            "idle": "Ready",
            "focus": "Focus Session",
            "short_break": "Short Break",
            "long_break": "Long Break",
        }.get(self.state, "Ready")
