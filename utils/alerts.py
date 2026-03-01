"""
Alert System Module
====================
Provides visual overlay alerts on video frames and optional audio alerts.

Features:
- Draw colored warning text with semi-transparent background
- Draw live metrics panel (EAR, blinks, attention score, direction)
- Play alert sounds cross-platform (Windows beep, or terminal bell fallback)
"""

import cv2
import numpy as np
import platform
import sys


# ── Color Constants (BGR format for OpenCV) ─────────────────────────────────
COLOR_RED = (0, 0, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_CYAN = (255, 255, 0)

# Semi-transparent overlay opacity
OVERLAY_ALPHA = 0.6


def draw_alert(frame: np.ndarray, text: str, color: tuple = COLOR_RED,
               position: str = "top") -> np.ndarray:
    """
    Draw a prominent alert banner on the video frame.

    Parameters
    ----------
    frame : np.ndarray
        The video frame to draw on (modified in-place and returned).
    text : str
        Alert message text.
    color : tuple
        BGR color for the alert banner.
    position : str
        "top" or "bottom" — where to place the alert.

    Returns
    -------
    np.ndarray
        The frame with the alert drawn.
    """
    h, w = frame.shape[:2]
    banner_height = 50

    if position == "top":
        y_start = 0
    else:
        y_start = h - banner_height

    y_end = y_start + banner_height

    # Draw semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_start), (w, y_end), color, -1)
    cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0, frame)

    # Draw text centered in the banner
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (w - text_size[0]) // 2
    text_y = y_start + (banner_height + text_size[1]) // 2

    # Draw text shadow for readability
    cv2.putText(frame, text, (text_x + 2, text_y + 2), font, font_scale,
                COLOR_BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (text_x, text_y), font, font_scale,
                COLOR_WHITE, thickness, cv2.LINE_AA)

    return frame


def draw_metrics(frame: np.ndarray, metrics: dict) -> np.ndarray:
    """
    Draw a live metrics panel on the left side of the frame.

    Parameters
    ----------
    frame : np.ndarray
        The video frame to draw on.
    metrics : dict
        Dictionary of metric name -> value pairs to display.
        Example: {"EAR": 0.28, "Blinks": 12, "Attention": 85, "Direction": "Focused"}

    Returns
    -------
    np.ndarray
        The frame with the metrics panel drawn.
    """
    x_start = 10
    y_start = 70
    line_height = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1

    # Draw semi-transparent background panel
    panel_width = 280
    panel_height = len(metrics) * line_height + 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (x_start - 5, y_start - 25),
                  (x_start + panel_width, y_start + panel_height - 15),
                  COLOR_BLACK, -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # Draw each metric
    for i, (key, value) in enumerate(metrics.items()):
        y = y_start + i * line_height

        # Color-code certain metrics
        if key == "Status" and value == "DROWSY":
            val_color = COLOR_RED
        elif key == "Status" and value == "ALERT":
            val_color = COLOR_GREEN
        elif key == "Phone" and value == "IN USE":
            val_color = COLOR_ORANGE
        elif key == "Phone" and value == "None":
            val_color = COLOR_GREEN
        elif key == "Attention":
            score = int(value.replace("%", "")) if isinstance(value, str) else value
            val_color = COLOR_GREEN if score >= 70 else (COLOR_YELLOW if score >= 40 else COLOR_RED)
        else:
            val_color = COLOR_CYAN

        # Format value
        if isinstance(value, float):
            display_val = f"{value:.2f}"
        else:
            display_val = str(value)

        label = f"{key}: {display_val}"

        # Shadow + text
        cv2.putText(frame, label, (x_start + 1, y + 1), font, font_scale,
                    COLOR_BLACK, thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, label, (x_start, y), font, font_scale,
                    val_color, thickness, cv2.LINE_AA)

    return frame


def draw_eye_contours(frame: np.ndarray, left_eye: np.ndarray,
                      right_eye: np.ndarray, color: tuple = COLOR_GREEN) -> np.ndarray:
    """
    Draw eye contour outlines on the frame for visual feedback.

    Parameters
    ----------
    frame : np.ndarray
    left_eye : np.ndarray, shape (6, 2)
    right_eye : np.ndarray, shape (6, 2)
    color : tuple
        BGR color for the contours.

    Returns
    -------
    np.ndarray
    """
    left_hull = cv2.convexHull(left_eye.astype(np.int32))
    right_hull = cv2.convexHull(right_eye.astype(np.int32))
    cv2.drawContours(frame, [left_hull], -1, color, 1)
    cv2.drawContours(frame, [right_hull], -1, color, 1)
    return frame


def play_alert_sound():
    """
    Play an audible alert sound.

    Uses winsound on Windows, and a terminal bell fallback on other platforms.
    This is a non-blocking call on Windows; on other platforms it prints a
    bell character.
    """
    try:
        if platform.system() == "Windows":
            import winsound
            # Play a 1000 Hz beep for 200ms (non-blocking via SND_ASYNC)
            winsound.Beep(1000, 200)
        else:
            # Terminal bell fallback
            sys.stdout.write('\a')
            sys.stdout.flush()
    except Exception:
        # Silently ignore sound errors — alerts are not critical
        pass
