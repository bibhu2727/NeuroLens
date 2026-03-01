"""
Eye Aspect Ratio (EAR) Calculation Module
==========================================
Computes EAR from eye landmarks to detect blinks and drowsiness.

The EAR formula measures the ratio of vertical eye openness to horizontal
eye width. When the eye is open, EAR is relatively stable (~0.25-0.30).
When the eye closes, EAR drops sharply toward zero.

Formula:
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

Where p1-p6 are the six eye landmarks in order:
    p1 = outer corner, p2 = upper-outer, p3 = upper-inner,
    p4 = inner corner, p5 = lower-inner, p6 = lower-outer
"""

import numpy as np

# ── Thresholds & Constants ──────────────────────────────────────────────────
EAR_THRESHOLD = 0.22           # Below this value, the eye is considered closed
CONSEC_FRAMES_BLINK = 3        # Minimum consecutive frames below threshold for a blink
CONSEC_FRAMES_DROWSY = 30      # Consecutive frames below threshold to trigger drowsiness alert

# MediaPipe Face Mesh landmark indices for each eye (6 points per eye)
# These indices map to the standard eye contour points
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]


def _euclidean_distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Compute Euclidean distance between two 2D/3D points."""
    return np.linalg.norm(point_a - point_b)


def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """
    Calculate the Eye Aspect Ratio for a single eye.

    Parameters
    ----------
    eye_landmarks : np.ndarray, shape (6, 2) or (6, 3)
        Six landmark points of the eye in the order:
        [outer_corner, upper_outer, upper_inner, inner_corner, lower_inner, lower_outer]

    Returns
    -------
    float
        The Eye Aspect Ratio value. Higher = more open, lower = more closed.
    """
    # Vertical distances (two pairs)
    vertical_1 = _euclidean_distance(eye_landmarks[1], eye_landmarks[5])
    vertical_2 = _euclidean_distance(eye_landmarks[2], eye_landmarks[4])

    # Horizontal distance
    horizontal = _euclidean_distance(eye_landmarks[0], eye_landmarks[3])

    # Avoid division by zero
    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def calculate_average_ear(left_eye: np.ndarray, right_eye: np.ndarray) -> float:
    """
    Calculate the average EAR across both eyes.

    Parameters
    ----------
    left_eye : np.ndarray, shape (6, 2) or (6, 3)
    right_eye : np.ndarray, shape (6, 2) or (6, 3)

    Returns
    -------
    float
        Average EAR of both eyes.
    """
    left_ear = calculate_ear(left_eye)
    right_ear = calculate_ear(right_eye)
    return (left_ear + right_ear) / 2.0


def is_blinking(ear: float, threshold: float = EAR_THRESHOLD) -> bool:
    """
    Check if the current EAR indicates a blink (eye closed).

    Parameters
    ----------
    ear : float
        Current Eye Aspect Ratio value.
    threshold : float
        EAR threshold below which the eye is considered closed.

    Returns
    -------
    bool
        True if the eye appears closed (ear < threshold).
    """
    return ear < threshold


def extract_eye_landmarks(face_landmarks, frame_width: int, frame_height: int,
                          eye_indices: list) -> np.ndarray:
    """
    Extract eye landmark coordinates from MediaPipe face landmarks.

    Parameters
    ----------
    face_landmarks : mediapipe NormalizedLandmarkList
        The detected face landmarks from MediaPipe Face Mesh.
    frame_width : int
        Width of the video frame in pixels.
    frame_height : int
        Height of the video frame in pixels.
    eye_indices : list of int
        The 6 landmark indices for the eye.

    Returns
    -------
    np.ndarray, shape (6, 2)
        Pixel coordinates of the 6 eye landmarks.
    """
    coords = []
    for idx in eye_indices:
        lm = face_landmarks.landmark[idx]
        x = int(lm.x * frame_width)
        y = int(lm.y * frame_height)
        coords.append([x, y])
    return np.array(coords, dtype=np.float64)
