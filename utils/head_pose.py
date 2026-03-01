"""
Head Pose Estimation & Attention Scoring Module
================================================
Uses cv2.solvePnP to estimate 3D head orientation from 2D face landmarks.
Maps yaw/pitch angles to attention direction and computes an attention score.

Key landmarks used (MediaPipe Face Mesh indices):
    1   = nose tip
    152 = chin
    33  = left eye outer corner
    263 = right eye outer corner
    61  = left mouth corner
    291 = right mouth corner
"""

import cv2
import numpy as np

# ── MediaPipe landmark indices for head pose estimation ─────────────────────
POSE_LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

# 3D model points for a generic face (approximated, in arbitrary units)
# These represent the canonical positions of the 6 key face landmarks
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -330.0, -65.0),      # Chin
    (-225.0, 170.0, -135.0),   # Left eye outer corner
    (225.0, 170.0, -135.0),    # Right eye outer corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0, -150.0, -125.0),   # Right mouth corner
], dtype=np.float64)

# ── Direction thresholds (degrees) ──────────────────────────────────────────
YAW_LEFT_THRESHOLD = -15       # Head turned left
YAW_RIGHT_THRESHOLD = 15       # Head turned right
PITCH_DOWN_THRESHOLD = 15      # Head tilted down
PITCH_UP_THRESHOLD = -15       # Head tilted up


def get_camera_matrix(frame_shape: tuple) -> np.ndarray:
    """
    Construct an approximate camera intrinsic matrix.

    Uses frame center as principal point and frame width as focal length
    (a reasonable approximation for most webcams).

    Parameters
    ----------
    frame_shape : tuple
        Shape of the video frame (height, width, channels).

    Returns
    -------
    np.ndarray, shape (3, 3)
        Camera intrinsic matrix.
    """
    height, width = frame_shape[:2]
    focal_length = width
    center = (width / 2, height / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    return camera_matrix


def extract_pose_landmarks(face_landmarks, frame_width: int,
                           frame_height: int) -> np.ndarray:
    """
    Extract the 6 key landmark positions for head pose estimation.

    Parameters
    ----------
    face_landmarks : mediapipe NormalizedLandmarkList
    frame_width : int
    frame_height : int

    Returns
    -------
    np.ndarray, shape (6, 2)
        Pixel coordinates of the 6 pose landmarks.
    """
    image_points = []
    for idx in POSE_LANDMARK_INDICES:
        lm = face_landmarks.landmark[idx]
        x = lm.x * frame_width
        y = lm.y * frame_height
        image_points.append([x, y])
    return np.array(image_points, dtype=np.float64)


def estimate_head_pose(face_landmarks, frame_shape: tuple) -> tuple:
    """
    Estimate head pose (yaw, pitch, roll) using solvePnP.

    Parameters
    ----------
    face_landmarks : mediapipe NormalizedLandmarkList
    frame_shape : tuple
        Shape of the video frame (height, width, channels).

    Returns
    -------
    tuple of (float, float, float)
        (yaw, pitch, roll) in degrees.
        - yaw: negative = looking left, positive = looking right
        - pitch: positive = looking down, negative = looking up
        - roll: head tilt
    """
    height, width = frame_shape[:2]
    image_points = extract_pose_landmarks(face_landmarks, width, height)

    camera_matrix = get_camera_matrix(frame_shape)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)  # Assume no lens distortion

    # Solve for rotation and translation vectors
    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return (0.0, 0.0, 0.0)

    # Convert rotation vector to rotation matrix, then extract Euler angles
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection_matrix = np.hstack((rotation_matrix, translation_vector))

    # Decompose projection matrix to get Euler angles
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(
        projection_matrix
    )

    pitch = euler_angles[0, 0]  # Up/down
    yaw = euler_angles[1, 0]    # Left/right
    roll = euler_angles[2, 0]   # Tilt

    return (yaw, pitch, roll)


def get_attention_direction(yaw: float, pitch: float) -> str:
    """
    Map head pose angles to a human-readable attention direction.

    Parameters
    ----------
    yaw : float
        Horizontal head rotation in degrees.
    pitch : float
        Vertical head rotation in degrees.

    Returns
    -------
    str
        One of: "Focused", "Looking Left", "Looking Right",
                "Looking Down", "Looking Up"
    """
    if yaw < YAW_LEFT_THRESHOLD:
        return "Looking Left"
    elif yaw > YAW_RIGHT_THRESHOLD:
        return "Looking Right"
    elif pitch > PITCH_DOWN_THRESHOLD:
        return "Looking Down"
    elif pitch < PITCH_UP_THRESHOLD:
        return "Looking Up"
    else:
        return "Focused"


def calculate_attention_score(direction: str, ear: float) -> int:
    """
    Compute an attention score (0-100) based on head direction and eye openness.

    Scoring logic:
    - Base score from head direction:
        Focused = 80, Looking Up = 50, Looking Left/Right = 40, Looking Down = 30
    - Bonus from eye openness (EAR):
        Adds up to 20 points when eyes are well open (EAR > 0.25)
    - Penalty for closed/drowsy eyes (EAR < 0.20): subtract 30 points

    Parameters
    ----------
    direction : str
        Current attention direction label.
    ear : float
        Current Eye Aspect Ratio value.

    Returns
    -------
    int
        Attention score clamped to [0, 100].
    """
    # Base score by direction
    direction_scores = {
        "Focused": 80,
        "Looking Up": 50,
        "Looking Left": 40,
        "Looking Right": 40,
        "Looking Down": 30,
    }
    score = direction_scores.get(direction, 50)

    # Eye openness bonus/penalty
    if ear >= 0.25:
        # Eyes well open — add bonus proportional to openness
        bonus = min(20, int((ear - 0.25) * 200))
        score += bonus
    elif ear < 0.20:
        # Eyes closing or closed — significant penalty
        score -= 30

    return max(0, min(100, score))
