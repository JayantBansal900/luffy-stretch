import numpy as np

LEFT_CHEEK = 234
RIGHT_CHEEK = 454
MIN_FACE_WIDTH = 20.0  # px; guards against a degenerate detection


def get_nearest_landmark(points, x, y):
    """Index of the landmark in `points` ((N, 2) pixels) closest to (x, y)."""
    return int(np.argmin(np.hypot(points[:, 0] - x, points[:, 1] - y)))


def face_width(face):
    """Cheek-to-cheek distance in pixels; all stretch sizes scale with it."""
    return max(float(np.linalg.norm(face[RIGHT_CHEEK] - face[LEFT_CHEEK])), MIN_FACE_WIDTH)
