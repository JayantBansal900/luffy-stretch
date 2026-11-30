import numpy as np

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9


def get_pinch_ratio(hand_points):
    """Thumb-index gap divided by hand size (wrist -> middle-finger base).

    hand_points: (21, 2) pixel coordinates. The ratio stays roughly the same
    at any distance from the camera, unlike a raw pixel distance.
    Returns float('inf') if the hand size is zero.
    """
    hand_size = np.linalg.norm(hand_points[MIDDLE_MCP] - hand_points[WRIST])
    if hand_size == 0:
        return float("inf")
    return float(np.linalg.norm(hand_points[INDEX_TIP] - hand_points[THUMB_TIP]) / hand_size)
