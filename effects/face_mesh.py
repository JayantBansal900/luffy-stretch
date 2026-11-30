import cv2
import numpy as np

from effects.skin_pull import displace_points, skin_offset
from effects.face_connections import FACE_CONNECTIONS


def draw_face_mesh(frame, points, selected_index=-1, pull=(0, 0), face_size=1.0):
    """Draw landmark dots and the face outline, moved by the same skin pull
    as the pixels so the overlay sticks to the stretched skin.

    points: (478, 2) pixel coordinates.
    """
    points = np.asarray(points, dtype=np.float32)
    if selected_index >= 0:
        points = displace_points(points, points[selected_index], skin_offset(pull, face_size), face_size)
    points = points.astype(np.int32)

    for start, end in FACE_CONNECTIONS:
        cv2.line(frame, tuple(map(int, points[start])), tuple(map(int, points[end])), (0, 255, 255), 1)
    for x, y in points:
        cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 255), -1)
    if selected_index >= 0:
        cv2.circle(frame, tuple(map(int, points[selected_index])), 6, (0, 0, 255), -1)
