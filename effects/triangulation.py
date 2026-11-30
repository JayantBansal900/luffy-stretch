import cv2
import numpy as np


def draw_delaunay(frame, points):

    h, w = frame.shape[:2]

    rect = (0, 0, w, h)

    subdiv = cv2.Subdiv2D(rect)

    for point in points:
        subdiv.insert(point)

    triangles = subdiv.getTriangleList()

    valid_triangles = []

    for triangle in triangles:

        x1, y1, x2, y2, x3, y3 = triangle

        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        pt3 = (int(x3), int(y3))

        cv2.line(frame, pt1, pt2, (255, 0, 255), 1)
        cv2.line(frame, pt2, pt3, (255, 0, 255), 1)
        cv2.line(frame, pt3, pt1, (255, 0, 255), 1)

        valid_triangles.append([pt1, pt2, pt3])

    return valid_triangles
