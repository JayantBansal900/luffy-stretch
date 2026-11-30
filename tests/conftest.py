import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def make_hand():
    def _make(gap, size=100.0, cx=300.0, cy=300.0):
        """(21, 2) pixel hand; `gap` = thumb-index gap in units of hand size."""
        pts = np.tile([cx, cy], (21, 1)).astype(np.float32)
        pts[0] = (cx, cy)                          # wrist
        pts[9] = (cx, cy - size)                   # middle-finger base
        pts[4] = (cx, cy - 2 * size)               # thumb tip
        pts[8] = (cx + gap * size, cy - 2 * size)  # index tip
        return pts
    return _make


@pytest.fixture
def face_grid():
    """(478, 2) pixel face on a grid, optionally shifted right by dx px.
    The cheek landmarks (234, 454) are 200 px apart, so face width = 200."""
    def _make(dx=0.0):
        i = np.arange(478)
        pts = np.column_stack((200 + dx + (i % 22) * 10, 100 + (i // 22) * 10)).astype(np.float32)
        pts[234] = (195 + dx, 205)
        pts[454] = (395 + dx, 205)
        return pts
    return _make
