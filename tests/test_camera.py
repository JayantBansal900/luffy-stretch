import threading
import time

import numpy as np

import core.video as video


class FakeCapture:
    """Produces numbered frames at `fps`; frame k is filled with value k."""

    def __init__(self, *args, fps=100, count=1000):
        self.fps, self.count, self.k = fps, count, 0
        self.released = threading.Event()

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def read(self):
        time.sleep(1 / self.fps)
        self.k += 1
        if self.k > self.count:
            return False, None
        return True, np.full((4, 4, 3), self.k % 256, np.uint8)

    def release(self):
        self.released.set()


def make_camera(monkeypatch, **kw):
    cap = FakeCapture(**kw)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda *a: cap)
    return video.Camera(0, 4, 4), cap


def test_slow_loop_gets_latest_frame_not_queued_ones(monkeypatch):
    cam, cap = make_camera(monkeypatch, fps=100)
    try:
        cam.read()
        time.sleep(0.2)                      # a slow frame: ~20 new frames arrive
        frame, _ = cam.read()
        assert int(frame[0, 0, 0]) >= cap.k - 2   # newest, not the next queued one
    finally:
        cam.close()
    assert cap.released.is_set()


def test_never_returns_the_same_frame_twice(monkeypatch):
    cam, _ = make_camera(monkeypatch, fps=50)
    try:
        ids = [int(cam.read()[0][0, 0, 0]) for _ in range(10)]
        assert len(set(ids)) == 10
    finally:
        cam.close()


def test_timestamps_increase(monkeypatch):
    cam, _ = make_camera(monkeypatch, fps=200)
    try:
        stamps = [cam.read()[1] for _ in range(20)]
        assert all(b > a for a, b in zip(stamps, stamps[1:]))
    finally:
        cam.close()


def test_returns_none_when_camera_stops(monkeypatch):
    cam, _ = make_camera(monkeypatch, fps=200, count=3)
    try:
        frames = [cam.read()[0] for _ in range(6)]
        assert frames[-1] is None
    finally:
        cam.close()
