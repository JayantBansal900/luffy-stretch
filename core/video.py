"""Camera input, frame timestamps and FPS measurement."""

import sys
import threading
import time

import cv2


class Camera:
    """Mirrored webcam frames with strictly increasing millisecond timestamps
    (MediaPipe VIDEO mode rejects repeated timestamps).

    Frames are read on a background thread that keeps only the newest one.
    The Windows camera driver queues 3-4 frames; reading them one by one in
    the main loop meant every frame on screen was ~100+ ms old whenever the
    loop ran slower than the camera. Now the loop always gets the latest frame.
    """

    def __init__(self, index, width, height, wait_timeout=2.0):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(
                f"Could not open camera {index}. "
                "Check that a webcam is connected and not used by another app."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._wait_timeout = wait_timeout
        self._start = time.perf_counter()
        self._last_ms = -1
        self._cond = threading.Condition()
        self._frame = None
        self._frame_time = 0.0
        self._seq = 0          # id of the newest captured frame
        self._taken = 0        # id of the last frame handed out
        self._alive = True
        self._stop = False
        self._thread = threading.Thread(target=self._capture_loop, name="camera", daemon=True)
        self._thread.start()

    def _capture_loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            captured_at = time.perf_counter()
            with self._cond:
                if not ok:
                    self._alive = False
                    self._cond.notify_all()
                    return
                self._frame, self._frame_time = frame, captured_at
                self._seq += 1
                self._cond.notify_all()

    def read(self):
        """Wait for a frame newer than the last one returned, then return
        (frame, timestamp_ms), or (None, None) when the camera stops."""
        with self._cond:
            got_new = self._cond.wait_for(
                lambda: self._seq > self._taken or not self._alive, timeout=self._wait_timeout
            )
            if not got_new or self._seq == self._taken:
                return None, None
            frame, captured_at = self._frame, self._frame_time
            self._taken = self._seq

        # Timestamp = when the frame was captured, not when we got to it.
        ms = max(int((captured_at - self._start) * 1000), self._last_ms + 1)
        self._last_ms = ms
        return cv2.flip(frame, 1), ms

    def close(self):
        self._stop = True
        self._thread.join(timeout=2.0)
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FpsCounter:
    """Exponentially smoothed frames-per-second."""

    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self._prev = time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        dt = now - self._prev
        self._prev = now
        if dt > 0:
            instant = 1.0 / dt
            self.fps = instant if self.fps == 0 else (
                self.fps * self.smoothing + instant * (1 - self.smoothing)
            )
        return self.fps
