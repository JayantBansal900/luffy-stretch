import cv2
import numpy as np

from core.recorder import Recorder


def test_screenshot_and_video(tmp_path):
    rec = Recorder(tmp_path / "captures")
    frame = np.full((480, 640, 3), 90, np.uint8)

    png = rec.screenshot(frame)
    assert png.exists() and cv2.imread(str(png)).shape == frame.shape

    assert not rec.recording
    mp4 = rec.start((640, 480), 20.0)
    assert rec.recording
    for _ in range(20):
        rec.write(frame)
    assert rec.stop() == mp4 and not rec.recording

    cap = cv2.VideoCapture(str(mp4))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
    cap.release()
    assert rec.stop() is None
