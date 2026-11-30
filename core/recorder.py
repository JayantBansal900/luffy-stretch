"""Screenshots (PNG) and video recording (MP4) into the captures folder."""

from datetime import datetime

import cv2


class Recorder:
    def __init__(self, folder):
        self.folder = folder
        self._writer = None
        self.path = None

    @property
    def recording(self):
        return self._writer is not None

    def _new_path(self, prefix, ext):
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        return self.folder / f"{prefix}_{stamp}.{ext}"

    def screenshot(self, frame):
        path = self._new_path("luffy", "png")
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"Could not save {path}")
        return path

    def start(self, frame_size, fps):
        """frame_size: (width, height). fps: playback rate of the file; pass
        the measured FPS so the video plays at real speed."""
        path = self._new_path("luffy", "mp4")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
        if not writer.isOpened():
            raise OSError(f"Could not start recording to {path}")
        self._writer, self.path = writer, path
        return path

    def write(self, frame):
        if self._writer is not None:
            self._writer.write(frame)

    def stop(self):
        """Finish the file and return its path (or None if not recording)."""
        if self._writer is None:
            return None
        self._writer.release()
        self._writer = None
        return self.path

    def close(self):
        self.stop()
