from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceDetector:
    """Face landmarker in VIDEO mode: tracks between frames instead of
    re-detecting from scratch, which is faster and less jittery."""

    def __init__(self, model_path):
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def detect(self, image, timestamp_ms):
        return self.detector.detect_for_video(image, timestamp_ms)

    def close(self):
        self.detector.close()
