from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandDetector:
    """Hand landmarker in VIDEO mode (see FaceDetector)."""

    def __init__(self, model_path, num_hands=1):
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
        )
        self.num_hands = num_hands
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, image, timestamp_ms):
        return self.detector.detect_for_video(image, timestamp_ms)

    def close(self):
        self.detector.close()
