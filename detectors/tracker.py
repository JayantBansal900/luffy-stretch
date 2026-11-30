"""Runs the face and hand landmarkers together on one frame and returns the
landmarks as numpy arrays of pixel coordinates."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from detectors.face_detector import FaceDetector
from detectors.hand_detector import HandDetector
from utils.quiet import quiet_native_stderr

HAND_LABELS = ("Left", "Right")


@dataclass
class Hand:
    label: str          # "Left" or "Right"; used to keep each hand's grab separate
    points: np.ndarray  # (21, 2) float32 pixel coordinates


def to_pixels(landmarks, w, h):
    return np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)


class Tracker:
    def __init__(self, face_model_path, hand_model_path, max_hands=1):
        self._hand_model_path = hand_model_path
        # Model loading and the first frame print a page of C++ logs; hide them.
        self._warming_up = True
        with quiet_native_stderr():
            self.face = FaceDetector(face_model_path)
            self.hand = HandDetector(hand_model_path, max_hands)
        # The two models run at the same time on two threads.
        self._executor = ThreadPoolExecutor(max_workers=2)

    @property
    def max_hands(self):
        return self.hand.num_hands

    def set_max_hands(self, n):
        """Rebuild the hand model for 1 or 2 hands (takes a moment)."""
        if n != self.hand.num_hands:
            with quiet_native_stderr():
                self.hand.close()
                self.hand = HandDetector(self._hand_model_path, n)
            self._warming_up = True

    def detect(self, frame_bgr, timestamp_ms):
        """Return (face (478, 2) array or None, list[Hand])."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._warming_up:
            with quiet_native_stderr():
                face_result, hand_result = self._run(image, timestamp_ms)
            self._warming_up = False
        else:
            face_result, hand_result = self._run(image, timestamp_ms)

        face = to_pixels(face_result.face_landmarks[0], w, h) if face_result.face_landmarks else None

        hands, used = [], set()
        for i, landmarks in enumerate(hand_result.hand_landmarks):
            label = hand_result.handedness[i][0].category_name if hand_result.handedness else "Right"
            if label in used:  # model gave both hands the same label
                label = next(l for l in HAND_LABELS if l not in used)
            used.add(label)
            hands.append(Hand(label, to_pixels(landmarks, w, h)))
        return face, hands

    def _run(self, image, timestamp_ms):
        face_job = self._executor.submit(self.face.detect, image, timestamp_ms)
        hand_job = self._executor.submit(self.hand.detect, image, timestamp_ms)
        return face_job.result(), hand_job.result()

    def close(self):
        self._executor.shutdown(wait=True)
        with quiet_native_stderr():
            self.face.close()
            self.hand.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
