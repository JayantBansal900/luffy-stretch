"""Comic-book 'BOING!' burst when a big stretch snaps back: speed lines and
a starburst with outlined text that pops in and fades out."""

import time

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
DURATION = 0.75   # s
WORDS = ("BOING!", "GOMU GOMU!", "SNAP!", "BOINNG!")


def _ease_out_back(x):
    """0 -> 1 with a small overshoot (a 'pop')."""
    c = 1.7
    x = x - 1
    return 1 + (c + 1) * x ** 3 + c * x ** 2


class ComicBurst:
    def __init__(self):
        self._bursts = []   # dicts: pos, size, start, word, angle
        self._count = 0

    def trigger(self, pos, face_size, direction=(1.0, 0.0)):
        """pos: where the skin snaps back to; direction: the pull, the text
        flies out the opposite way of the face."""
        d = np.asarray(direction, dtype=float)
        norm = np.hypot(*d)
        d = d / norm if norm > 0 else np.array([0.0, -1.0])
        self._bursts.append({
            "pos": np.asarray(pos, dtype=float),
            "size": float(face_size),
            "dir": d,
            "start": time.monotonic(),
            "word": WORDS[self._count % len(WORDS)],
        })
        self._count += 1

    @property
    def active(self):
        return bool(self._bursts)

    def draw(self, frame, now=None):
        now = time.monotonic() if now is None else now
        self._bursts = [b for b in self._bursts if now - b["start"] < DURATION]
        for b in self._bursts:
            self._draw_one(frame, b, (now - b["start"]) / DURATION)

    def _draw_one(self, frame, b, p):
        size = b["size"]
        fade = 1.0 - max(0.0, (p - 0.55) / 0.45)        # full, then fades out
        pop = _ease_out_back(min(1.0, p / 0.3))

        overlay = frame.copy()
        # Starburst with the word, placed on the side the skin was pulled to.
        center = b["pos"] + b["dir"] * size * 0.55 + np.array([0, -size * 0.25 * p])
        scale = max(0.4, size / 220) * pop
        word = b["word"]
        (tw, th), _ = cv2.getTextSize(word, FONT, scale, 2)
        radius = max(tw, th * 2) * 0.62 + 6
        spikes = 12
        angles = np.linspace(0, 2 * np.pi, spikes * 2, endpoint=False) + 0.2
        radii = np.where(np.arange(spikes * 2) % 2 == 0, radius * 1.15, radius * 0.78)
        star = np.stack([center[0] + np.cos(angles) * radii * 1.25,
                         center[1] + np.sin(angles) * radii * 0.8], axis=1).astype(np.int32)

        # Speed lines rushing out of the starburst.
        rng = np.random.default_rng(int(b["start"] * 1000) & 0xFFFF)
        for ang in rng.uniform(0, 2 * np.pi, 12):
            c, s = np.cos(ang), np.sin(ang)
            r0 = radius * (1.5 + 0.8 * p)
            r1 = r0 + radius * (0.4 + 0.4 * rng.random())
            p0 = (int(center[0] + c * r0 * 1.25), int(center[1] + s * r0 * 0.8))
            p1 = (int(center[0] + c * r1 * 1.25), int(center[1] + s * r1 * 0.8))
            cv2.line(overlay, p0, p1, (255, 255, 255), max(1, int(size * 0.015)), cv2.LINE_AA)
        cv2.fillPoly(overlay, [star], (0, 215, 255), cv2.LINE_AA)
        cv2.polylines(overlay, [star], True, (0, 0, 0), max(1, int(scale * 2)), cv2.LINE_AA)
        org = (int(center[0] - tw / 2), int(center[1] + th / 2))
        thick = max(2, int(scale * 2))
        cv2.putText(overlay, word, org, FONT, scale, (255, 255, 255), thick + 3, cv2.LINE_AA)
        cv2.putText(overlay, word, org, FONT, scale, (30, 30, 220), thick, cv2.LINE_AA)

        cv2.addWeighted(overlay, fade, frame, 1 - fade, 0, dst=frame)
