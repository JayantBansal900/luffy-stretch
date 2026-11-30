"""On-screen HUD, drawn on the *display* image (after it is scaled to the
window or the full screen) so the text stays sharp at any size."""

import time

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (80, 220, 80)
RED = (60, 60, 235)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)
GREY = (190, 190, 190)

HELP_ITEMS = ("Pinch cheek + pull", "F full screen", "T tune", "S photo", "R record",
              "M sound", "H hands", "D debug", "Q quit")


# ---- display scaling ---------------------------------------------------
def fit_to(frame, width, height):
    """Scale `frame` to fit (width, height) without distortion, centered on
    black bars. Returns the new image."""
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    if (nw, nh) == (width, height):
        return resized
    out = np.zeros((height, width, 3), np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def _scale(img):
    """HUD size factor: 1.0 for a 480 px tall image."""
    return max(0.6, img.shape[0] / 480)


def _panel(img, x0, y0, x1, y1, alpha=0.55):
    """Darken a rectangle (semi-transparent background for text)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x0 < x1 and y0 < y1:
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1 - alpha)).astype(np.uint8)


def _text(img, text, org, scale, color, thickness=1):
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


# ---- HUD pieces -------------------------------------------------------
def draw_status(img, fps, face_found):
    """Top-left: FPS and whether a face is found."""
    k = _scale(img)
    fs = 0.55 * k
    pad = int(8 * k)
    face_text, face_color = ("FACE OK", GREEN) if face_found else ("NO FACE", RED)
    fps_text = f"{int(fps)} FPS"
    (w1, th), _ = cv2.getTextSize(fps_text, FONT, fs, 1)
    (w2, _), _ = cv2.getTextSize(face_text, FONT, fs, 1)
    gap = int(14 * k)
    x, y = int(12 * k), int(12 * k)
    _panel(img, x, y, x + w1 + w2 + gap + 2 * pad, y + th + 2 * pad)
    _text(img, fps_text, (x + pad, y + pad + th), fs, WHITE)
    _text(img, face_text, (x + pad + w1 + gap, y + pad + th), fs, face_color)


def draw_badges(img, recording, max_hands, sound_on):
    """Top-right: REC, sound and 1/2-hand mode."""
    k = _scale(img)
    fs = 0.5 * k
    pad = int(8 * k)
    items = []
    if recording and int(time.monotonic() * 2) % 2 == 0:  # blink twice a second
        items.append(("REC", RED))
    items.append(("SOUND" if sound_on else "MUTED", WHITE if sound_on else GREY))
    items.append((f"{max_hands} HAND{'S' if max_hands > 1 else ''}", WHITE))
    x = img.shape[1] - int(12 * k)
    y = int(12 * k)
    for text, color in items:
        (tw, th), _ = cv2.getTextSize(text, FONT, fs, 1)
        x0 = x - tw - 2 * pad
        _panel(img, x0, y, x, y + th + 2 * pad)
        if text == "REC":
            cv2.circle(img, (x0 - int(10 * k), y + pad + th // 2), int(6 * k), RED, -1, cv2.LINE_AA)
            x0 -= int(20 * k)
        _text(img, text, (x - tw - pad, y + pad + th), fs, color)
        x = x0 - int(8 * k)


def draw_stretch_meter(img, current, best):
    """Top-center: how far you are stretching (in face widths) and your best."""
    if current <= 0 and best <= 0:
        return
    k = _scale(img)
    fs = 0.6 * k
    text = f"STRETCH {current:.1f}x   BEST {best:.1f}x" if current > 0 else f"BEST {best:.1f}x"
    (tw, th), _ = cv2.getTextSize(text, FONT, fs, 2)
    pad = int(8 * k)
    x = (img.shape[1] - tw) // 2
    y = int(12 * k)
    _panel(img, x - pad, y, x + tw + pad, y + th + 2 * pad)
    _text(img, text, (x, y + pad + th), fs, YELLOW if current >= best > 0 else WHITE, 2)


def draw_help(img):
    """Bottom bar with the controls, sized to fit the width."""
    k = _scale(img)
    text = "  |  ".join(HELP_ITEMS)
    fs = 0.5 * k
    (tw, th), _ = cv2.getTextSize(text, FONT, fs, 1)
    max_w = img.shape[1] - int(24 * k)
    if tw > max_w:
        fs *= max_w / tw
        (tw, th), _ = cv2.getTextSize(text, FONT, fs, 1)
    h = img.shape[0]
    bar = th + int(16 * k)
    _panel(img, 0, h - bar, img.shape[1], h, alpha=0.6)
    _text(img, text, ((img.shape[1] - tw) // 2, h - (bar - th) // 2), fs, WHITE)


def draw_debug_lines(frame, lines, top=70, step=26):
    """lines: list of (text, BGR color). Drawn on the camera frame."""
    for i, (text, color) in enumerate(lines):
        y = top + i * step
        cv2.putText(frame, text, (13, y + 1), FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), FONT, 0.55, color, 1, cv2.LINE_AA)


def draw_hand(frame, points, thumb_tip, index_tip):
    """points: (21, 2) pixel coordinates."""
    for x, y in points:
        cv2.circle(frame, (int(x), int(y)), 3, (255, 120, 0), -1, cv2.LINE_AA)
    thumb = tuple(map(int, points[thumb_tip]))
    index = tuple(map(int, points[index_tip]))
    cv2.line(frame, thumb, index, WHITE, 1, cv2.LINE_AA)
    cv2.circle(frame, thumb, 6, RED, -1, cv2.LINE_AA)
    cv2.circle(frame, index, 6, YELLOW, -1, cv2.LINE_AA)


class Toast:
    """A short message shown above the help bar for a moment."""

    def __init__(self, seconds):
        self.seconds = seconds
        self._text = None
        self._until = 0.0

    def show(self, text):
        self._text = text
        self._until = time.monotonic() + self.seconds

    def draw(self, img):
        if self._text is None or time.monotonic() > self._until:
            return
        k = _scale(img)
        fs = 0.65 * k
        h, w = img.shape[:2]
        (tw, th), _ = cv2.getTextSize(self._text, FONT, fs, 2)
        pad = int(12 * k)
        x, y = (w - tw) // 2, h - int(60 * k)
        _panel(img, x - pad, y - th - pad, x + tw + pad, y + pad, alpha=0.7)
        _text(img, self._text, (x, y), fs, WHITE, 2)
