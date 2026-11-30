"""The Settings window: one OpenCV slider per tunable value, plus a panel
that shows the real values with units (sliders can only show integers)."""

import cv2
import numpy as np

import config
from core import tuning

WINDOW = "Luffy Settings"
RESET = "Reset"
PANEL_WIDTH = 520
ROW = 24

CHANGED = "changed"
CLOSED = "closed"


def _noop(_):
    pass


class TunerWindow:
    def __init__(self):
        self.is_open = False
        self._last = {}

    def open(self, x=None, y=0):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        for p in tuning.PARAMS:
            cv2.createTrackbar(p.label, WINDOW, p.to_slider(getattr(config, p.attr)), p.hi, _noop)
            cv2.setTrackbarMin(p.label, WINDOW, p.lo)
        cv2.createTrackbar(RESET, WINDOW, 0, 1, _noop)
        if x is not None:
            cv2.moveWindow(WINDOW, x, y)
        self.is_open = True
        self._last = self._read()
        self._draw_panel()

    def close(self):
        if self.is_open:
            self.is_open = False
            try:
                cv2.destroyWindow(WINDOW)
            except cv2.error:
                pass  # already closed with the X button

    def poll(self):
        """Read the sliders. Returns a set of events: CHANGED when a value
        changed (config is already updated), CLOSED when the user closed the
        window with its X button."""
        if not self.is_open:
            return set()
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            self.is_open = False
            return {CLOSED}

        if cv2.getTrackbarPos(RESET, WINDOW) == 1:
            tuning.reset()
            cv2.setTrackbarPos(RESET, WINDOW, 0)
            self._sync_sliders()
            self._last = self._read()
            self._draw_panel()
            return {CHANGED}

        values = self._read()
        if values == self._last:
            return set()
        changed = {
            p.attr: p.to_value(values[p.label])
            for p in tuning.PARAMS
            if values[p.label] != self._last.get(p.label)
        }
        tuning.apply(changed)
        self._sync_sliders()  # e.g. Pinch off was pushed above Pinch on
        self._last = self._read()
        self._draw_panel()
        return {CHANGED}

    def _read(self):
        return {p.label: cv2.getTrackbarPos(p.label, WINDOW) for p in tuning.PARAMS}

    def _sync_sliders(self):
        for p in tuning.PARAMS:
            pos = p.to_slider(getattr(config, p.attr))
            if cv2.getTrackbarPos(p.label, WINDOW) != pos:
                cv2.setTrackbarPos(p.label, WINDOW, pos)

    def _draw_panel(self):
        cv2.imshow(WINDOW, render_panel())


def render_panel():
    """Image listing every setting, its real value and what it does."""
    rows = len(tuning.PARAMS)
    img = np.full((rows * ROW + 64, PANEL_WIDTH, 3), 30, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, p in enumerate(tuning.PARAMS):
        value = getattr(config, p.attr)
        if p.attr == "SMOOTHING":
            text = "on" if value else "off"
        elif p.label.endswith("%"):
            text = f"{value * 100:.0f}%"
        elif isinstance(value, float):
            text = f"{value:.3g}"
        else:
            text = str(value)
        if p.unit:
            text += f" {p.unit}"
        changed = value != tuning.DEFAULTS[p.attr]
        color = (0, 220, 255) if changed else (230, 230, 230)
        y = 22 + i * ROW
        cv2.putText(img, p.label, (10, y), font, 0.45, color, 1, cv2.LINE_AA)
        cv2.putText(img, text, (130, y), font, 0.45, color, 1, cv2.LINE_AA)
        cv2.putText(img, p.hint, (220, y), font, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    y = rows * ROW + 30
    cv2.putText(img, "Yellow = changed. Saved to settings.json when you close (T).",
                (10, y), font, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(img, "Set Reset to 1 to go back to the defaults in config.py.",
                (10, y + 22), font, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    return img
