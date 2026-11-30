"""The main window: shows the camera frame scaled up to the window (or the
whole screen in full-screen mode) without stretching it out of shape."""

import cv2

from utils.ui import fit_to


class Display:
    def __init__(self, name, frame_size, scale=1.5, fullscreen=False):
        self.name = name
        fw, fh = frame_size
        self._window_size = (int(fw * scale), int(fh * scale))
        # NORMAL (not AUTOSIZE) so the window can be resized and go full screen.
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(name, *self._window_size)
        self.fullscreen = False
        if fullscreen:
            self.toggle_fullscreen()

    @property
    def width(self):
        return self._window_size[0]

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        mode = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, mode)
        if not self.fullscreen:
            cv2.resizeWindow(self.name, *self._window_size)
        return self.fullscreen

    def size(self):
        """Current drawing area of the window in pixels."""
        try:
            _, _, w, h = cv2.getWindowImageRect(self.name)
        except cv2.error:
            w = h = -1
        if w < 50 or h < 50:   # not shown yet / minimized
            return self._window_size
        return w, h

    def prepare(self, frame):
        """The frame scaled to the window, ready for the HUD to be drawn on."""
        return fit_to(frame, *self.size())

    def show(self, image):
        cv2.imshow(self.name, image)

    def is_closed(self):
        """True after the user closed the window with its X button."""
        try:
            return cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True
