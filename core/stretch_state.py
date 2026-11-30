"""Grab / stretch logic as a small state machine (one per hand).

    IDLE --pinch closes--> PINCHED --face point picked--> STRETCHING
     ^                       |                                |
     +------ let go ---------+                   let go (fingers open
     |                                           or hand lost)
     |                                                |
     +--- spring settles --- SNAP_BACK <--------------+
                               |  pinch again -> PINCHED

`pull` is the vector from the grabbed point to the finger. While stretching
it follows the finger; after letting go a damped spring pulls it back to zero,
so the stretched skin retracts and wobbles.

This module has no OpenCV or MediaPipe dependency, so it is easy to test.
"""

from enum import Enum

import numpy as np

import config
from utils.landmark import face_width, get_nearest_landmark

SETTLE_OFFSET = 0.5   # px
SETTLE_SPEED = 5.0    # px/s


class Phase(Enum):
    IDLE = "idle"              # nothing happening
    PINCHED = "pinched"        # pinch closed, no face point grabbed yet
    STRETCHING = "stretching"  # a face point is being pulled
    SNAP_BACK = "snap_back"    # let go: skin springs back with a wobble


class StretchState:
    def __init__(self):
        self.phase = Phase.IDLE
        self.anchor_index = -1             # face landmark being pulled
        self.finger = None                 # last index-finger tip (x, y) px
        self.pull = np.zeros(2)            # grabbed point -> finger (px)
        self.face_size = 200.0             # face width (px), updated every frame
        self.velocity = np.zeros(2)        # px/s of `pull`, used by the spring
        self._release_counter = 0
        self._hand_lost_counter = 0

    # ---- queries -------------------------------------------------------
    @property
    def pinch_active(self):
        return self.phase in (Phase.PINCHED, Phase.STRETCHING)

    @property
    def is_warping(self):
        return self.phase in (Phase.STRETCHING, Phase.SNAP_BACK)

    def anchor_point(self, face):
        """Current pixel position of the grabbed landmark. Re-read every frame
        so the anchor follows the face when the head moves."""
        if not self.is_warping or face is None or self.anchor_index < 0:
            return None
        x, y = face[self.anchor_index]
        return int(x), int(y)

    # ---- per-frame update ----------------------------------------------
    def update(self, finger, pinch_ratio, face, dt):
        """Advance one frame.

        finger: (x, y) of the index tip, or None when this hand is not visible.
        pinch_ratio: from utils.pinch.get_pinch_ratio (ignored if finger is None).
        face: (478, 2) pixel landmarks, or None.
        dt: seconds since the previous frame.
        """
        if face is not None:
            self.face_size = face_width(face)

        if finger is None:
            self._hand_lost_counter += 1
            if self._hand_lost_counter > config.HAND_LOST_FRAMES:
                self._let_go()
            # Otherwise keep the last finger position through a short dropout.
        else:
            self._hand_lost_counter = 0
            self.finger = finger
            self._update_pinch(pinch_ratio)

        if self.phase is Phase.PINCHED and face is not None and self.finger is not None:
            # Grab only when the pinch is on (or right next to) the face. The
            # landmark is picked once, at the moment of the grab.
            nearest = get_nearest_landmark(face, *self.finger)
            if np.hypot(*(face[nearest] - self.finger)) <= config.GRAB_RANGE * self.face_size:
                self.anchor_index = nearest
                self.phase = Phase.STRETCHING

        if self.phase is Phase.STRETCHING:
            anchor = self.anchor_point(face)
            if anchor is not None:
                self.pull = np.asarray(self.finger, dtype=float) - anchor
        elif self.phase is Phase.SNAP_BACK:
            self._spring(dt)

    def _update_pinch(self, ratio):
        """Hysteresis: close below PINCH_ON, open only after the fingers stay
        above PINCH_OFF for more than PINCH_RELEASE_FRAMES frames."""
        if not self.pinch_active:
            if ratio < config.PINCH_ON:
                self._start_pinch()
        elif ratio > config.PINCH_OFF:
            self._release_counter += 1
            if self._release_counter > config.PINCH_RELEASE_FRAMES:
                self._let_go()
        else:
            self._release_counter = 0

    # ---- transitions -----------------------------------------------------
    def _start_pinch(self):
        self.phase = Phase.PINCHED
        self.anchor_index = -1
        self.pull = np.zeros(2)
        self.velocity = np.zeros(2)
        self._release_counter = 0

    def _let_go(self):
        if self.phase is Phase.STRETCHING:
            self.phase = Phase.SNAP_BACK
            self.velocity = np.zeros(2)
            self.finger = None
            self._release_counter = 0
        elif self.phase is Phase.PINCHED:
            self.reset()
        # IDLE / SNAP_BACK: nothing to let go of.

    def reset(self):
        self.phase = Phase.IDLE
        self.anchor_index = -1
        self.finger = None
        self.pull = np.zeros(2)
        self.velocity = np.zeros(2)
        self._release_counter = 0

    def _spring(self, dt):
        """Damped spring pulling `pull` back to zero (semi-implicit Euler)."""
        dt = min(max(dt, 0.0), config.MAX_SPRING_DT)
        accel = -config.SPRING_STIFFNESS * self.pull - config.SPRING_DAMPING * self.velocity
        self.velocity = self.velocity + accel * dt
        self.pull = self.pull + self.velocity * dt
        if np.linalg.norm(self.pull) < SETTLE_OFFSET and np.linalg.norm(self.velocity) < SETTLE_SPEED:
            self.reset()
