"""One-Euro filter (Casiez et al., 2012): removes landmark jitter when you
hold still, but follows quickly when you move fast."""

import math

import numpy as np


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff = min_cutoff  # Hz; lower = smoother when still, more lag
        self.beta = beta              # higher = less lag on fast moves
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        """x: (N, 2) points, t: time in seconds. Returns the filtered points."""
        x = np.asarray(x, dtype=np.float32)
        if self._x is None or x.shape != self._x.shape:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x

        dt = t - self._t
        if dt <= 0:
            return self._x

        a_d = self._alpha(self.d_cutoff, dt)
        dx = a_d * (x - self._x) / dt + (1 - a_d) * self._dx

        # Per point: the faster it moves, the higher the cutoff (less smoothing).
        speed = np.linalg.norm(dx, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        tau = 1.0 / (2 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)

        self._x = (a * x + (1 - a) * self._x).astype(np.float32)
        self._dx, self._t = dx, t
        return self._x


class LandmarkSmoother:
    """One filter for the face and one per hand label. A filter is reset when
    its face or hand disappears, so it never blends with an old position."""

    def __init__(self, min_cutoff, beta, enabled=True):
        self.enabled = enabled
        self.min_cutoff, self.beta = min_cutoff, beta
        self._face = self._make()
        self._hands = {}

    def _make(self):
        return OneEuroFilter(self.min_cutoff, self.beta)

    def set_params(self, min_cutoff, beta, enabled):
        """Change the filter live (used by the Settings window)."""
        self.min_cutoff, self.beta = min_cutoff, beta
        for f in [self._face, *self._hands.values()]:
            f.min_cutoff, f.beta = min_cutoff, beta
        if enabled and not self.enabled:
            # Start fresh instead of blending with positions from before.
            self._face.reset()
            for f in self._hands.values():
                f.reset()
        self.enabled = enabled

    def smooth(self, face, hands, t):
        if not self.enabled:
            return face, hands

        if face is None:
            self._face.reset()
        else:
            face = self._face(face, t)

        seen = set()
        for hand in hands:
            seen.add(hand.label)
            f = self._hands.setdefault(hand.label, self._make())
            hand.points = f(hand.points, t)
        for label, f in self._hands.items():
            if label not in seen:
                f.reset()
        return face, hands
