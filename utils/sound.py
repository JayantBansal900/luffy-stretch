"""A rubbery 'boing' when a big stretch snaps back.

The sound is made with numpy (no audio file needed) and played with the
built-in `winsound` module on Windows. On other systems it is silent.
"""

import io
import threading
import wave

import numpy as np

try:
    import winsound
except ImportError:  # not Windows
    winsound = None

RATE = 22050


def make_boing(duration=0.5, start_hz=480.0, end_hz=110.0, wobble_hz=14.0, volume=0.5):
    """WAV bytes of a falling, wobbling tone (a cartoon spring)."""
    t = np.linspace(0, duration, int(RATE * duration), endpoint=False)
    sweep = end_hz + (start_hz - end_hz) * np.exp(-t * 7.0)        # pitch falls fast, then slow
    wobble = 1.0 + 0.12 * np.sin(2 * np.pi * wobble_hz * t) * np.exp(-t * 4.0)
    phase = 2 * np.pi * np.cumsum(sweep * wobble) / RATE
    tone = np.sin(phase) + 0.3 * np.sin(2 * phase)                 # a bit of body
    envelope = np.minimum(t / 0.008, 1.0) * np.exp(-t * 5.5)         # quick attack, decay
    samples = (tone / 1.3 * envelope * volume * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(samples.tobytes())
    return buf.getvalue()


class Sound:
    def __init__(self, enabled=True):
        self.available = winsound is not None
        self.enabled = enabled and self.available
        self._boing = make_boing() if self.available else b""

    def toggle(self):
        if self.available:
            self.enabled = not self.enabled
        return self.enabled

    def boing(self):
        """Play without blocking the video loop."""
        if not self.enabled:
            return
        # winsound cannot play from memory asynchronously, so use a thread.
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        try:
            winsound.PlaySound(self._boing, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        except RuntimeError:
            pass  # no audio device
