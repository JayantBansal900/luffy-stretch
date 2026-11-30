"""Luffy Stretch: pinch your skin and pull it like rubber.

Run:  python main.py
Keys: F full screen | T settings sliders | S screenshot | R start/stop recording
      M sound on/off | H switch 1/2 hands | D debug overlay | Q or Esc quit
"""

import sys

import cv2
import numpy as np

import config
from core.recorder import Recorder
from core.smoothing import LandmarkSmoother
from core import tuning
from core.stretch_state import Phase, StretchState
from core.video import Camera, FpsCounter
from detectors.tracker import HAND_LABELS, Tracker
from effects.comic import ComicBurst
from effects.face_mesh import draw_face_mesh
from effects.skin_pull import apply_skin_pull, keep_hands
from utils import ui
from utils.display import Display
from utils.sound import Sound
from utils.pinch import INDEX_TIP, THUMB_TIP, get_pinch_ratio
from utils.tuner_window import CHANGED, CLOSED, TunerWindow

KEY_ESC = 27


def check_models():
    missing = [p for p in (config.FACE_MODEL_PATH, config.HAND_MODEL_PATH) if not p.exists()]
    if missing:
        sys.exit("Missing model file(s): " + ", ".join(str(p) for p in missing))


def apply_warps(frame, face, states, hands=()):
    """Pull the skin for every hand that is grabbing or springing back (it
    retracts during snap-back, because `pull` springs back to zero). The hands
    are pasted back on top so the fingers stay sharp, holding the skin."""
    out = frame
    for state in states.values():
        anchor = state.anchor_point(face)
        if anchor is not None:
            out = apply_skin_pull(out, anchor, state.pull, state.face_size)
    return keep_hands(out, frame, [hand.points for hand in hands])


def draw_debug(frame, face, hands, ratios, states):
    for hand in hands:
        ui.draw_hand(frame, hand.points, THUMB_TIP, INDEX_TIP)
    if face is not None:
        # Show the mesh bent by the first hand that is warping, if any.
        warping = next((s for s in states.values() if s.is_warping and s.anchor_index >= 0), None)
        if warping:
            draw_face_mesh(frame, face, warping.anchor_index, warping.pull, warping.face_size)
        else:
            draw_face_mesh(frame, face)
    for state in states.values():
        anchor = state.anchor_point(face)
        if anchor is not None:
            cv2.circle(frame, anchor, 6, (255, 255, 0), 2)

    lines = []
    for label, state in states.items():
        if label not in ratios and state.phase is Phase.IDLE:
            continue
        text = f"{label}: {state.phase.value}"
        if label in ratios:
            text += f"  pinch {ratios[label]:.2f}"
        if state.is_warping:
            text += f"  pt {state.anchor_index}  pull ({int(state.pull[0])}, {int(state.pull[1])})"
        lines.append((text, ui.GREEN if state.pinch_active else ui.WHITE))
    ui.draw_debug_lines(frame, lines)


def handle_key(key, frame_clean, fps_value, recorder, tracker, states, toast):
    """Returns False when the app should quit."""
    if key in (KEY_ESC, ord("q")):
        return False

    if key == ord("s"):
        try:
            toast.show(f"Saved {recorder.screenshot(frame_clean).name}")
        except OSError as err:
            toast.show(str(err))

    elif key == ord("r"):
        if recorder.recording:
            toast.show(f"Saved {recorder.stop().name}")
        else:
            h, w = frame_clean.shape[:2]
            fps = min(max(fps_value, 5.0), 60.0) if fps_value > 0 else 20.0
            try:
                recorder.start((w, h), fps)
                toast.show("Recording... press R to stop")
            except OSError as err:
                toast.show(str(err))

    elif key == ord("h"):
        n = 1 if tracker.max_hands == 2 else 2
        tracker.set_max_hands(n)
        for state in states.values():
            state.reset()
        toast.show(f"{n} hand mode")

    return True


def save_settings(toast):
    changed = tuning.save(config.SETTINGS_PATH)
    toast.show(f"Saved {len(changed)} setting(s)" if changed else "Settings back to defaults")


def pinch_point(hand):
    """Where the skin is held: between the thumb tip and the index tip."""
    x, y = (hand.points[THUMB_TIP] + hand.points[INDEX_TIP]) / 2
    return int(x), int(y)


def stretch_amount(state):
    """How far a hand is stretching, in face widths (0 when not stretching)."""
    if state.phase is not Phase.STRETCHING:
        return 0.0
    return float(np.hypot(*state.pull)) / state.face_size


class Extras:
    """Snap-back 'BOING!' burst and sound, and the stretch record."""

    def __init__(self):
        self.comic = ComicBurst()
        self.sound = Sound(config.SOUND)
        self.current = 0.0
        self.best = 0.0

    def before_update(self, states):
        """Remember each hand's stretch, to know how big a release was."""
        return {label: stretch_amount(st) for label, st in states.items()}

    def after_update(self, states, before, face, toast):
        for label, st in states.items():
            released = before[label] > 0 and st.phase is Phase.SNAP_BACK
            amount = before[label]
            if not released or amount < config.COMIC_MIN_STRETCH:
                continue
            anchor = st.anchor_point(face)
            if anchor is not None and config.COMIC_EFFECT:
                self.comic.trigger(anchor, st.face_size, st.pull)
            self.sound.boing()
            if amount >= self.best:
                toast.show(f"New record: {amount:.1f}x your face!")
        self.current = max((stretch_amount(st) for st in states.values()), default=0.0)
        self.best = max(self.best, self.current)


def run():
    check_models()
    loaded = tuning.load(config.SETTINGS_PATH)
    states = {label: StretchState() for label in HAND_LABELS}
    smoother = LandmarkSmoother(config.SMOOTH_MIN_CUTOFF, config.SMOOTH_BETA, config.SMOOTHING)
    fps = FpsCounter()
    toast = ui.Toast(config.TOAST_SECONDS)
    recorder = Recorder(config.CAPTURE_DIR)
    extras = Extras()
    show_debug = config.SHOW_DEBUG_ON_START
    tuner = TunerWindow()
    if loaded:
        toast.show(f"Loaded {len(loaded)} tuned setting(s)")
    prev_ms = None

    with Camera(config.CAMERA_INDEX, config.FRAME_WIDTH, config.FRAME_HEIGHT) as camera, \
         Tracker(config.FACE_MODEL_PATH, config.HAND_MODEL_PATH, config.MAX_HANDS) as tracker:
        display = None
        try:
            while True:
                frame, timestamp_ms = camera.read()
                if frame is None:
                    print("Camera stopped sending frames.")
                    break
                if display is None:
                    h, w = frame.shape[:2]
                    display = Display(config.WINDOW_NAME, (w, h), config.WINDOW_SCALE,
                                      config.START_FULLSCREEN)
                dt = 0.0 if prev_ms is None else (timestamp_ms - prev_ms) / 1000
                prev_ms = timestamp_ms

                face, hands = tracker.detect(frame, timestamp_ms)
                face, hands = smoother.smooth(face, hands, timestamp_ms / 1000)

                by_label = {hand.label: hand for hand in hands}
                ratios = {}
                before = extras.before_update(states)
                for label, state in states.items():
                    hand = by_label.get(label)
                    if hand is None:
                        state.update(None, None, face, dt)
                    else:
                        ratios[label] = get_pinch_ratio(hand.points)
                        state.update(pinch_point(hand), ratios[label], face, dt)
                extras.after_update(states, before, face, toast)

                # Effect first, overlays on top so text is never warped.
                frame = apply_warps(frame, face, states, hands)
                extras.comic.draw(frame)
                if show_debug:
                    draw_debug(frame, face, hands, ratios, states)

                # Recordings and screenshots get the effect, without the HUD.
                recorder.write(frame)
                frame_clean = frame

                fps_value = fps.tick()
                view = display.prepare(frame)
                ui.draw_status(view, fps_value, face is not None)
                ui.draw_badges(view, recorder.recording, tracker.max_hands, extras.sound.enabled)
                ui.draw_stretch_meter(view, extras.current, extras.best)
                ui.draw_help(view)
                toast.draw(view)
                display.show(view)
                key = cv2.waitKey(1) & 0xFF

                events = tuner.poll()
                if CHANGED in events:
                    smoother.set_params(config.SMOOTH_MIN_CUTOFF, config.SMOOTH_BETA, config.SMOOTHING)
                if CLOSED in events:
                    save_settings(toast)

                if key == ord("d"):
                    show_debug = not show_debug
                elif key == ord("f"):
                    display.toggle_fullscreen()
                elif key == ord("m"):
                    if extras.sound.available:
                        toast.show("Sound on" if extras.sound.toggle() else "Sound off")
                    else:
                        toast.show("Sound needs Windows")
                elif key == ord("t"):
                    if tuner.is_open:
                        tuner.close()
                        save_settings(toast)
                    else:
                        tuner.open(x=display.width + 40)
                        toast.show("Settings open: changes apply live")
                elif not handle_key(key, frame_clean, fps_value, recorder, tracker, states, toast):
                    break
                if display.is_closed():
                    break  # window closed with the X button
        finally:
            if tuner.is_open:
                tuner.close()
                tuning.save(config.SETTINGS_PATH)
            saved = recorder.stop()
            if saved:
                print(f"Recording saved to {saved}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
