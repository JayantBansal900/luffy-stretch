import io
import wave

import numpy as np
import pytest

import config
from core.stretch_state import Phase, StretchState
from detectors.tracker import Hand
from effects.comic import ComicBurst, DURATION
from utils import ui
from utils.sound import Sound, make_boing


def test_fit_to_keeps_shape_and_letterboxes():
    frame = np.full((480, 640, 3), 200, np.uint8)
    out = ui.fit_to(frame, 1920, 1080)
    assert out.shape == (1080, 1920, 3)
    assert out[:, :100].max() == 0 and out[:, -100:].max() == 0   # side bars
    assert out[540, 960].tolist() == [200, 200, 200]
    assert ui.fit_to(frame, 960, 720).shape == (720, 960, 3)        # same ratio: no bars


def test_hud_draws_at_any_size():
    for w, h in ((640, 480), (1920, 1080), (320, 240)):
        img = np.zeros((h, w, 3), np.uint8)
        ui.draw_status(img, 30, True)
        ui.draw_badges(img, True, 2, False)
        ui.draw_stretch_meter(img, 1.5, 2.0)
        ui.draw_help(img)
        toast = ui.Toast(1)
        toast.show("hello")
        toast.draw(img)
        assert img.any()


def test_boing_is_a_valid_wav():
    data = make_boing()
    with wave.open(io.BytesIO(data)) as wav:
        assert wav.getnchannels() == 1 and wav.getnframes() > 1000


def test_sound_toggle_and_disabled_play():
    s = Sound(enabled=False)
    assert not s.enabled
    s.boing()  # disabled: does nothing, never raises
    if s.available:
        assert s.toggle() is True
        assert s.toggle() is False


def test_comic_burst_draws_then_expires():
    frame = np.zeros((480, 640, 3), np.uint8)
    burst = ComicBurst()
    burst.trigger((300, 250), 200, (-1, 0))
    start = burst._bursts[0]["start"]
    burst.draw(frame, now=start + 0.2)
    assert frame.any() and burst.active
    burst.draw(frame, now=start + DURATION + 0.1)
    assert not burst.active


def test_pinch_point_is_between_thumb_and_index():
    from main import pinch_point
    points = np.zeros((21, 2), np.float32)
    points[4] = (100, 200)
    points[8] = (140, 220)
    assert pinch_point(Hand("Right", points)) == (120, 210)


def test_release_triggers_burst_and_record(face_grid):
    from main import Extras
    face = face_grid()
    extras = Extras()
    extras.sound.enabled = False
    toast = ui.Toast(1)
    st = StretchState()
    st.phase, st.anchor_index, st.face_size = Phase.STRETCHING, 100, 200.0
    st.pull = np.array([200.0, 0.0])                     # 1x the face width
    states = {"Right": st}

    before = extras.before_update(states)
    extras.after_update(states, before, face, toast)
    assert extras.current == pytest.approx(1.0) and extras.best == pytest.approx(1.0)
    assert not extras.comic.active

    before = extras.before_update(states)
    st._let_go()                                          # fingers open
    extras.after_update(states, before, face, toast)
    assert extras.comic.active
    assert extras.current == 0 and extras.best == pytest.approx(1.0)


def test_small_release_stays_quiet(face_grid):
    from main import Extras
    extras = Extras()
    extras.sound.enabled = False
    st = StretchState()
    st.phase, st.anchor_index, st.face_size = Phase.STRETCHING, 100, 200.0
    st.pull = np.array([0.2 * 200.0, 0.0])
    states = {"Right": st}
    before = extras.before_update(states)
    st._let_go()
    extras.after_update(states, before, face_grid(), ui.Toast(1))
    assert config.COMIC_MIN_STRETCH > 0.2 and not extras.comic.active
