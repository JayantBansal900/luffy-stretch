import numpy as np

from core.smoothing import LandmarkSmoother, OneEuroFilter
from detectors.tracker import Hand


def test_reduces_jitter_when_still():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=1.5, beta=0.01)
    raw, out = [], []
    for i in range(120):
        x = np.array([[300.0, 200.0]]) + rng.normal(0, 2, (1, 2))
        raw.append(x); out.append(f(x, i / 30))
    assert (np.array(out[30:]).std(axis=0) < 0.5 * np.array(raw[30:]).std(axis=0)).all()


def test_follows_fast_motion():
    f = OneEuroFilter(min_cutoff=1.5, beta=0.01)
    for i in range(30):
        y = f(np.array([[i * 30.0, 0.0]]), i / 30)   # 900 px/s
    assert abs(y[0, 0] - 29 * 30) < 60   # under ~2 frames of lag


def test_first_value_passes_through_and_reset():
    f = OneEuroFilter()
    x = np.array([[1.0, 2.0]])
    assert np.allclose(f(x, 0.0), x)
    f.reset()
    assert np.allclose(f(np.array([[50.0, 50.0]]), 1.0), [[50, 50]])


def test_smoother_resets_when_face_disappears():
    s = LandmarkSmoother(1.5, 0.01)
    s.smooth(np.zeros((478, 2)), [], 0.0)
    s.smooth(None, [], 0.033)
    face, _ = s.smooth(np.full((478, 2), 100.0), [], 0.066)
    assert np.allclose(face, 100)   # no blending with the old position


def test_smoother_keeps_hands_separate():
    s = LandmarkSmoother(1.5, 0.01)
    s.smooth(None, [Hand("Left", np.zeros((21, 2))), Hand("Right", np.full((21, 2), 500.0))], 0.0)
    _, hands = s.smooth(None, [Hand("Left", np.zeros((21, 2))), Hand("Right", np.full((21, 2), 500.0))], 0.033)
    assert np.allclose(hands[0].points, 0) and np.allclose(hands[1].points, 500)


def test_disabled_is_passthrough():
    s = LandmarkSmoother(1.5, 0.01, enabled=False)
    face = np.ones((478, 2))
    assert s.smooth(face, [], 0.0)[0] is face
