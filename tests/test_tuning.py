import json

import numpy as np
import pytest

import config
from core import tuning
from core.smoothing import LandmarkSmoother
from effects.skin_pull import skin_offset
from utils.tuner_window import render_panel


@pytest.fixture(autouse=True)
def restore_config():
    saved = tuning.current()
    yield
    for attr, value in saved.items():
        setattr(config, attr, value)


def test_every_default_fits_its_slider():
    for p in tuning.PARAMS:
        value = tuning.DEFAULTS[p.attr]
        assert p.lo <= p.to_slider(value) <= p.hi, p.label
        assert p.to_value(p.to_slider(value)) == pytest.approx(float(value)), p.label


def test_apply_changes_effects_live():
    before = skin_offset((10_000, 0), 200)[0]
    tuning.apply({"MAX_STRETCH": 1.1})
    assert config.MAX_STRETCH == 1.1
    assert skin_offset((10_000, 0), 200)[0] == pytest.approx(220, abs=1)
    assert before != pytest.approx(220, abs=1)


def test_apply_clamps_and_ignores_junk():
    applied = tuning.apply({"MAX_STRETCH": 99999, "WARP_RADIUS": -5, "NOPE": 1,
                            "STRETCH_FOLLOW": "big", "GRAB_RANGE": float("nan"), "SPRING_DAMPING": True})
    assert config.MAX_STRETCH == 1.5 and config.WARP_RADIUS == 0.15
    assert set(applied) == {"MAX_STRETCH", "WARP_RADIUS"}


def test_pinch_off_kept_above_pinch_on():
    tuning.apply({"PINCH_ON": 0.7, "PINCH_OFF": 0.5})
    assert config.PINCH_OFF >= config.PINCH_ON + tuning.PINCH_GAP - 1e-9


def test_smoothing_switch_is_bool():
    tuning.apply({"SMOOTHING": 0})
    assert config.SMOOTHING is False
    tuning.apply({"SMOOTHING": 1})
    assert config.SMOOTHING is True


def test_save_only_changes_and_load_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    tuning.apply({"WARP_RADIUS": 0.5, "SPRING_DAMPING": 6})
    saved = tuning.save(path)
    assert json.loads(path.read_text()) == {"WARP_RADIUS": 0.5, "SPRING_DAMPING": 6} == saved

    tuning.reset()
    assert config.WARP_RADIUS == tuning.DEFAULTS["WARP_RADIUS"]
    tuning.load(path)
    assert config.WARP_RADIUS == 0.5 and config.SPRING_DAMPING == 6


def test_save_with_defaults_removes_file(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{}")
    tuning.reset()
    assert tuning.save(path) == {}
    assert not path.exists()


@pytest.mark.parametrize("content", ["not json", "[1, 2]", ""])
def test_broken_settings_file_is_ignored(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content)
    assert tuning.load(path) == {}


def test_missing_file_is_fine(tmp_path):
    assert tuning.load(tmp_path / "nope.json") == {}


def test_smoother_params_change_live():
    s = LandmarkSmoother(1.5, 0.01)
    s.smooth(np.zeros((478, 2)), [], 0.0)
    s.set_params(5.0, 0.05, enabled=True)
    assert s._face.min_cutoff == 5.0 and s._face.beta == 0.05
    s.set_params(5.0, 0.05, enabled=False)
    face = np.ones((478, 2))
    assert s.smooth(face, [], 0.1)[0] is face


def test_panel_renders():
    tuning.apply({"WARP_RADIUS": 0.5})
    img = render_panel()
    assert img.ndim == 3 and img.shape[1] == 520
