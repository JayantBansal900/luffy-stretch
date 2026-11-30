import numpy as np
import pytest

import config
from effects.face_mesh import draw_face_mesh
from effects.skin_pull import (
    FOLD_SAFETY,
    apply_skin_pull,
    displace_points,
    falloff,
    hand_mask,
    keep_hands,
    skin_offset,
    warp_radius,
)
from utils.landmark import get_nearest_landmark

FS = 275.0  # face width used in these tests


@pytest.fixture
def frame():
    return np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)


def test_falloff_edges():
    assert falloff(0, 100) == pytest.approx(1)
    assert falloff(100, 100) == pytest.approx(0)
    assert falloff(500, 100) == pytest.approx(0)
    assert 0 < falloff(50, 100) < 0.5          # tent: drops quickly near the peak


def test_radius_grows_with_stretch():
    assert warp_radius((0, 0), FS) == pytest.approx(config.WARP_RADIUS * FS)
    assert warp_radius((300, 0), FS) == pytest.approx(300 * FOLD_SAFETY)
    assert warp_radius((0, 0), 2 * FS) == pytest.approx(2 * config.WARP_RADIUS * FS)


def test_skin_follows_small_pulls_and_resists_big_ones():
    assert np.allclose(skin_offset((0, 0), FS), 0)
    small = skin_offset((10, 0), FS)
    assert small[0] == pytest.approx(10 * config.STRETCH_FOLLOW, rel=0.02) and small[1] == 0
    big = skin_offset((0, 10_000), FS)
    assert big[0] == 0 and big[1] == pytest.approx(config.MAX_STRETCH * FS)
    xs = [skin_offset((d, 0), FS)[0] for d in range(0, 600, 20)]
    assert all(b > a for a, b in zip(xs, xs[1:]))        # always increasing


def test_zero_pull_is_identity(frame):
    assert np.array_equal(apply_skin_pull(frame, (320, 240), (0, 0), FS), frame)


def test_anchor_pixel_lands_where_the_skin_moves():
    img = np.zeros((480, 640, 3), np.uint8)
    img[238:243, 318:323] = 255                           # dot at the anchor
    pull = (60, -30)
    off = skin_offset(pull, FS)
    out = apply_skin_pull(img, (320, 240), pull, FS)
    x, y = int(round(320 + off[0])), int(round(240 + off[1]))
    assert out[y - 1:y + 2, x - 1:x + 2].max() > 150
    assert out[240, 320].max() < 150                      # and it left its old place


def test_only_the_pulled_area_changes(frame):
    pull = (80, 40)
    out = apply_skin_pull(frame, (320, 240), pull, FS)
    r = int(np.ceil(warp_radius(skin_offset(pull, FS), FS))) + 2
    changed = np.argwhere(np.any(out != frame, axis=2))
    assert changed.size
    assert changed[:, 1].min() >= 320 - r and changed[:, 1].max() <= 320 + r
    assert changed[:, 0].min() >= 240 - r and changed[:, 0].max() <= 240 + r


def test_warp_never_folds():
    # The forward map keeps neighbours in order: no skin is flipped over.
    for pull in ((20, 0), (120, 0), (500, 0), (90, 90)):
        off = skin_offset(pull, FS)
        xs = np.arange(0, 640, 2.0)
        pts = np.column_stack((xs, np.full_like(xs, 240.0)))
        moved = displace_points(pts, (320, 240), off, FS)
        assert np.all(np.diff(moved[:, 0]) > 0), pull


@pytest.mark.parametrize("anchor", [(0, 0), (639, 479), (-50, 240), (320.7, 240.2)])
def test_edges_and_float_input(frame, anchor):
    assert apply_skin_pull(frame, anchor, (60.5, -40.2), FS).shape == frame.shape


def test_displace_points_moves_anchor_fully():
    pts = np.array([[320.0, 240.0], [320.0 + 500, 240.0]])
    moved = displace_points(pts, (320, 240), (50, 0), FS)
    assert moved[0, 0] == pytest.approx(370) and moved[1, 0] == pytest.approx(820)


def test_hand_mask_covers_the_hand_only():
    pts = np.array([[300 + 10 * (i % 5), 200 + 12 * (i // 5)] for i in range(21)], np.float32)
    mask = hand_mask((480, 640, 3), pts)
    assert mask[220, 320] == pytest.approx(1.0, abs=0.01)
    assert mask[10, 10] == 0 and mask.max() <= 1.0


def test_keep_hands_restores_the_hand_pixels(frame):
    pts = np.array([[300 + 10 * (i % 5), 200 + 12 * (i // 5)] for i in range(21)], np.float32)
    warped = np.zeros_like(frame)
    out = keep_hands(warped, frame, [pts])
    assert np.array_equal(out[220, 320], frame[220, 320])    # hand centre is from the original
    assert out[10, 10].sum() == 0                            # elsewhere the warped image stays
    assert keep_hands(frame, frame, [pts]) is frame           # nothing warped: untouched


def test_nearest_landmark(face_grid):
    face = face_grid()
    assert get_nearest_landmark(face, *face[100]) == 100


def test_mesh_drawing_does_not_crash(frame, face_grid):
    draw_face_mesh(frame, face_grid(), 50, np.array([20.5, -10.2]), FS)
    draw_face_mesh(frame, face_grid())


def test_face_width(face_grid):
    from utils.landmark import face_width
    assert face_width(face_grid()) == pytest.approx(200)
    assert face_width(np.zeros((478, 2))) > 0   # never zero
