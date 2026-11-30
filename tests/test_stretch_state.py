import numpy as np

from config import HAND_LOST_FRAMES, PINCH_RELEASE_FRAMES
from core.stretch_state import Phase, StretchState

DT = 1 / 30
CLOSED, MIDDLE, OPEN = 0.1, 0.45, 0.9   # PINCH_ON=0.35, PINCH_OFF=0.55
FINGER = (300, 200)


def grabbed(face):
    s = StretchState()
    s.update(FINGER, CLOSED, face, DT)
    return s


FAR = (600, 400)   # finger position after pulling


def release(s, face, finger=FAR):
    """Open the fingers where they are (after a pull, that is far away)."""
    for _ in range(PINCH_RELEASE_FRAMES + 1):
        s.update(finger, OPEN, face, DT)


def test_pinch_with_face_starts_stretch(face_grid):
    s = grabbed(face_grid())
    assert s.phase is Phase.STRETCHING and s.anchor_index >= 0


def test_pinch_away_from_face_waits_until_finger_reaches_face(face_grid):
    s = StretchState()
    s.update((620, 470), CLOSED, face_grid(), DT)    # pinch in empty space
    assert s.phase is Phase.PINCHED
    s.update(FINGER, CLOSED, face_grid(), DT)        # move onto the face
    assert s.phase is Phase.STRETCHING


def test_pull_follows_finger_and_retracts_on_snap_back(face_grid):
    face = face_grid()
    s = grabbed(face)
    s.update(FAR, CLOSED, face, DT)
    anchor = np.array(s.anchor_point(face))
    assert np.allclose(s.pull, np.array(FAR) - anchor)
    release(s, face)
    lengths = []
    for _ in range(10):
        s.update(None, None, face, DT)
        lengths.append(np.linalg.norm(s.pull))
    assert lengths[-1] < lengths[0]


def test_pinch_without_face_waits_then_grabs(face_grid):
    s = StretchState()
    s.update(FINGER, CLOSED, None, DT)
    assert s.phase is Phase.PINCHED
    s.update(FINGER, CLOSED, face_grid(), DT)
    assert s.phase is Phase.STRETCHING


def test_anchor_picked_once_not_every_frame(face_grid):
    s = grabbed(face_grid())
    first = s.anchor_index
    s.update((500, 400), CLOSED, face_grid(), DT)
    assert s.anchor_index == first


def test_anchor_follows_face(face_grid):
    s = grabbed(face_grid())
    x0, _ = s.anchor_point(face_grid())
    x1, _ = s.anchor_point(face_grid(dx=32))
    assert x1 - x0 == 32


def test_pull_points_toward_finger(face_grid):
    s = grabbed(face_grid())
    s.update((600, s.anchor_point(face_grid())[1]), CLOSED, face_grid(), DT)
    assert s.pull[0] > 0 and abs(s.pull[1]) < 1e-6


def test_dead_zone_keeps_grab(face_grid):
    s = grabbed(face_grid())
    for _ in range(50):
        s.update(FINGER, MIDDLE, face_grid(), DT)
    assert s.phase is Phase.STRETCHING


def test_brief_open_flicker_does_not_release(face_grid):
    s = grabbed(face_grid())
    for _ in range(3):
        s.update(FINGER, OPEN, face_grid(), DT)
        s.update(FINGER, CLOSED, face_grid(), DT)
    assert s.phase is Phase.STRETCHING


def test_letting_go_snaps_back_then_settles(face_grid):
    face = face_grid()
    s = grabbed(face)
    s.update(FAR, CLOSED, face, DT)
    start = np.linalg.norm(s.pull)
    release(s, face)
    assert s.phase is Phase.SNAP_BACK

    overshoot = False
    for _ in range(300):  # 10 seconds
        s.update(FAR, OPEN, face, DT)
        if s.phase is Phase.SNAP_BACK and np.dot(s.pull, (1, 1)) < 0:
            overshoot = True  # wobbles past the rest position
        if s.phase is Phase.IDLE:
            break
    assert start > 50
    assert overshoot
    assert s.phase is Phase.IDLE and np.allclose(s.pull, 0)


def test_spring_survives_huge_dt(face_grid):
    face = face_grid()
    s = grabbed(face)
    s.update(FAR, CLOSED, face, DT)
    release(s, face)
    for _ in range(200):
        s.update(None, None, face, 5.0)   # very slow frames
    assert s.phase is Phase.IDLE


def test_pinch_during_snap_back_grabs_again(face_grid):
    face = face_grid()
    s = grabbed(face)
    s.update(FAR, CLOSED, face, DT)
    release(s, face)
    s.update(FINGER, CLOSED, face, DT)
    assert s.phase is Phase.STRETCHING


def test_short_hand_loss_keeps_grab_long_loss_snaps_back(face_grid):
    s = grabbed(face_grid())
    s.update(FAR, CLOSED, face_grid(), DT)
    for _ in range(HAND_LOST_FRAMES):
        s.update(None, None, face_grid(), DT)
    assert s.phase is Phase.STRETCHING and s.finger == FAR
    s.update(None, None, face_grid(), DT)
    assert s.phase is Phase.SNAP_BACK


def test_hand_loss_while_pinched_without_face_resets():
    s = StretchState()
    s.update(FINGER, CLOSED, None, DT)
    for _ in range(HAND_LOST_FRAMES + 1):
        s.update(None, None, None, DT)
    assert s.phase is Phase.IDLE


def test_open_hand_does_not_start_pinch(face_grid):
    s = StretchState()
    s.update(FINGER, OPEN, face_grid(), DT)
    assert s.phase is Phase.IDLE
