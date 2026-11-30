import pytest

from utils.pinch import get_pinch_ratio


def test_ratio_is_scale_invariant(make_hand):
    near = get_pinch_ratio(make_hand(gap=0.3, size=150))
    far = get_pinch_ratio(make_hand(gap=0.3, size=40))
    assert near == pytest.approx(0.3)
    assert far == pytest.approx(0.3)


def test_zero_hand_size_is_inf(make_hand):
    assert get_pinch_ratio(make_hand(gap=0.3, size=0)) == float("inf")
