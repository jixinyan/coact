"""coact_aa.gripper: the S1 gripper as measured in ActiveArena (scripts/activearena/gripper_probe.py) - the opening
between the pads as the reading, the simulator's command for an opening, and the close kept near the fingers."""

import numpy as np
import pytest

from coact_aa import gripper as G


def test_full_opening_is_ten_centimetres():
    assert G.OPEN_GAP_M == pytest.approx(0.10)
    assert G.fraction_of(0.10) == 1.0 and G.fraction_of(0.05) == pytest.approx(0.5)
    assert G.fraction_of(0.13) == 1.0 and G.fraction_of(-0.001) == 0.0


def test_command_for_an_opening_follows_the_measured_fingers():
    # measured without load: finger joint reading 0.365 -> 3.98 cm between the pads, 0.76 -> 8.0 cm
    assert G.command_for(1.0) == pytest.approx(1.0) and G.command_for(0.0) == pytest.approx(0.0)
    assert G.command_for(0.398) == pytest.approx(0.365, abs=0.005)
    assert G.command_for(0.80) == pytest.approx(0.76, abs=0.005)


def test_command_and_opening_are_inverse():
    for f in np.linspace(0.0, 1.0, 11):
        assert G.opening_at(G.command_for(f)) == pytest.approx(f, abs=1e-6)


@pytest.mark.parametrize("command,joint,opening,want", [
    # on something (the pads 6.1 cm apart while L1 alone would leave 4.5): the target stays 0.2 inside L1 (the
    # replay held the can that way)
    (0.0, 0.41, 0.61, 0.21),
    (0.3, 0.41, 0.61, 0.3),     # already within 0.2: unchanged
    (0.6, 0.41, 0.61, 0.6),     # opening: unchanged
    (0.0, 0.1, 0.30, 0.0),      # on something thin, nearly closed: down to fully closed
])
def test_close_on_something_kept_near_the_fingers(command, joint, opening, want):
    assert G.limit_close(command, joint, opening) == pytest.approx(want)


@pytest.mark.parametrize("joint", [1.0, 0.8, 0.5, 0.2])
def test_close_on_nothing_goes_straight(joint):
    # the pads where L1 puts them without load: nothing between them yet, the close is not held back
    assert G.limit_close(0.0, joint, G.opening_at(joint)) == 0.0
    assert G.limit_close(0.0, joint, G.opening_at(joint) + 0.01) == 0.0


def slab(y, x0=0.185, x1=0.235, n=11):
    xs = np.linspace(x0, x1, n)
    ys = np.broadcast_to(np.asarray(y, float), xs.shape) if np.ndim(y) == 0 else np.asarray(y, float)
    return np.stack([xs, ys, np.zeros_like(xs)], axis=1)


def test_pad_gap_between_parallel_pads():
    assert G.pad_gap(slab(-0.025), slab(0.025)) == pytest.approx(0.05)


def test_pad_gap_of_tilted_pads_is_the_narrowest():
    lo = slab(np.linspace(-0.03, -0.01, 11))
    hi = slab(np.linspace(0.03, 0.01, 11))
    assert G.pad_gap(lo, hi) == pytest.approx(0.02, abs=0.002)


def test_pad_gap_sides_in_any_order():
    assert G.pad_gap(slab(0.025), slab(-0.025)) == pytest.approx(0.05)


def test_pad_gap_without_pads_side_by_side_is_none():
    assert G.pad_gap(slab(-0.02, 0.10, 0.12), slab(0.02, 0.19, 0.23)) is None


def test_hand_frame_points():
    tip = np.eye(4)
    tip[:3, 3] = [1.0, 2.0, 3.0]
    # the link's -y is toward the fingertips (hand x), its x the line the fingers close along (hand y)
    pts = np.array([[1.0, 2.0 - 0.2, 3.0], [1.03, 2.0, 3.0]])
    np.testing.assert_allclose(G.hand_points(pts, tip), [[0.2, 0.0, 0.0], [0.0, 0.03, 0.0]], atol=1e-12)
