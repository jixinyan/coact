"""coact.geometry: joint configurations toward a target, the gap between the two arms, and simple visibility
geometry, on HexaShell's real RoboTwin arm model."""

from types import SimpleNamespace

import numpy as np
import pytest

from coact.geometry import ARM_GAP_M, arm_points, conflict, target_configs

rig_mod = pytest.importorskip("hexashell.benches.robotwin.rig")
from hexashell.motion.chain import arm_chain  # noqa: E402

RIG = rig_mod.ROBOTWIN


def driver(left=None, right=None):
    joints = {"left": np.zeros(6) if left is None else np.asarray(left, float),
              "right": np.zeros(6) if right is None else np.asarray(right, float)}
    return SimpleNamespace(rig=RIG, chains={a: arm_chain(a, RIG) for a in ("left", "right")},
                           now=SimpleNamespace(arms={a: SimpleNamespace(joints=joints[a]) for a in joints}))


def test_constants():
    assert ARM_GAP_M == 0.12


def test_arms_at_home_do_not_conflict():
    d = driver()
    assert conflict(d, "left", [np.zeros(6)], "right", [np.zeros(6)]) is None


def test_target_configs_run_from_the_current_joints_to_the_target():
    d = driver()
    qs = target_configs(d, "left", (0.0, -0.05, 0.85), pitch=90, samples=8)
    assert len(qs) == 8 and np.allclose(qs[0], 0.0)
    tip = d.chains["left"].grasp_pose(qs[-1])[:3, 3]
    assert np.linalg.norm(tip - np.array([0.0, -0.05, 0.85])) < 0.005


def test_missing_angles_keep_the_current_orientation():
    d = driver()
    start = d.chains["left"].grasp_pose(np.zeros(6))
    qs = target_configs(d, "left", None, by=(0.0, 0.05, 0.0))
    end = d.chains["left"].grasp_pose(qs[-1])
    assert np.allclose(end[:3, 3], start[:3, 3] + [0.0, 0.05, 0.0], atol=0.005)
    assert np.allclose(end[:3, :3], start[:3, :3], atol=0.02)


def test_arms_reaching_the_same_point_conflict():
    d = driver()
    left = target_configs(d, "left", (0.0, -0.05, 0.85), pitch=90)
    right = target_configs(d, "right", (0.0, -0.05, 0.85), pitch=90)
    why = conflict(d, "left", left, "right", right)
    assert why is not None and "cm" in why and "right" in why


def test_the_other_arm_standing_still_is_padded():
    d = driver()
    left = target_configs(d, "left", (0.2, -0.2, 0.85), pitch=45)       # into the right arm's home pose
    assert conflict(d, "left", left, "right", [np.zeros(6)]) is not None
    assert conflict(d, "left", left[:1], "right", [np.zeros(6)]) is None


def test_unreachable_target_gives_none():
    assert target_configs(driver(), "left", (0.0, 1.5, 0.8), pitch=90) is None


def test_arm_points_follow_the_chain():
    d = driver()
    pts = arm_points(d, "left", np.zeros(6))
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 10
