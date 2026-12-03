"""coact_aa.kinematics: an S1 arm (seven joints on a torso) as the six-joint chain HexaShell's motion code
drives, written to a URDF that hexashell.motion.chain reads unchanged."""

import math

import numpy as np
import pytest

from conftest import ROOT
from hexashell.geometry import homogeneous, rot_x, rot_z
from hexashell.motion import chain as C

from coact_aa import kinematics as K

TOY = ROOT / "tests" / "aa" / "fixtures" / "toy_s1.urdf"
LEFT = tuple(f"left_joint{i}" for i in range(1, 8))
RIGHT = tuple(f"right_joint{i}" for i in range(1, 8))
ROOT_POSE = homogeneous(rot_z(math.pi / 2), [0.0, -0.6, 0.0])
TOOL = rot_x(0.4) @ np.diag([1.0, -1.0, -1.0])  # any rotation (tip frame -> flange frame)


def reference_pose(link: str, q: dict) -> np.ndarray:
    """World pose of ``link`` with every joint at ``q`` (0 when missing), walking the full URDF."""
    joints = C.read_urdf_joints(TOY)
    pose = np.eye(4)
    while link in joints:
        j = joints[link]
        if j.kind == "fixed":
            pose = j.origin @ pose
        else:
            pose = j.origin @ C._turn(j.axis, float(q.get(j.name, 0.0))) @ pose
        link = j.parent
    return ROOT_POSE @ pose


def spec(arm="left", free=(0, 1, 3, 4, 5, 6)):
    names = LEFT if arm == "left" else RIGHT
    return K.ArmSpec(arm=arm, joints=names, free=free, tip=f"{arm}_link7", tool=TOOL)


def start_q(seed=0):
    rng = np.random.default_rng(seed)
    q = {n: float(v) for n, v in zip(LEFT + RIGHT, rng.uniform(-0.8, 0.8, 14))}
    q.update(torso_joint1=0.3, torso_joint2=0.2, head_joint1=0.5)
    return q


def test_reduced_chain_has_the_six_free_joints():
    chain = K.reduce_arm(C.read_urdf_joints(TOY), ROOT_POSE, spec(), start_q())
    assert [j.name for j in chain] == ["left_joint1", "left_joint2", "left_joint4", "left_joint5", "left_joint6",
                                       "left_joint7"]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_reduced_chain_flange_is_the_tip_turned_by_the_tool(arm):
    q = start_q(1)
    s = spec(arm)
    chain = K.reduce_arm(C.read_urdf_joints(TOY), ROOT_POSE, s, q)
    rng = np.random.default_rng(2)
    for _ in range(5):
        moved = dict(q)
        free = rng.uniform(-1.0, 1.0, 6)
        for k, i in enumerate(s.free):
            moved[s.joints[i]] = float(free[k])
        flange = np.eye(4)
        for joint, angle in zip(chain, free):
            flange = flange @ joint.origin @ C._turn(joint.axis, float(angle))
        want = reference_pose(s.tip, moved) @ homogeneous(TOOL, [0, 0, 0])
        np.testing.assert_allclose(flange, want, atol=1e-9)


def test_written_urdf_reads_as_hexashell_six_joint_chains(tmp_path):
    joints = C.read_urdf_joints(TOY)
    q = start_q(3)
    chains = {arm: K.reduce_arm(joints, ROOT_POSE, spec(arm), q) for arm in ("left", "right")}
    path = K.write_urdf(tmp_path / "arms.urdf", chains)
    for arm in ("left", "right"):
        read = C._revolute_chain(K.flange_link(arm), path)
        assert [j.name for j in read] == [j.name for j in chains[arm]]
        for a, b in zip(read, chains[arm]):
            np.testing.assert_allclose(a.origin, b.origin, atol=1e-7)
            np.testing.assert_allclose(a.axis, b.axis, atol=1e-9)


def test_a_tip_after_the_last_free_joint_is_refused():
    # the last arm joint locked: the flange would hang off a fixed transform after the last free one
    with pytest.raises(ValueError, match="last"):
        K.reduce_arm(C.read_urdf_joints(TOY), ROOT_POSE, spec(free=(0, 1, 2, 3, 4, 5)), start_q())


def test_urdf_limits():
    limits = K.urdf_limits(TOY)
    assert limits["left_joint2"] == (-0.2, 2.8)
    assert limits["head_joint2"] == (-0.3, 0.9)
    assert "left_gripper_fixed" not in limits
