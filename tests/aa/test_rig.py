"""coact_aa.rig: one episode's model of the S1 for HexaShell - its arms as HexaShell's rig, the joints
between the S1's seven and HexaShell's six, and the head's view angles."""

import math

import numpy as np
import pytest

from conftest import ROOT
from hexashell.geometry import homogeneous, rot_z
from hexashell.motion import chain as C

from coact_aa import rig as R

TOY = ROOT / "tests" / "aa" / "fixtures" / "toy_s1.urdf"
ARM_JOINTS = {arm: tuple(f"{arm}_joint{i}" for i in range(1, 8)) for arm in ("left", "right")}
TIPS = {arm: f"{arm}_link7" for arm in ("left", "right")}
ROOT_POSE = homogeneous(rot_z(math.pi / 2), [0.0, -0.45, -0.15])


def model(tmp_path, q=None, lock=2):
    q = q or {"torso_joint1": 0.2, "torso_joint2": 0.1, "head_joint2": 0.4,
              **{n: 0.3 * (i % 3 - 1) for a in ARM_JOINTS for i, n in enumerate(ARM_JOINTS[a])}}
    return R.S1Model(TOY, ROOT_POSE, q, arm_joints=ARM_JOINTS, tips=TIPS, head_joints=("head_joint1", "head_joint2"),
                     camera_link="camera_head", view_axis=(1.0, 0.0, 0.0), workdir=tmp_path, lock=lock), q


def test_joints_between_seven_and_six(tmp_path):
    m, q = model(tmp_path)
    q7 = np.array([q[n] for n in ARM_JOINTS["left"]])
    q6 = m.to_hexa("left", q7)
    assert len(q6) == 6 and np.allclose(q6, np.delete(q7, 2))
    back = m.to_s1("left", q6 + 0.1)
    assert back[2] == pytest.approx(q7[2])  # the locked joint keeps its angle
    assert np.allclose(np.delete(back, 2), q6 + 0.1)


def test_rig_chain_flange_matches_the_full_urdf(tmp_path):
    m, q = model(tmp_path)
    rig = m.rig(table_z=0.74, table_x=(-0.9, 0.9), table_y=(-0.45, 0.45))
    rng = np.random.default_rng(4)
    for arm in ("left", "right"):
        chain = C.arm_chain(arm, rig)
        for _ in range(3):
            q6 = rng.uniform(-0.7, 0.7, 6)
            moved = dict(q)
            moved.update(zip(ARM_JOINTS[arm], m.to_s1(arm, q6)))
            want = m.flange(arm, m.link_pose(TIPS[arm], moved))
            np.testing.assert_allclose(chain.flange(q6), want, atol=1e-7)


def test_joint_ranges_are_the_free_joints_limits(tmp_path):
    m, _ = model(tmp_path)
    rig = m.rig(table_z=0.74, table_x=(-0.9, 0.9), table_y=(-0.45, 0.45))
    # left: (-3,1), (-0.2,2.8), [locked], (-2.5,0.1), (-2.9,2.9), (-1.6,1.6), (-3.1,3.1); the right arm's mirror
    # ranges differ, so the rig keeps what both arms can do
    assert len(rig.joint_ranges) == 6
    assert rig.joint_ranges[3] == (-2.9, 2.9)
    lo, hi = rig.joint_ranges[0]
    assert lo == -1.0 and hi == 1.0


@pytest.mark.parametrize("pitch,yaw", [(30.0, 0.0), (45.0, 20.0), (10.0, -35.0)])
def test_head_solved_for_view_angles(tmp_path, pitch, yaw):
    m, q = model(tmp_path)
    head = m.solve_head(pitch, yaw, q)
    moved = dict(q, head_joint1=head[0], head_joint2=head[1])
    got = m.view_angles(moved)
    assert got[0] == pytest.approx(pitch, abs=0.2) and got[1] == pytest.approx(yaw, abs=0.2)


def test_head_out_of_range_stops_at_the_limit(tmp_path):
    m, q = model(tmp_path)
    head = m.solve_head(89.0, 0.0, q)
    assert head[1] == pytest.approx(0.9)  # head_joint2's upper limit


def test_seven_joint_rig_flange_matches_the_full_urdf(tmp_path):
    m, q = model(tmp_path, lock=None)
    rig = m.rig(table_z=0.74, table_x=(-0.9, 0.9), table_y=(-0.45, 0.45))
    assert len(rig.joint_ranges) == 7 and rig.roll_joint == 4
    rng = np.random.default_rng(5)
    for arm in ("left", "right"):
        chain = C.arm_chain(arm, rig)
        assert len(chain.joints) == 7
        q7 = rng.uniform(-0.7, 0.7, 7)
        moved = dict(q, **dict(zip(ARM_JOINTS[arm], m.to_s1(arm, q7))))
        np.testing.assert_allclose(chain.flange(q7), m.flange(arm, m.link_pose(TIPS[arm], moved)), atol=1e-7)


def test_gripper_model_reads_the_opening_between_the_pads():
    # the reading is the measured opening as a fraction of the full 10 cm (coact_aa.gripper)
    assert R.GRIPPER.open_gap_m == pytest.approx(0.10)
    assert R.GRIPPER.gap(0.5, True) == pytest.approx(0.05) and R.GRIPPER.gap(0.5, False) == pytest.approx(0.05)
    assert R.GRIPPER.closed == pytest.approx(0.03) and not R.GRIPPER.leads
    # the fingertips swing out to 0.233 m beyond the wrist point as they close (0.215 open)
    assert R.TIP_REACH == pytest.approx(0.233)
