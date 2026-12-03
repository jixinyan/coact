"""coact_aa.hexapatch: HexaShell's arm chain and inverse kinematics for arms of any number of revolute joints,
patched in at launch - the same as before for HexaShell's own six-joint arms."""

import math

import numpy as np
import pytest

from hexashell.motion import chain as C
from hexashell.motion import ik
from hexashell.motion.rig import ROBODOJO

from coact_aa import hexapatch



@pytest.fixture(autouse=True)
def patched():
    hexapatch.install()
    yield


def original(name):
    """HexaShell's own function, as it was before the first install."""
    return hexapatch.ORIGINAL[name]


def test_install_is_idempotent():
    hexapatch.install()
    assert ik.refine is hexapatch.refine and C.ArmChain.jacobian is hexapatch.jacobian


def test_six_joint_arms_solve_as_before():
    chain = C.arm_chain("left", ROBODOJO)
    q0 = np.array([0.1, 1.2, -0.9, 0.2, 0.3, -0.1])
    target = chain.grasp_pose(q0 + np.array([0.2, -0.1, 0.15, 0.1, -0.2, 0.3]))
    new = ik.refine(chain, target, q0)
    old = original("refine")(chain, target, q0)
    np.testing.assert_allclose(new.q, old.q, atol=1e-12)
    np.testing.assert_allclose(hexapatch.jacobian(chain, q0)[0], original("jacobian")(chain, q0)[0], atol=1e-12)
    assert ik.travel(q0, q0 + 0.1) == original("travel")(q0, q0 + 0.1)
    assert ik.clearance_problems(chain, q0) == original("clearance_problems")(chain, q0)
    assert [s.tolist() for s in ik.seeds_for(chain, q0)] == [s.tolist() for s in original("seeds_for")(chain, q0)]


def test_seven_joint_jacobian_matches_finite_differences():
    chain = _seven()
    q = np.array([0.2, -0.4, 0.3, 1.1, -0.2, 0.3, 0.1])
    jac, tip = chain.jacobian(q)
    assert jac.shape == (6, 7)
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = 1e-6
        moved = chain.grasp_pose(q + dq)
        np.testing.assert_allclose((moved[:3, 3] - tip[:3, 3]) / 1e-6, jac[:3, i], atol=1e-4)


def test_seven_joint_arm_solves_a_reachable_pose():
    chain = _seven()
    q0 = np.array([0.2, -0.4, 0.3, 1.1, -0.2, 0.3, 0.1])
    target = chain.grasp_pose(q0 + np.array([0.3, -0.2, 0.2, -0.3, 0.2, -0.2, 0.2]))
    sol, _ = ik.solve(chain, target, q0)
    assert sol.reached, (sol.pos_err, sol.rot_err)
    assert len(sol.q) == 7


def _seven():
    """A seven-joint arm: RoboDojo's X5 chain with an extra turn of the forearm before its wrist."""
    six = C.arm_chain("left", ROBODOJO)
    extra = C.Joint(name="joint3b", parent="link3", child="link3b", kind="revolute", origin=np.eye(4),
                    axis=np.array([1.0, 0.0, 0.0]))
    joints = [*six.joints[:3], extra, *six.joints[3:]]
    rig = hexapatch.with_ranges(ROBODOJO, (*ROBODOJO.joint_ranges[:3], (-math.pi, math.pi), *ROBODOJO.joint_ranges[3:]))
    return C.ArmChain("left", six.base, joints, rig)
