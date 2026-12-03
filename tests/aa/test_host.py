"""coact_aa.host: HexaShell's robot calls (its RobotHost and Driver, unchanged) on an S1 through S1Host, against a
fake simulator that moves the toy robot of tests/aa/fixtures exactly to every action's targets."""

import math

import numpy as np
import pytest

from conftest import ROOT
from hexashell.geometry import homogeneous, rot_z
from hexashell.motion import chain as C
from hexashell.motion.driver import display_angles

from coact_aa import protocol as P
from coact_aa.host import S1Host
from coact_aa.rig import S1Model

TOY = ROOT / "tests" / "aa" / "fixtures" / "toy_s1.urdf"
ARM_JOINTS = {arm: tuple(f"{arm}_joint{i}" for i in range(1, 8)) for arm in P.ARMS}
TIPS = {arm: f"{arm}_link7" for arm in P.ARMS}
HEAD = ("head_joint1", "head_joint2")
ROOT_POSE = homogeneous(rot_z(math.pi / 2), [0.0, -0.45, -0.15])
# within the joint ranges both of the toy's (mirrored) arms have: the rig keeps only those
START = {"left": [0.3, 0.1, 0.2, -1.2, 0.1, 0.4, 0.0], "right": [-0.3, -0.1, -0.2, -1.2, -0.1, -0.4, 0.0]}


class FakeSession:
    """The simulator side: every action's targets are reached exactly; readings from the toy's own FK."""

    def __init__(self, model: S1Model):
        self.model = model
        self.q = {n: v for a in P.ARMS for n, v in zip(ARM_JOINTS[a], START[a])}
        self.q.update(head_joint1=0.0, head_joint2=0.3, torso_joint1=0.0, torso_joint2=0.0)
        self.grip = {"left": 1.0, "right": 1.0}
        self.step = 0
        self.actions: list[list[float]] = []
        self.status = {"step": 0, "horizon": 500, "success": False, "over": False}
        self.verdict = None
        self.over = False

    def proprio(self) -> dict:
        out = {arm: {"joints": np.array([self.q[n] for n in ARM_JOINTS[arm]]),
                     "tip": self.model.link_pose(TIPS[arm], self.q), "gripper": self.grip[arm]} for arm in P.ARMS}
        out["head"] = np.array([self.q[n] for n in HEAD])
        out["torso"] = np.array([0.0])
        return out

    def call(self, op, **args):
        assert op == "act", op
        a = P.unpack_action(args["action"])
        self.actions.append(list(args["action"]))
        for arm in P.ARMS:
            self.q.update(zip(ARM_JOINTS[arm], a[arm]))
            self.grip[arm] = a[f"{arm}_grip"]
        self.q.update(zip(HEAD, a["head"]))
        self.step += 1
        self.status["step"] = self.step
        return {"proprio": self.proprio()}

    def over_reason(self):
        return "over"

    def fail(self, text):
        raise AssertionError(text)


@pytest.fixture(params=[None, 2], ids=["seven_joints", "joint3_locked"])
def host(tmp_path, request):
    q0 = {n: v for a in P.ARMS for n, v in zip(ARM_JOINTS[a], START[a])}
    q0.update(head_joint1=0.0, head_joint2=0.3)
    model = S1Model(TOY, ROOT_POSE, q0, arm_joints=ARM_JOINTS, tips=TIPS, head_joints=HEAD, workdir=tmp_path,
                    lock=request.param)
    session = FakeSession(model)
    opened = {"facts": {"task": "check_cola_date", "seed": 100050, "instruction": "do it", "step_limit": 500,
                        "cameras": ["head"], "table": {"top_z": 0.2, "center_xy": [0.0, -0.45]}},
              "start": session.proprio()}
    return S1Host(session, opened, model), session


def test_goto_reaches_a_pose_and_keeps_the_locked_joint(host):
    host, session = host
    chain = C.arm_chain("right", host.rig)
    delta = np.array([0.15, 0.05, 0.0, 0.1, 0.05, 0.1, 0.0])
    q = host.model.to_hexa("right", START["right"]) + host.model.to_hexa("right", delta)
    assert len(q) == len(chain.joints)
    goal = chain.grasp_pose(q)
    pitch, yaw, roll = display_angles(goal[:3, :3])
    move = host.dispatch("goto", ("right", tuple(goal[:3, 3])), {"pitch": pitch, "yaw": yaw, "roll": roll})
    assert move.reached, move
    got = C.slide(host.model.flange("right", host.model.link_pose(TIPS["right"], session.q)), host.rig.grasp_reach)
    np.testing.assert_allclose(got[:3, 3], goal[:3, 3], atol=0.003)
    sent = np.array(session.actions)
    assert len(sent) == move.steps
    if host.model.lock is not None:
        assert np.allclose(sent[:, 8 + 2], START["right"][2])  # the right arm's joint 3, locked
    assert np.allclose(sent[:, P.LEFT_ARM], START["left"])  # the other arm held still
    assert np.allclose(sent[:, [P.HEAD_YAW, P.HEAD_PITCH]], [0.0, 0.3])


def test_head_turns_to_view_angles_in_one_step(host):
    host, session = host
    result = host.dispatch("head", (), {"pitch": 35, "yaw": 15})
    assert result.ok and result.steps == 1, result
    assert result.pitch == pytest.approx(35, abs=1) and result.yaw == pytest.approx(15, abs=1)
    a = session.actions[-1]
    assert a[P.LEFT_ARM] == pytest.approx(START["left"]) and a[P.RIGHT_ARM] == pytest.approx(START["right"])


def test_head_refuses_words(host):
    from hexashell.kernel.host import CallFailed

    host, _ = host
    with pytest.raises(CallFailed):
        host.dispatch("head", (), {"pitch": "down"})


def test_table_extent_of_a_fan_and_of_a_rect():
    from coact_aa.host import table_extent

    fan = {"center_xy": [0.0, -0.45], "fan_outer_radius": 0.9, "fan_theta_start_world_rad": 0.0,
           "fan_theta_end_world_rad": math.pi}
    (x0, x1), (y0, y1) = table_extent(fan)
    assert (x0, x1) == pytest.approx((-0.9, 0.9)) and (y0, y1) == pytest.approx((-0.45, 0.45))
    assert table_extent({"center_xy": [0.0, 0.0]}) == ((-0.6, 0.6), (-0.35, 0.35))
