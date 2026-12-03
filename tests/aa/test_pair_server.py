"""coact_aa.pair_server: one ActiveArena episode shared by two connections (two agents), each moving only the parts
it holds, steps of both merged when they move at once. A fake simulator stands in for AASim."""

import threading
import time

import numpy as np
import pytest

from coact_aa import protocol as P
from coact_aa.pair_server import PARTS, PairServer, Refused


class FakeSim:
    def __init__(self, horizon=100):
        self.env = None
        self.actions = []
        self.horizon = horizon
        self.opened = []
        self.closed = False

    def open(self, task, seed, config=None, wrist=True, instruction_type=None, video=None):
        self.env = object()
        self.opened.append((task, seed, video))
        return {"task": task, "seed": seed, "instruction": "do it"}

    def proprio(self):
        out = {arm: {"joints": np.full(7, 0.1 if arm == "left" else 0.2), "gripper": 1.0,
                     "tip": np.eye(4), "target": np.zeros(7), "grip_command": 1.0} for arm in P.ARMS}
        out["head"], out["torso"] = np.array([0.0, 0.3]), np.array([0.05])
        return out

    def act(self, action):
        self.actions.append(np.asarray(action, float).copy())

    def status(self):
        return {"step": len(self.actions), "horizon": self.horizon, "success": False,
                "over": len(self.actions) >= self.horizon}

    def observe(self, cams=None, robot_mask=True, depth=True, parts=False):
        return {"images": {c: np.zeros((2, 2, 3)) for c in cams or ["head"]}}

    def link_poses(self, names):
        return {n: np.eye(4) for n in names}

    def close(self, clear_cache=True):
        self.closed = True


def _action(left=None, right=None, head=None, lg=0.5, rg=0.5):
    return P.pack_action(left=left if left is not None else [0.0] * 7, left_grip=lg,
                         right=right if right is not None else [0.0] * 7, right_grip=rg,
                         head=head if head is not None else [0.0, 0.0], torso=9.0)


def _opened(join_s=0.05):
    sim = FakeSim()
    s = PairServer(sim, join_s=join_s)
    s.handle(1, "hello", {})
    s.handle(1, "open", {"task": "check_cola_date", "seed": 7})
    s.handle(2, "open", {"task": "check_cola_date", "seed": 7})
    return sim, s


def test_the_second_connection_joins_the_episode_the_first_opened():
    sim, s = _opened()
    assert sim.opened == [("check_cola_date", 7, None)]
    with pytest.raises(Refused, match="runs check_cola_date seed 7"):
        s.handle(3, "open", {"task": "check_cola_date", "seed": 8})


def test_each_connection_moves_only_what_it_holds_and_the_torso_never_moves():
    sim, s = _opened()
    s.handle(1, "claim", {"arms": ["left"]})
    s.handle(2, "claim", {"arms": ["right", "head"]})
    s.handle(1, "act", {"action": _action(left=[1.0] * 7, right=[5.0] * 7, head=[5.0, 5.0], lg=0.0)})
    a = sim.actions[-1]
    assert list(a[P.LEFT_ARM]) == [1.0] * 7 and a[P.LEFT_GRIP] == 0.0          # its own arm
    assert list(a[P.RIGHT_ARM]) == [0.2] * 7                                    # the partner's: where it was
    assert [a[P.HEAD_YAW], a[P.HEAD_PITCH]] == [0.0, 0.3]
    assert a[P.TORSO] == pytest.approx(0.05)                                    # the torso stays at its start
    s.handle(2, "act", {"action": _action(left=[7.0] * 7, right=[2.0] * 7, head=[0.4, 0.1])})
    a = sim.actions[-1]
    assert list(a[P.LEFT_ARM]) == [1.0] * 7                                     # the left keeps its last target
    assert list(a[P.RIGHT_ARM]) == [2.0] * 7 and [a[P.HEAD_YAW], a[P.HEAD_PITCH]] == [0.4, 0.1]


def test_a_claim_takes_a_part_from_its_holder_who_is_told():
    sim, s = _opened()
    s.handle(1, "claim", {"arms": ["left", "right"]})
    s.handle(2, "claim", {"arms": ["right"]})
    assert s.owners == {"left": 1, "right": 2, "head": None}
    assert s.take_lost(1) == ["right"]
    with pytest.raises(Refused, match="unknown"):
        s.handle(1, "claim", {"arms": ["torso"]})


def test_two_connections_moving_at_once_share_one_step():
    sim, s = _opened(join_s=0.5)
    s.handle(1, "claim", {"arms": ["left"]})
    s.handle(2, "claim", {"arms": ["right"]})
    s.handle(1, "act", {"action": _action(left=[1.0] * 7)})
    s.handle(2, "act", {"action": _action(right=[2.0] * 7)})            # both now count as moving
    n = len(sim.actions)
    out = {}

    def go(conn, action):
        out[conn] = s.handle(conn, "act", {"action": action})

    t1 = threading.Thread(target=go, args=(1, _action(left=[3.0] * 7)))
    t2 = threading.Thread(target=go, args=(2, _action(right=[4.0] * 7)))
    t1.start()
    time.sleep(0.05)
    t2.start()
    t1.join(2)
    t2.join(2)
    assert len(sim.actions) == n + 1                       # one step carried both
    a = sim.actions[-1]
    assert list(a[P.LEFT_ARM]) == [3.0] * 7 and list(a[P.RIGHT_ARM]) == [4.0] * 7
    assert set(out) == {1, 2} and all("proprio" in r for r in out.values())


def test_a_connection_alone_steps_without_waiting():
    sim, s = _opened(join_s=5.0)
    s.handle(1, "claim", {"arms": ["left"]})
    t0 = time.monotonic()
    s.handle(1, "act", {"action": _action(left=[1.0] * 7)})
    s.handle(1, "act", {"action": _action(left=[2.0] * 7)})
    assert time.monotonic() - t0 < 1.0 and len(sim.actions) == 2


def test_the_episode_closes_when_both_connections_have():
    sim, s = _opened()
    s.handle(1, "close", {})
    assert not sim.closed
    s.handle(2, "close", {})
    assert sim.closed and s.finished.is_set()


def test_parts_cover_the_action_but_the_torso():
    covered = sorted(i for sl in PARTS.values() for i in range(*sl.indices(P.ACTION_DIM)))
    assert covered == [i for i in range(P.ACTION_DIM) if i != P.TORSO]
