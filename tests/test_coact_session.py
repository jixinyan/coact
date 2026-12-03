"""CoactSession (v2): the Board's calls from cells, arm guards, measurements shared by themselves, waits inside a
cell, the hand-over of an arm, the collision check between the two agents' arms and the alert that stops a motion
(no simulator here)."""

import sys
import threading
import time

import numpy as np
import pytest

pytest.importorskip("httpx")       # HexaShell's agent side; the agent venv has it
pytest.importorskip("hexashell.benches.robotwin.session")

from coact.board import Board  # noqa: E402
from dapm_bench.harness.hexa import register_bench  # noqa: E402


@pytest.fixture(autouse=True)
def bench():
    register_bench(["find_in_bins"], {"find_in_bins": [0]}, {"find_in_bins": 600.0})


class FakeDriver:
    def __init__(self):
        self.command = {"left": np.zeros(6), "right": np.full(6, 9.0)}   # right: a stale command
        self.grip_goal = {"left": 1.0, "right": 1.0}
        self.sent = 0

    def send(self, joints=None):
        self.sent += 1


class FakeHost:
    def __init__(self):
        self.driver = FakeDriver()
        self.calls = []
        self.seq, self.facts, self.snap = 0, {"task": "find_in_bins", "step_limit": 3000}, None

    answers = {}
    goto_steps, step_s = 2, 0.0        # a motion: this many acts, each this long
    waypoints = False                  # as HexaShell's Driver.send: the left arm's next command is set before its act

    def act(self, action):
        time.sleep(self.step_s)
        return None

    def dispatch(self, name, args, kwargs):
        self.calls.append((name, tuple(args), dict(kwargs)))
        if name in ("goto", "home", "gripper"):
            for k in range(self.goto_steps):
                if self.waypoints:
                    self.driver.command["left"] = np.full(6, k + 1.0)
                self.act({})            # the session's wrapped act: a stop request ends the motion here
                if self.waypoints:
                    self.driver.now.arms["left"].joints = np.full(6, k + 1.0)
        return self.answers.get(name, "done")


class FakeThing:
    """What HexaShell's measure returns (the fields the memory reads)."""

    def __init__(self, label, xyz, err_mm=4.0, views=("head",), found=True):
        self.id, self.label, self.found, self.center_xyz = 1, label, found, xyz
        self.err_mm, self.views, self.size, self.top, self.grip_yaw = err_mm, list(views), (0.1, 0.03, 0.03), 0.82, 0.0


class FakeCameraInfo:
    def __init__(self, position):
        self.position, self.rotation = position, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def make(agent, board, tmp_path, proprio_right=None):
    from coact.hexa import realtime_prompt_dir
    from coact.session import CoactSession

    s = CoactSession({"task_name": "find_in_bins", "eval_seed": 0}, prompt_dir=realtime_prompt_dir(tmp_path),
                     agent=agent, board=board, python=sys.executable)
    s.host = FakeHost()
    s.server_calls = []
    right = np.arange(6, dtype=float) if proprio_right is None else proprio_right

    def call(op, **args):
        s.server_calls.append((op, args))
        if op == "clock":
            s.status = {**s.status, "sim_time": 12.5}
            return {"sim_time": 12.5}
        if op == "state":
            flange = np.eye(4).tolist()
            return {"proprio": {"left": {"joints": list(np.zeros(6)), "gripper": 1.0, "flange": flange,
                                         "grip_command": 1.0},
                                "right": {"joints": list(right), "gripper": 0.4, "flange": flange,
                                          "grip_command": 0.0}}}
        return {"owners": {}}

    s.call = call
    s._held = {arm for arm, who in board.owners().items() if who == agent}
    s._wrap_act()
    return s


def moves(s):
    """The robot calls the session made, without its reads of the head camera's pose (occlusion upkeep)."""
    return [c for c in s.host.calls if c[0] != "camera"]


def slow(s, steps=200, step_s=0.02):
    s.host.goto_steps, s.host.step_s = steps, step_s
    return s


def test_a_refresh_after_the_world_moved_on_is_a_new_observation(tmp_path):
    """HexaShell's scene keeps find/measure pictures per snapshot seq, which only actions advance: a refresh at a
    later step must advance it too, or an agent that does not move measures an old picture (turntable_pick, v2)."""
    s = make("perception", Board(), tmp_path)
    s.status = {"step": 5}
    s.refresh()
    first = s.host.seq
    s.refresh()                                     # same step: the same observation
    assert s.host.seq == first and s.host.snap.step == 5
    s.status = {"step": 9}
    s.refresh()
    assert s.host.seq == first + 1 and s.host.snap.step == 9 and s.host.snap.seq == s.host.seq


def test_board_ops_through_dispatch(tmp_path):
    b = Board()
    s = make("perception", b, tmp_path)
    s.dispatch("say", ("the car is in the centre cup",), {})
    s.dispatch("share", ("target", {"xyz": [0.0, -0.04, 0.77], "err_m": 0.01}), {})
    assert [n["kind"] for n in b.inbox("manipulator")] == ["message", "fact"]
    assert s.dispatch("shared", ("target",), {})["xyz"] == [0.0, -0.04, 0.77]
    assert set(s.dispatch("shared", (), {})) == {"target"}
    assert s.dispatch("owners", (), {}) == b.owners()
    assert s.host.calls == []                      # none of these reached the robot


def test_init_cell_defines_every_board_op():
    from coact.session import BOARD_OPS, INIT_CELL

    seen = []

    class Robot:
        def _call(self, name, args, kwargs):
            seen.append((name, args, kwargs))
            return {}

    ns = {"robot": Robot()}
    exec(INIT_CELL, ns)
    assert set(BOARD_OPS) == {"say", "inbox", "wait_inbox", "share", "shared", "wait_shared", "owners", "claim",
                              "give", "release", "alert"}
    for name in BOARD_OPS:
        assert callable(ns[name]), name
    ns["say"]("hello")
    ns["give"]("right", "manipulator")
    ns["alert"]("stop!", stop=True)
    assert seen == [("say", ("hello",), {}), ("give", ("right", "manipulator"), {}),
                    ("alert", ("stop!",), {"stop": True})]


def test_claiming_a_released_arm_syncs_the_server(tmp_path):
    b = Board()
    m = make("manipulator", b, tmp_path)
    p = make("perception", b, tmp_path)
    p.dispatch("release", ("right",), {})
    out = m.dispatch("claim", ("right",), {})
    assert out["ok"] and b.owners()["right"] == "manipulator"
    assert [a for op, a in m.server_calls if op == "claim"][-1]["arms"] == ["left", "right"]
    assert [a for op, a in p.server_calls if op == "claim"][-1]["arms"] == []


def test_claiming_a_held_arm_asks_its_holder(tmp_path):
    b = Board()
    m = make("manipulator", b, tmp_path)
    out = m.dispatch("claim", ("right",), {})
    assert out["ok"] is False and out["held_by"] == "perception" and b.owners()["right"] == "perception"
    assert "give('right', 'manipulator')" in b.inbox("perception")[0]["text"]


def test_claim_takes_the_partners_idle_empty_second_arm(tmp_path):
    from hexashell.kernel.host import CallFailed

    t = [0.0]
    b = Board(owners={"left": "manipulator", "right": "manipulator"}, clock=lambda: t[0])
    m, p = make("manipulator", b, tmp_path), make("perception", b, tmp_path)
    carried = {"right"}
    m.host.driver.carrying = lambda arm: arm in carried
    t[0] = 30.0
    assert p.dispatch("claim", ("right",), {})["ok"] is False             # it holds something
    carried.clear()
    out = p.dispatch("claim", ("right",), {})
    assert out["ok"] and b.owners()["right"] == "perception"
    assert [a for op, a in p.server_calls if op == "claim"][-1]["arms"] == ["right"]
    with pytest.raises(CallFailed, match="not yours"):                    # the holder's next call knows
        m.dispatch("goto", ("right", [0.1, 0.0, 0.9]), {})
    assert [a for op, a in m.server_calls if op == "claim"][-1]["arms"] == ["left"]


def test_an_arm_whose_load_is_unknown_is_not_taken(tmp_path):
    t = [0.0]
    b = Board(owners={"left": "manipulator", "right": "manipulator"}, clock=lambda: t[0])
    make("manipulator", b, tmp_path)               # FakeDriver cannot say what it carries
    p = make("perception", b, tmp_path)
    t[0] = 60.0
    assert p.dispatch("claim", ("right",), {})["ok"] is False and b.owners()["right"] == "manipulator"


def test_goto_on_the_other_agents_arm_is_refused(tmp_path):
    from hexashell.kernel.host import CallFailed

    s = make("manipulator", Board(), tmp_path)    # manipulator holds left, perception right
    with pytest.raises(CallFailed, match="claim"):
        s.dispatch("goto", ("right", [0.0, 0.0, 1.0]), {})
    s.dispatch("goto", ("left", [0.0, 0.0, 1.0]), {})
    assert moves(s)[-1][0] == "goto"


def test_home_both_is_narrowed_to_the_held_arm(tmp_path):
    s = make("perception", Board(), tmp_path)
    s.dispatch("home", (), {})
    assert moves(s)[-1] == ("home", ("right",), {})


@pytest.mark.parametrize("arm", ["all", None])
def test_home_of_all_arms_is_narrowed_too(tmp_path, arm):
    s = make("perception", Board(), tmp_path)
    s.dispatch("home", (arm,), {})
    assert moves(s)[-1] == ("home", ("right",), {})


def test_gaining_an_arm_syncs_the_server_and_resets_its_command(tmp_path):
    b = Board()
    s = make("manipulator", b, tmp_path, proprio_right=np.arange(6, dtype=float))
    b.give("perception", "right", "manipulator")
    s.dispatch("state", (), {})
    claims = [a for op, a in s.server_calls if op == "claim"]
    assert claims and claims[-1]["arms"] == ["left", "right"]
    assert np.allclose(s.host.driver.command["right"], np.arange(6))   # not the stale 9s
    assert s.host.driver.grip_goal["right"] == 0.0          # as commanded (closed on something), not as read
    assert s.host.driver.sent == 1
    assert moves(s)[-1][0] == "state"


def test_an_arm_taken_and_given_back_between_calls_is_claimed_again(tmp_path):
    """The server hands an arm to the connection that claims it. When the other agent takes this agent's arm and
    gives it back while this session makes no call, the return still has to be claimed (live run 5 of v1: the
    left arm came back during a wait, was never claimed, and the server ignored every command to it)."""
    b = Board()
    s = make("manipulator", b, tmp_path)
    s.host.driver.command["left"] = np.full(6, 7.0)          # where this agent last left it
    b.give("manipulator", "left", "perception")
    b.give("perception", "left", "manipulator")
    s.dispatch("state", (), {})
    claims = [a for op, a in s.server_calls if op == "claim"]
    assert claims and claims[-1]["arms"] == ["left"]
    assert np.allclose(s.host.driver.command["left"], np.zeros(6))   # taken over: commanded where it is now


def test_giving_an_arm_away_releases_it_on_the_server(tmp_path):
    b = Board()
    s = make("perception", b, tmp_path)
    s.dispatch("give", ("right", "manipulator"), {})
    claims = [a for op, a in s.server_calls if op == "claim"]
    assert claims and claims[-1]["arms"] == []


def test_a_measurement_is_shared_by_itself(tmp_path):
    b = Board()
    s = make("perception", b, tmp_path)
    s.host.answers = {"measure": FakeThing("glue stick", (0.12, -0.05, 0.79), views=("head", "right_wrist"))}
    s.dispatch("measure", ("glue stick",), {})
    fact = b.shared("glue_stick")
    assert fact["xyz"] == [0.12, -0.05, 0.79] and fact["by"] == "perception" and fact["err_m"] == 0.004
    assert fact["views"] == ["head", "right_wrist"] and fact["top"] == 0.82
    assert [n["kind"] for n in b.inbox("manipulator")] == ["fact"]
    s.host.answers = {"measure": FakeThing("cup", None, found=False)}
    s.dispatch("measure", ("cup",), {})
    assert set(b.shared()) == {"glue_stick"}


def test_wait_inbox_returns_the_partners_news_inside_the_cell(tmp_path):
    b = Board()
    m = make("manipulator", b, tmp_path)
    p = make("perception", b, tmp_path)
    threading.Timer(0.3, lambda: p.dispatch("say", ("the centre cup has the car",), {})).start()
    t0 = time.monotonic()
    (n,) = m.dispatch("wait_inbox", (), {"timeout": 5})
    assert n["text"] == "the centre cup has the car" and time.monotonic() - t0 < 2
    assert m.dispatch("wait_inbox", (), {"timeout": 0.3}) == []


def test_wait_shared_returns_when_the_partner_measures_it(tmp_path):
    b = Board()
    m = make("manipulator", b, tmp_path)
    p = make("perception", b, tmp_path)
    p.host.answers = {"measure": FakeThing("coaster", (0.0, -0.15, 0.72))}
    threading.Timer(0.3, lambda: p.dispatch("measure", ("coaster",), {})).start()
    fact = m.dispatch("wait_shared", ("coaster",), {"timeout": 5})
    assert fact["xyz"] == [0.0, -0.15, 0.72]


def test_a_wait_stops_when_the_episode_ends(tmp_path):
    from hexashell.kernel.host import Stop

    s = make("perception", Board(), tmp_path)
    threading.Timer(0.2, lambda: setattr(s, "finished", True)).start()
    t0 = time.monotonic()
    with pytest.raises(Stop):
        s.dispatch("wait_inbox", (), {"timeout": 30})
    assert time.monotonic() - t0 < 1.5


def test_board_calls_stop_once_the_episode_is_over(tmp_path):
    from hexashell.kernel.host import Stop

    s = make("perception", Board(), tmp_path)
    s.status = {"over": True, "success": True, "step": 300, "horizon": 3000}
    with pytest.raises(Stop):
        s.dispatch("inbox", (), {})


def test_board_times_are_simulated_seconds(tmp_path):
    """Facts and messages carry the simulated time, which robot.state()'s step also counts."""
    holder = {}
    b = Board(clock=lambda: holder["s"].status.get("sim_time", 0.0))
    s = holder["s"] = make("perception", b, tmp_path)
    s.dispatch("share", ("soap", {"xyz": [0, 0, 0.8]}), {})
    s.dispatch("say", ("found it",), {})
    assert b.shared("soap")["t"] == 12.5
    assert b.inbox("manipulator")[-1]["t"] == 12.5


def test_cell_output_carries_news(monkeypatch):
    from hexashell.runtime.episode import Episode

    from coact.episode import CoactEpisode

    b = Board()
    monkeypatch.setattr(Episode, "_cell", lambda self, code: "out")
    ep = object.__new__(CoactEpisode)
    ep.kernel = type("K", (), {"proc": type("P", (), {"poll": lambda self: None})()})()
    ep.rec = type("Rec", (), {"event": lambda self, e: None})()
    ep.session = type("S", (), {"agent": "manipulator", "board": b})()
    b.say("perception", "the cup is behind the box")
    b.share("perception", "cup", {"xyz": [0.1, 0.0, 0.8]})
    text = ep._cell("x = 1")
    assert text.startswith("out\n") and "[message from perception" in text and "[fact from perception" in text
    assert ep._cell("x = 2") == "out"


def test_a_running_motion_is_known_to_the_board(tmp_path):
    b = Board()
    s = slow(make("manipulator", b, tmp_path), steps=30, step_s=0.01)
    seen = []
    s.host.act = (lambda act: (lambda a: (seen.append(b.moving("left")), act(a))[1]))(s.host.act)
    s.dispatch("goto", ("left", [0.1, 0.0, 0.9]), {})
    assert set(seen) == {"manipulator"} and b.moving("left") is None


def test_a_dry_run_is_not_a_motion(tmp_path):
    b = Board()
    s = make("manipulator", b, tmp_path)
    s.dispatch("goto", ("left", [0.1, 0.0, 0.9]), {"dry_run": True})
    assert moves(s)[-1] == ("goto", ("left", [0.1, 0.0, 0.9]), {"dry_run": True})


def test_the_two_agents_move_their_arms_at_once(tmp_path):
    b = Board()
    m = slow(make("manipulator", b, tmp_path), steps=40, step_s=0.01)
    p = slow(make("perception", b, tmp_path), steps=40, step_s=0.01)
    both = []
    m.host.act = (lambda act: (lambda a: (both.append(b.moving("right")), act(a))[1]))(m.host.act)
    th = threading.Thread(target=lambda: p.dispatch("goto", ("right", [0.2, 0.0, 0.9]), {}))
    th.start()
    time.sleep(0.05)
    m.dispatch("goto", ("left", [-0.2, 0.0, 0.9]), {})
    th.join()
    assert "perception" in both                     # the right arm was moving while the left one moved


def test_alert_stops_the_partners_running_motion(tmp_path):
    from hexashell.kernel.host import CallFailed

    b = Board()
    m = slow(make("manipulator", b, tmp_path), steps=200, step_s=0.01)
    p = make("perception", b, tmp_path)
    threading.Timer(0.2, lambda: p.dispatch("alert", ("the cup is tipping",), {"stop": True})).start()
    t0 = time.monotonic()
    with pytest.raises(CallFailed, match="stopped: perception's alert: the cup is tipping"):
        m.dispatch("goto", ("left", [0.1, 0.0, 0.9]), {})
    assert time.monotonic() - t0 < 1.5 and b.moving("left") is None
    (n,) = b.inbox("manipulator", ("alert",))
    assert n["text"] == "the cup is tipping"
    m.host.goto_steps, m.host.step_s = 2, 0.0
    m.dispatch("goto", ("left", [0.1, 0.0, 0.9]), {})        # the next motion is not stopped


def test_alert_without_a_running_motion_only_tells(tmp_path):
    b = Board()
    m = make("manipulator", b, tmp_path)
    p = make("perception", b, tmp_path)
    assert p.dispatch("alert", ("careful",), {})["stopped"] == []
    m.dispatch("goto", ("left", [0.1, 0.0, 0.9]), {})        # not stopped later by it
    assert [n["kind"] for n in b.inbox("manipulator")] == ["alert"]


# -- joint feasibility --------------------------------------------------------------------------------------------
def geo_driver():
    """A driver double with HexaShell's real RoboTwin arm geometry, both arms at zero joints."""
    from types import SimpleNamespace

    from hexashell.benches.robotwin.rig import ROBOTWIN
    from hexashell.motion.chain import arm_chain

    d = FakeDriver()
    d.rig, d.chains = ROBOTWIN, {a: arm_chain(a, ROBOTWIN) for a in ("left", "right")}
    d.now = SimpleNamespace(arms={a: SimpleNamespace(joints=np.zeros(6)) for a in ("left", "right")})
    d.carried = set()
    d.carrying = lambda arm: arm in d.carried
    d.grasp_pose = lambda arm: d.chains[arm].grasp_pose(d.now.arms[arm].joints)
    return d


#: a right-arm configuration well clear of the left arm's path toward (0.2, -0.2, 0.85)
CLEAR_RIGHT = [0.41, -0.69, -1.38, -1.45, 0.94, 1.24]


def pair(tmp_path, right, clock=None):
    b = Board() if clock is None else Board(clock=clock)
    m = make("manipulator", b, tmp_path, proprio_right=right)
    p = make("perception", b, tmp_path, proprio_right=right)
    m.host.driver = p.host.driver = geo_driver()
    return b, m, p


def test_an_idle_empty_partner_arm_in_the_way_goes_home_by_itself(tmp_path):
    right = np.zeros(6)
    b, m, p = pair(tmp_path, right)
    real = p.host.dispatch

    def dispatch(name, args, kwargs):
        out = real(name, args, kwargs)
        if name == "home":
            right[:] = CLEAR_RIGHT          # the right arm is home now, out of the way
        return out

    p.host.dispatch = dispatch
    m.dispatch("goto", ("left", [0.2, -0.2, 0.85]), {"pitch": 45})
    assert any(c[0] == "home" and c[1][:1] == ("right",) for c in p.host.calls)    # on Perception's connection
    assert moves(m)[-1][0] == "goto"
    assert b.owners()["right"] == "perception"                                     # still its arm
    assert any("went home by itself" in n["text"] for n in b.inbox("perception", ("arm",)))


def test_a_partner_arm_that_stopped_only_just_is_not_moved(tmp_path):
    """lidded_pots (v2): the Manipulator's arm hovering over the target, 7 s after it stopped, was sent home."""
    from hexashell.kernel.host import CallFailed

    t = [100.0]
    b, m, p = pair(tmp_path, np.zeros(6), clock=lambda: t[0])
    b.set_moving("right", "perception")
    b.set_moving("right", None)                     # stopped at 100 s
    t[0] = 107.0
    with pytest.raises(CallFailed, match="refused"):
        m.dispatch("goto", ("left", [0.2, -0.2, 0.85]), {"pitch": 45})
    assert not any(c[0] == "home" for c in p.host.calls)


def test_a_partner_arm_that_holds_something_is_not_moved(tmp_path):
    from hexashell.kernel.host import CallFailed

    b, m, p = pair(tmp_path, np.zeros(6))
    p.host.driver.carried.add("right")
    with pytest.raises(CallFailed, match="cm from the right arm"):
        m.dispatch("goto", ("left", [0.2, -0.2, 0.85]), {"pitch": 45})
    assert not any(c[0] == "home" for c in p.host.calls) and not any(c[0] == "goto" for c in m.host.calls)
    assert [n["kind"] for n in b.inbox("perception", ("conflict",))] == ["conflict"]


def test_a_partner_arm_that_is_moving_is_not_moved(tmp_path):
    from hexashell.kernel.host import CallFailed

    b, m, p = pair(tmp_path, np.zeros(6))
    b.set_moving("right", "perception")
    with pytest.raises(CallFailed, match="refused"):
        m.dispatch("goto", ("left", [0.2, -0.2, 0.85]), {"pitch": 45})
    assert not any(c[0] == "home" for c in p.host.calls)


def test_a_partner_in_a_robot_call_is_not_moved(tmp_path):
    from hexashell.kernel.host import CallFailed

    b, m, p = pair(tmp_path, np.zeros(6))
    p.robot_lock.acquire()
    try:
        done = []
        th = threading.Thread(target=lambda: done.append(
            pytest.raises(CallFailed, m.dispatch, "goto", ("left", [0.2, -0.2, 0.85]), {"pitch": 45})))
        th.start()
        th.join(5)
        assert done and not any(c[0] == "home" for c in p.host.calls)
    finally:
        p.robot_lock.release()


def test_an_agents_own_two_arms_are_left_to_hexashell(tmp_path):
    b, m, p = pair(tmp_path, np.zeros(6))
    p.dispatch("give", ("right", "manipulator"), {})
    m.dispatch("goto", ("left", [0.2, -0.2, 0.85]), {"pitch": 45})
    assert moves(m)[-1][0] == "goto" and not b.inbox("perception", ("conflict",))


def test_a_motion_well_away_from_the_partner_arm_runs(tmp_path):
    b, m, p = pair(tmp_path, np.zeros(6))
    m.dispatch("goto", ("left", [-0.2, -0.2, 0.9]), {"pitch": 45})
    assert moves(m)[-1][0] == "goto" and not any(c[0] == "home" for c in p.host.calls)


def test_the_collision_check_reads_the_partner_arm_as_it_is_now(tmp_path):
    """The session's snapshot of the partner's arm may be old; the check reads the arms first."""
    from hexashell.kernel.host import CallFailed

    right_now = np.array([0.7085, 2.1943, 2.1391, -1.5155, 0.003, 0.7179])     # its hand at (0.02, -0.10, 0.90)
    b = Board()
    m = make("manipulator", b, tmp_path, proprio_right=right_now)
    p = make("perception", b, tmp_path, proprio_right=right_now)
    m.host.driver = geo_driver()                                                # its snapshot: right arm at zero
    p.host.driver = geo_driver()
    p.host.driver.carried.add("right")                                          # holding: it is not moved
    with pytest.raises(CallFailed, match="cm from the right arm"):
        m.dispatch("goto", ("left", [-0.06, -0.10, 0.90]), {"pitch": 90})


def test_a_roles_episode_gets_coacts_prompt_files(tmp_path):
    from coact.session import make_episode

    ep = make_episode("find_in_bins", 3, sim_socket=str(tmp_path / "sim.sock"), out=tmp_path,
                      overrides=["max_turns=3"], role="perception")
    names = sorted(p.name for p in (tmp_path / "prompts").glob("*.md"))
    assert names[-3:] == ["97_coact.md", "98_realtime.md", "99_role.md"]
    assert ep.session.sim_socket == str(tmp_path / "sim.sock")
