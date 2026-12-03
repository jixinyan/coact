"""CoAct's agents on the benchmark's harness: :class:`CoactMixin` puts one of two agents on a HexaShell session
(the shared Board, the arms it holds, the motion check); :class:`CoactSession` is the RoboTwin one, on the
benchmark's real-time server. :func:`make_episode` builds one role's episode. Runs in the agent venv.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from dapm_bench.harness.session import (DEFAULT_CONFIG, FRESH_OPS, PausedSession, RealtimeSession,  # noqa: F401
                                         make_episode as _make_episode)

from .board import IDLE_S
from .cell_init import cell_init
from .events import MAX_BLOCK_S
from .geometry import conflict, target_configs
from .hexa import role_files


def make_episode(task: str, seed: int, *, role: str | None = None, **kw):
    """The harness's episode of ``task``/``seed``; given a role, CoAct's prompt files on top."""
    return _make_episode(task, seed, prompt_files=role_files(role) if role else None, **kw)


# -- CoAct: one of two agents sharing the robot ---------------------------------------------------------------
#: the cells' calls that go to the Board instead of the robot
BOARD_OPS = ("say", "inbox", "wait_inbox", "share", "shared", "wait_shared", "owners", "claim", "give", "release",
             "alert")
#: the cell's robot calls that move an arm
MOTIONS = ("goto", "gripper", "home")
#: blocking Board calls wait in slices this long, so that the end of the episode stops them
BLOCK_SLICE_S = 0.5

#: run silently before the agent's first reply: the Board's calls as plain functions of the sandbox
INIT_CELL = cell_init(BOARD_OPS)

ARMS = ("left", "right")
#: the fields of HexaShell's Thing that a shared fact takes
THING_FIELDS = ("id", "label", "found", "center_xyz", "err_mm", "size", "top", "grip_yaw", "views")
#: a goto's target as the collision check takes it
GOAL_KEYS = ("xyz", "by", "pitch", "yaw", "roll")


class MotionStopped(Exception):
    """The partner's alert stopped this agent's motion: raised by the step that the stop cut off."""


def _kinds(kinds):
    if kinds is None:
        return None
    return (kinds,) if isinstance(kinds, str) else tuple(kinds)


def _configs(driver, arm: str, goal: dict):
    return target_configs(driver, arm, goal.get("xyz"), goal.get("pitch"), goal.get("yaw"), goal.get("roll"),
                          by=goal.get("by"))


def joint_check(board, agent: str, arm: str, goal: dict | None) -> str | None:
    """Would ``agent``'s motion of ``arm`` toward ``goal`` come too close to the partner's arm, where it is and
    where its running motion goes? None: no objection, or nothing to check with (an unreachable target is left to
    HexaShell's own refusal). An agent's own two arms are left to HexaShell's planner notes, as for the baseline."""
    session = board.sessions.get(agent)
    host = getattr(session, "host", None)
    if goal is None or host is None:
        return None
    other_arm = next(a for a in ARMS if a != arm)
    owner = board.owners().get(other_arm)
    if owner == agent:
        return None
    session.refresh()               # the partner's arm as it is now, not as this session last read it
    driver = host.driver
    try:
        configs = _configs(driver, arm, goal)
        if configs is None:
            return None
        other = [driver.now.arms[other_arm].joints]
        theirs = board.moving_goal(other_arm)
        if theirs is not None:
            other += list(_configs(driver, other_arm, theirs) or [])
        why = conflict(driver, arm, configs, other_arm, other)
    except Exception:  # noqa: BLE001 - a driver without the arm model: nothing to check with
        return None
    return None if why is None else f"{why} - the {other_arm} arm is the {owner or 'nobody'}'s"


class CoactMixin:
    """One CoAct agent on top of a HexaShell bench session (``CoactMixin`` first in the bases): its cells reach the
    shared Board, it moves only the arms the Board gives it, and the server is told whenever that changes
    (``claim`` with exactly those parts, :meth:`_claim_parts`). The bench session below must offer ``call``,
    ``host`` (with a HexaShell driver), ``refresh`` and ``over``/``over_reason``; :class:`CoactSession` is the
    RoboTwin one, ``coact_aa.coact_session`` the ActiveArena one."""

    def __init__(self, info, *, agent: str, board, **kw):
        super().__init__(info, **kw)
        self.agent, self.board = agent, board
        self.other = board.other(agent)
        #: the arms the server gives this connection, as last told
        self._held: set[str] = set()
        #: arms the partner was given since the last sync: the server gave them to its connection when it claimed
        #: them, so they are no longer this connection's even if this session made no call meanwhile
        self._taken: set[str] = set()
        self._dirty = threading.Event()
        board.subscribe(self._owners_changed)
        board.sessions[agent] = self
        #: held during each of this agent's robot calls: the partner moves this agent's idle arm out of its way
        #: only between them
        self.robot_lock = threading.RLock()
        #: set by the partner's alert while this agent's motion runs: the motion stops at its next step
        self._stop_why: str | None = None

    def mine(self) -> set[str]:
        return {arm for arm, who in self.board.owners().items() if who == self.agent}

    def labels(self) -> dict:
        return {**super().labels(), "role": self.agent}

    def record_name(self) -> str | None:
        return f"{self.task}_s{self.seed}_{self.agent}"

    def card(self, settings) -> tuple[str, dict]:
        text, used = super().card(settings)
        owners = self.board.owners()
        mine = [arm for arm, who in owners.items() if who == self.agent]
        theirs = {arm: who for arm, who in owners.items() if who != self.agent}
        text += (f"You are the {self.agent} agent. You hold: {', '.join(mine) or 'no arm'}"
                 + "".join(f"; the {arm} arm is the {who or 'nobody'}'s" for arm, who in theirs.items()) + ".\n")
        return text, {**used, "agent": self.agent}

    def open(self, settings, rec, attach) -> None:
        super().open(settings, rec, attach)
        mine = self.mine()
        self.call("claim", arms=self._claim_parts(mine))   # the first connection was given everything
        self._held = mine
        rec.event({"kind": "claim", "arms": sorted(mine), "gained": []})
        self._wrap_act()

    # -- arms ------------------------------------------------------------------------------------------------
    def _claim_parts(self, mine: set[str]) -> list[str]:
        """What this connection tells the server it holds: its arms (a bench with more parts adds its own)."""
        return sorted(mine)

    def _wrap_act(self) -> None:
        """Every step of a motion first checks for a stop the partner's alert asked for."""
        act = self.host.act

        def checked(action, _act=act):
            why = self._stop_why
            if why is not None:
                self._stop_why = None
                self._hold()
                raise MotionStopped(why)
            return _act(action)

        self.host.act = checked

    def _hold(self) -> None:
        """A stopped arm holds where it is: HexaShell's driver sets the next waypoint as its command before the
        step that the stop cut off, so the command goes back to the joints the arm last reported."""
        driver = getattr(self.host, "driver", None)
        for arm in ARMS:
            try:
                n = len(np.asarray(driver.command[arm]))
                driver.command[arm] = np.asarray(driver.now.arms[arm].joints, float)[:n].copy()
            except Exception:  # noqa: BLE001 - a driver without that state: nothing to hold
                pass

    def stop_motion(self, why: str) -> list[str]:
        """Stop this agent's running motion at its next step; the arms it was moving (none: nothing to stop)."""
        arms = [arm for arm in ARMS if self.board.moving(arm) == self.agent]
        if arms:
            self._stop_why = why
        return arms

    def carrying(self, arm: str) -> bool:
        try:
            return bool(self.host.driver.carrying(arm))
        except Exception:  # noqa: BLE001 - a driver that cannot say: assume it holds something
            return True

    def _owners_changed(self, owners: dict) -> None:
        self._taken |= {arm for arm in self._held if owners.get(arm) == self.other}
        self._dirty.set()

    def _sync(self) -> None:
        self._dirty.clear()
        mine = self.mine()
        taken, self._taken = self._taken, set()
        if mine == self._held and not mine & taken:
            return
        self.call("claim", arms=self._claim_parts(mine))
        gained = mine - (self._held - taken)
        self._held = mine
        if gained and self.host is not None:
            self._take_over(gained)
        if self.rec is not None:
            self.rec.event({"kind": "claim", "arms": sorted(mine), "gained": sorted(gained)})

    def _take_over(self, arms: set[str]) -> None:
        """An arm the other agent moved: HexaShell's driver still commands it where this agent last left it.
        Command it where it is now, and take one step so the driver's picture of the arms is current."""
        proprio = self.call("state")["proprio"]
        driver = self.host.driver
        for arm in arms:
            driver.command[arm] = np.asarray(proprio[arm]["joints"], float)[:6].copy()
            # the opening it was told to have (closed on something stays closed), else the one it has
            driver.grip_goal[arm] = float(proprio[arm].get("grip_command", proprio[arm]["gripper"]))
        try:
            driver.send()
        except Exception:  # noqa: BLE001 - the episode is over; the next call says so
            pass

    # -- the Board's calls -----------------------------------------------------------------------------------
    def _now(self) -> None:
        """Bring the status (its sim_time stamps the Board's records) up to now."""
        from hexashell.benches.session import SimError

        try:
            self.call("clock")
        except SimError:
            pass

    def _block(self, poll, timeout: float):
        """A Board wait in slices, so that the end of the episode stops it."""
        from hexashell.kernel.host import Stop

        deadline = time.monotonic() + max(0.0, min(float(timeout), MAX_BLOCK_S))
        while True:
            got = poll(max(0.0, min(BLOCK_SLICE_S, deadline - time.monotonic())))
            if got:
                return got
            if self.over:
                raise Stop(self.over_reason())
            if self.board.closed or time.monotonic() >= deadline:
                return got

    def _alert(self, text: str, stop: bool = True) -> dict:
        """Tell the partner at once; ``stop``: its running motion stops where it is."""
        partner = self.board.sessions.get(self.other)
        stopped = partner.stop_motion(f"{self.agent}'s alert: {text}") if stop and partner is not None else []
        self.board.events.post("alert", str(text), to=self.other, sender=self.agent, data={"stopped": stopped})
        return {"alert": str(text), "stopped": stopped}

    def _ops(self) -> dict:
        b, me = self.board, self.agent
        return {
            "say": lambda text: {"id": b.say(me, text)},
            "inbox": lambda kinds=None: b.inbox(me, _kinds(kinds)),
            "wait_inbox": lambda timeout=30.0, kinds=None:
                self._block(lambda s: b.wait_inbox(me, _kinds(kinds), s), timeout) or [],
            "share": lambda name, value: b.share(me, str(name), dict(value)),
            "shared": lambda name=None: b.shared(name),
            "wait_shared": lambda name, newer_than=None, timeout=30.0:
                self._block(lambda s: b.wait_shared(name, newer_than, s), timeout),
            "owners": b.owners,
            "claim": lambda arm: b.claim(me, arm, empty=self._partner_empty),
            "give": lambda arm, to: b.give(me, arm, to),
            "release": lambda arm: b.release(me, arm),
            "alert": self._alert,
        }

    def _partner_empty(self, holder: str, arm: str) -> bool:
        """The holder's ``arm`` holds nothing (as its own driver last saw it)."""
        partner = self.board.sessions.get(holder)
        return partner is not None and not partner.carrying(arm)

    def _board_op(self, name: str, args: tuple, kwargs: dict):
        from hexashell.kernel.host import Stop

        if self.over:
            raise Stop(self.over_reason())
        self._now()                     # the Board's records carry the simulated time of now
        out = self._ops()[name](*args, **kwargs)
        if self._dirty.is_set():
            self._sync()
        return out

    # -- robot calls -----------------------------------------------------------------------------------------
    @staticmethod
    def _goal(args: tuple, kwargs: dict) -> dict | None:
        """A goto's target (its arguments after the arm) as the collision check takes it."""
        goal = {"xyz": args[0] if args else kwargs.get("xyz"), **{k: kwargs.get(k) for k in GOAL_KEYS[1:]}}
        if goal["xyz"] is not None:
            goal["xyz"] = [float(v) for v in goal["xyz"]]
        return goal if goal["xyz"] is not None or goal["by"] is not None else None

    def _yield(self, arm: str, holder: str, mine: str) -> bool:
        """The partner's arm in the way, idle (still and holding nothing for ``IDLE_S``) and between two of its
        holder's calls, goes home on its holder's connection (the server takes only its holder's commands); the
        holder keeps it and is told. False when it may not: an arm that stopped only just may be about to grasp
        (lidded_pots, v2: an arm hovering over the target was sent home 7 s after it stopped)."""
        partner = self.board.sessions.get(holder)
        if partner is None or self.board.idle(arm) < IDLE_S or partner.carrying(arm):
            return False
        if not partner.robot_lock.acquire(blocking=False):
            return False                # the partner is in a robot call: it may be using that arm
        try:
            partner._motion("home", (arm,), {})
        except Exception:  # noqa: BLE001 - it could not go home: the motion is refused instead
            return False
        finally:
            partner.robot_lock.release()
        self.board.events.post("arm", f"your {arm} arm went home by itself: it was in the way of {self.agent}'s "
                               f"motion of the {mine} arm (it is still yours)", to=holder, sender=self.agent,
                               data={"arm": arm, "yielded_to": self.agent})
        return True

    def _clear_path(self, arm: str, goal: dict) -> None:
        """A motion that would come too close to the partner's arm: that arm goes home by itself when it may
        (``_yield``); otherwise the motion is refused and the partner told."""
        from hexashell.kernel.host import CallFailed

        why = joint_check(self.board, self.agent, arm, goal)
        if why is None:
            return
        other_arm = next(a for a in ARMS if a != arm)
        if self.board.owners().get(other_arm) == self.other and self._yield(other_arm, self.other, arm):
            why = joint_check(self.board, self.agent, arm, goal)
            if why is None:
                return
        self.board.events.post("conflict", f"{self.agent}'s motion of the {arm} arm toward "
                               f"{goal.get('xyz') or goal.get('by')} was refused: {why}", to=self.other,
                               sender=self.agent, data={"arm": arm, "goal": goal})
        raise CallFailed("RobotError", f"refused: {why}. Ask your partner to move it (say), or go another way")

    def _motion(self, name: str, args: tuple, kwargs: dict):
        """A goto, gripper or home of this agent's arms: checked against the partner's arm first, known to the
        Board while it runs (so the partner's checks see where it goes), stopped by the partner's alert."""
        from hexashell.kernel.host import CallFailed

        arm = args[0] if args else kwargs.get("arm")
        arms = sorted(self._held) if arm not in ARMS else [arm]
        goal = self._goal(tuple(args[1:]), kwargs) if name == "goto" and arm in ARMS else None
        if goal is not None:
            self._clear_path(arm, goal)
        self._stop_why = None
        for a in arms:
            self.board.set_moving(a, self.agent, goal)
        try:
            return super().dispatch(name, args, kwargs)    # the bench session's, not ours
        except MotionStopped as exc:
            raise CallFailed("RobotError", f"stopped: {exc}") from None
        finally:
            for a in arms:
                self.board.set_moving(a, None)
            self._stop_why = None

    def _ingest(self, out) -> None:
        """What robot.measure found becomes a shared fact (both agents read it with shared())."""
        for thing in out if isinstance(out, (list, tuple)) else [out]:
            fields = {k: getattr(thing, k, None) for k in THING_FIELDS}
            try:
                self.board.ingest(self.agent, fields)
            except Exception as exc:  # noqa: BLE001 - the agent has its Thing; the Board misses one measurement
                if self.rec is not None:
                    self.rec.event({"kind": "ingest_failed", "error": repr(exc)})

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        from hexashell.kernel.host import CallFailed

        if name in BOARD_OPS:
            try:
                return self._board_op(name, tuple(args), dict(kwargs))
            except (TypeError, KeyError, ValueError, IndexError) as exc:
                raise CallFailed("TypeError", f"{name}: {exc}") from None
        if self._dirty.is_set():
            self._sync()
        if name in ("goto", "gripper"):
            arm = args[0] if args else kwargs.get("arm")
            if arm in ARMS and arm not in self._held:
                holder = self.board.owners().get(arm)
                raise CallFailed("RobotError", f"the {arm} arm is not yours (it is the {holder or 'nobody'}'s): "
                                               f"claim('{arm}') asks for it, say() tells your partner why")
        if name == "home":
            arm = args[0] if args else kwargs.get("arm", "both")
            if arm in (None, "all"):     # HexaShell takes these for both arms too
                arm = "both"
            held = sorted(self._held)
            if arm == "both" and len(held) == 1:
                args, kwargs = (held[0],), {}
            elif (arm == "both" and not held) or (arm in ARMS and arm not in self._held):
                raise CallFailed("RobotError", f"home({arm!r}): you hold {held or 'no arm'}")
        with self.robot_lock:
            if name in MOTIONS and not kwargs.get("dry_run"):
                return self._motion(name, args, kwargs)
            out = super().dispatch(name, args, kwargs)
        if name == "measure":
            self._ingest(out)
        return out


class CoactSession(CoactMixin, RealtimeSession):
    """A CoAct agent on DAPM-Bench's real-time RoboTwin server."""
