"""The shared Board of CoAct (v2: CoAct-mini's Board plus what it lacked).

Mini's three parts stay: messages between the two agents, who holds which arm (``claim``/``give``/``release``), and
named shared facts. An agent that holds both arms and leaves one still and empty for ``IDLE_S`` loses that one to
its partner's ``claim`` at once, without a reply of its own. Added: every ``robot.measure`` result of either agent becomes a shared fact by itself, merged
with the fact of the same object (``ingest``); and each agent's news (messages, facts its partner found, arm
changes, alerts, conflicts) waits in a queue that a cell can read (``inbox``) or wait on (``wait_inbox``,
``wait_shared``), so an answer can be used in the cell that waits for it.

Both agents' sessions live in one process (two threads) and hold the same Board; every method is thread-safe.
Ownership changes call the subscribers (the sessions), which tell the simulator server through its ``claim``.
"""

from __future__ import annotations

import copy
import re
import threading
import time
from collections.abc import Callable, Sequence

import numpy as np

from .events import MAX_BLOCK_S, Events

ARMS = ("left", "right")
DEFAULT_AGENTS = ("manipulator", "perception")
DEFAULT_OWNERS = {"left": "manipulator", "right": "perception"}
#: two measurements of objects with a word in common this close (or within twice their errors) are one object
MATCH_M = 0.04
#: a fact the partner hears of: a new object, one that moved this far, or one measured at least twice as precisely
MOVED_M = 0.01
#: an arm that a partner holds as its second, still and empty this long (simulated seconds), goes to a claim at once
IDLE_S = 20.0
STOP_WORDS = {"the", "a", "an", "of", "on", "in", "with", "and", "to", "at"}


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP_WORDS]


def object_label(label: str) -> str:
    """What a measurement is of: its label, or "spot" for a measured pixel (HexaShell labels it "at (u, v)")."""
    label = str(label or "object")
    return "spot" if re.fullmatch(r"\s*at\s*\(\s*\d+\s*,\s*\d+\s*\)\s*", label) else label


def _floats(v) -> list[float] | None:
    return None if v is None else [round(float(x), 4) for x in np.asarray(v, float).reshape(-1)]


def fact_line(name: str, f: dict) -> str:
    """One fact on one line, as news and printouts show it."""
    parts = [name + ":"]
    if f.get("xyz") is not None:
        parts.append("(" + ", ".join(f"{float(v):.3f}" for v in f["xyz"]) + ")")
    if f.get("err_m") is not None:
        parts.append(f"±{float(f['err_m']) * 1000:.0f} mm")
    if f.get("size"):
        parts.append("size " + "×".join(f"{float(v):.3f}" for v in f["size"]))
    if f.get("top") is not None:
        parts.append(f"top {float(f['top']):.3f}")
    parts.append(f"by {f.get('by')} at {float(f.get('t') or 0):.1f} s")
    rest = {k: v for k, v in f.items() if k not in ("xyz", "err_m", "size", "top", "by", "t", "views", "label",
                                                     "grip_yaw")}
    if rest:
        parts.append(", ".join(f"{k}: {v}" for k, v in rest.items()))
    return " ".join(parts)


class Board:
    def __init__(self, agents: Sequence[str] = DEFAULT_AGENTS, owners: dict[str, str | None] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.agents = tuple(agents)
        self._owners: dict[str, str | None] = dict(DEFAULT_OWNERS if owners is None else owners)
        for arm in ARMS:
            self._owners.setdefault(arm, None)
        self.clock = clock
        self.events = Events(self.agents, clock)
        self._facts: dict[str, dict] = {}
        self._arms_log: list[dict] = []
        self._moving: dict[str, str | None] = {arm: None for arm in ARMS}
        #: when each arm last stopped moving or changed hands (the Board's clock, which may not be readable yet: an
        #: episode's simulated time starts at 0)
        self._still_since: dict[str, float] = {arm: 0.0 for arm in ARMS}
        self._subscribers: list[Callable[[dict[str, str | None]], None]] = []
        self._lock = threading.RLock()
        self._facts_changed = threading.Condition(self._lock)
        self.closed = False
        #: the agents' sessions, by role (run_pair fills it): an arm in the way goes home on its holder's session
        self.sessions: dict = {}

    def other(self, agent: str) -> str:
        return next(a for a in self.agents if a != agent)

    # -- news -----------------------------------------------------------------------------------------------
    def _post(self, kind: str, text: str, to: str, sender: str | None, data: dict | None = None) -> None:
        self.events.post(kind, text, to=to, sender=sender, data=data)

    @staticmethod
    def _news(events) -> list[dict]:
        return [{"id": e.id, "t": e.t, "kind": e.kind, "from": e.sender, "text": e.text} for e in events]

    def say(self, sender: str, text: str) -> int:
        (e,) = self.events.post("message", str(text), to=self.other(sender), sender=sender)
        return e.id

    def inbox(self, agent: str, kinds: Sequence[str] | None = None) -> list[dict]:
        """The agent's unread news, oldest first; marks it read."""
        return self._news(self.events.pending(agent, kinds))

    def wait_inbox(self, agent: str, kinds: Sequence[str] | None = None, timeout: float = 30.0) -> list[dict]:
        """Block until news (of ``kinds``) arrives and return it; [] at the timeout or once the Board closes."""
        return self._news(self.events.wait(agent, kinds, timeout))

    # -- arms (CoAct-mini's) ----------------------------------------------------------------------------------
    def owners(self) -> dict[str, str | None]:
        with self._lock:
            return dict(self._owners)

    def subscribe(self, cb: Callable[[dict[str, str | None]], None]) -> None:
        with self._lock:
            self._subscribers.append(cb)

    def _check(self, agent: str, arm: str) -> str | None:
        if agent not in self.agents:
            return f"unknown agent {agent!r}"
        if arm not in ARMS:
            return f"unknown arm {arm!r}: use {list(ARMS)}"
        return None

    def _set_owner(self, arm: str, to: str | None, why: str) -> None:
        old = self._owners[arm]
        self._owners[arm] = to
        self._still_since[arm] = float(self.clock())       # an arm just received is not idle yet
        self._arms_log.append({"kind": "owner", "t": self.clock(), "arm": arm, "from": old, "to": to, "why": why})
        owners = dict(self._owners)
        for cb in list(self._subscribers):
            cb(owners)

    def idle(self, arm: str) -> float:
        """How long ``arm`` has stood still in its holder's hands (0 while it moves)."""
        with self._lock:
            return 0.0 if self._moving[arm] is not None else max(0.0, float(self.clock()) - self._still_since[arm])

    def _spare(self, holder: str, arm: str, empty: Callable[[str, str], bool] | None) -> bool:
        """``arm`` is the holder's second arm, still for ``IDLE_S`` and holding nothing (``empty`` says so)."""
        other = next(a for a in ARMS if a != arm)
        return (self._owners[other] == holder and self.idle(arm) >= IDLE_S
                and empty is not None and bool(empty(holder, arm)))

    def claim(self, agent: str, arm: str, empty: Callable[[str, str], bool] | None = None) -> dict:
        """Take a free arm, or the second arm of a partner that holds both and has left this one still and empty
        for ``IDLE_S`` (``empty(holder, arm)``: it holds nothing; without it no held arm is taken). Any other held
        arm is not taken: its holder is asked to give it."""
        with self._lock:
            error = self._check(agent, arm)
            if error:
                return {"ok": False, "error": error}
            holder = self._owners[arm]
            if holder not in (None, agent) and self._spare(holder, arm, empty):
                self._set_owner(arm, agent, "idle")
                self._post("arm", f"{agent} took your {arm} arm: you held both and had not moved this one for "
                           f"{IDLE_S:.0f} s (claim('{arm}') asks for it back)", holder, agent,
                           {"arm": arm, "taken_by": agent})
                return {"ok": True, "owners": dict(self._owners), "taken_from": holder}
            if holder not in (None, agent):
                self._post("arm", f"{agent} asks for your {arm} arm: give('{arm}', '{agent}') hands it over",
                           holder, agent, {"arm": arm, "asks": agent})
                return {"ok": False, "held_by": holder}
            if holder is None:
                self._set_owner(arm, agent, "claimed")
            return {"ok": True, "owners": dict(self._owners)}

    def release(self, agent: str, arm: str) -> dict:
        with self._lock:
            error = self._check(agent, arm)
            if error or self._owners[arm] != agent:
                return {"ok": False, "error": error or f"{agent} does not hold the {arm} arm"}
            self._set_owner(arm, None, "released")
            self._post("arm", f"{agent} released the {arm} arm: claim('{arm}') takes it", self.other(agent), agent,
                       {"arm": arm})
            return {"ok": True, "owners": dict(self._owners)}

    def give(self, agent: str, arm: str, to: str, why: str = "given") -> dict:
        with self._lock:
            error = self._check(agent, arm) or (None if to in self.agents else f"unknown agent {to!r}")
            if error or self._owners[arm] != agent:
                return {"ok": False, "error": error or f"{agent} does not hold the {arm} arm"}
            self._set_owner(arm, to, why)
            if to != agent:
                self._post("arm", f"{agent} gave you the {arm} arm", to, agent, {"arm": arm})
            return {"ok": True, "owners": dict(self._owners)}

    def set_moving(self, arm: str, agent: str | None, goal: dict | None = None) -> None:
        with self._lock:
            self._moving[arm] = None if agent is None else (agent, copy.deepcopy(goal))
            if agent is None:
                self._still_since[arm] = float(self.clock())

    def moving(self, arm: str) -> str | None:
        """The agent whose motion is moving ``arm`` now, if any."""
        with self._lock:
            m = self._moving[arm]
            return None if m is None else m[0]

    def moving_goal(self, arm: str) -> dict | None:
        """Where the motion moving ``arm`` now goes (a goto's target), if it is known."""
        with self._lock:
            m = self._moving[arm]
            return None if m is None else copy.deepcopy(m[1])

    # -- shared facts -----------------------------------------------------------------------------------------
    def _publish(self, agent: str, name: str, entry: dict, news: bool) -> None:
        self._facts[name] = entry
        self._facts_changed.notify_all()
        if news:
            self._post("fact", fact_line(name, entry), self.other(agent), agent, {"name": name})

    def share(self, agent: str, name: str, value: dict) -> dict:
        with self._lock:
            entry = {**copy.deepcopy(dict(value)), "by": agent, "t": self.clock()}
            self._publish(agent, str(name), entry, news=True)
            return copy.deepcopy(entry)

    def _match(self, label: str, xyz, err_m: float) -> str | None:
        mine = {w for w in words(label) if len(w) >= 3}
        best, best_d = None, None
        for name, f in self._facts.items():
            if f.get("xyz") is None or not mine & {w for w in words(f.get("label") or name) if len(w) >= 3}:
                continue
            d = float(np.linalg.norm(np.subtract(f["xyz"], xyz)))
            if d <= max(MATCH_M, 2 * (err_m + float(f.get("err_m") or 0))) and (best_d is None or d < best_d):
                best, best_d = name, d
        return best

    def _new_name(self, label: str) -> str:
        base = "_".join(words(label)) or "object"
        name, n = base, 1
        while name in self._facts:
            n += 1
            name = f"{base}_{n}"
        return name

    def ingest(self, agent: str, thing: dict) -> str | None:
        """A measurement (a HexaShell Thing's fields) as a shared fact: the fact of the same object is updated
        (a rougher measurement that agrees with it keeps its position), else a new one is named after the label.
        The partner hears of new objects, moves and much better precision. Returns the fact's name."""
        if not thing.get("found") or thing.get("center_xyz") is None:
            return None
        label = object_label(thing.get("label"))
        xyz = _floats(thing["center_xyz"])
        err = 0.01 if thing.get("err_mm") is None else float(thing["err_mm"]) / 1000.0
        entry = {"label": label, "xyz": xyz, "err_m": round(err, 4), "size": _floats(thing.get("size")),
                 "top": None if thing.get("top") is None else round(float(thing["top"]), 4),
                 "grip_yaw": thing.get("grip_yaw"), "views": list(thing.get("views") or []), "by": agent}
        with self._lock:
            name = self._match(label, xyz, err)
            old = self._facts.get(name) if name else None
            entry["t"] = self.clock()
            if old is None:
                name = self._new_name(label)
                self._publish(agent, name, entry, news=True)
                return name
            old_err = float(old.get("err_m") or err)
            d = float(np.linalg.norm(np.subtract(old["xyz"], xyz)))
            if err > 3 * old_err and d <= err:
                self._publish(agent, name, {**old, "t": entry["t"]}, news=False)     # agrees, less precise
                return name
            self._publish(agent, name, entry, news=d > MOVED_M or err <= old_err / 2)
            return name

    def shared(self, name: str | None = None):
        """All facts by name, or one fact (None if there is none)."""
        with self._lock:
            if name is not None:
                return copy.deepcopy(self._facts.get(str(name)))
            return copy.deepcopy(self._facts)

    def wait_shared(self, name: str, newer_than: float | None = None, timeout: float = 30.0) -> dict | None:
        """Block until fact ``name`` exists (newer than ``newer_than``, a time on the Board's clock) and return
        it; None at the timeout or once the Board closes."""
        deadline = time.monotonic() + max(0.0, min(float(timeout), MAX_BLOCK_S))
        with self._facts_changed:
            while True:
                f = self._facts.get(str(name))
                if f is not None and (newer_than is None or float(f["t"]) > float(newer_than)):
                    return copy.deepcopy(f)
                left = deadline - time.monotonic()
                if self.closed or left <= 0:
                    return None
                self._facts_changed.wait(left)

    # -- the end ----------------------------------------------------------------------------------------------
    def close(self) -> None:
        self.events.close()
        with self._facts_changed:
            self.closed = True
            self._facts_changed.notify_all()

    def log(self) -> dict:
        with self._lock:
            return {"events": self.events.history(), "facts": copy.deepcopy(self._facts),
                    "objects": list(self._facts), "arms": copy.deepcopy(self._arms_log)}
