"""Per-agent news queues of CoAct: what wakes an agent and what is appended to its cells' output.

Every posted event goes to one or more agents. Each agent reads its unread events (``pending``), or blocks until
some arrive (``wait``), from inside a cell, so an agent with nothing to do spends no model replies. ``close``
wakes every waiter when the episode ends. Thread-safe: both agents' sessions run in threads of one process.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field

KINDS = ("message", "fact", "arm", "alert", "conflict")
#: every blocking call is capped below the kernel's idle limit (150 s)
MAX_BLOCK_S = 120.0
#: events shown at the end of a cell's output
EVENT_LINES = 12


@dataclass(frozen=True)
class Event:
    id: int
    t: float
    kind: str
    sender: str | None
    to: str
    text: str
    data: dict = field(default_factory=dict)


class Events:
    def __init__(self, agents: Sequence[str], clock: Callable[[], float]):
        self.agents = tuple(agents)
        self._clock = clock
        self._ids = itertools.count(1)
        self._all: list[Event] = []
        self._unread: dict[str, list[Event]] = {a: [] for a in self.agents}
        self._cond = threading.Condition()
        self.closed = False

    def post(self, kind: str, text: str, *, to: str | Sequence[str] | None = None, sender: str | None = None,
             data: dict | None = None) -> list[Event]:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}: use one of {KINDS}")
        if to is None:
            targets = [a for a in self.agents if a != sender]
        else:
            targets = [to] if isinstance(to, str) else list(to)
        unknown = [a for a in targets if a not in self._unread]
        if unknown:
            raise ValueError(f"unknown agent(s) {unknown}: use {self.agents}")
        t = self._clock()
        with self._cond:
            out = [Event(next(self._ids), float(t), kind, sender, a, str(text), dict(data or {})) for a in targets]
            for e in out:
                self._all.append(e)
                self._unread[e.to].append(e)
            self._cond.notify_all()
        return out

    def _take(self, agent: str, kinds: Iterable[str] | None, peek: bool) -> list[Event]:
        wanted = None if kinds is None else set(kinds)
        queue = self._unread[agent]
        got = [e for e in queue if wanted is None or e.kind in wanted]
        if not peek and got:
            ids = {e.id for e in got}
            self._unread[agent] = [e for e in queue if e.id not in ids]
        return got

    def pending(self, agent: str, kinds: Iterable[str] | None = None, peek: bool = False) -> list[Event]:
        """Unread events of ``agent`` (of ``kinds``), oldest first; marks them read unless ``peek``."""
        with self._cond:
            return self._take(agent, kinds, peek)

    def wait(self, agent: str, kinds: Iterable[str] | None = None, timeout: float = 60.0) -> list[Event]:
        """Block until unread events of ``kinds`` exist and return them (marked read); [] on timeout or once
        closed. ``timeout`` is in wall seconds (the episode runs at real time), capped at MAX_BLOCK_S."""
        kinds = None if kinds is None else tuple(kinds)
        deadline = time.monotonic() + max(0.0, min(float(timeout), MAX_BLOCK_S))
        with self._cond:
            while True:
                if self.closed:
                    return []
                got = self._take(agent, kinds, peek=False)
                if got:
                    return got
                left = deadline - time.monotonic()
                if left <= 0:
                    return []
                self._cond.wait(left)

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()

    def history(self) -> list[dict]:
        with self._cond:
            return [asdict(e) for e in self._all]


def events_text(events: Sequence[Event], cap: int = EVENT_LINES) -> str:
    """Events as appended to a cell's output: newest first, one line each, at most ``cap`` lines."""
    if not events:
        return ""
    newest = sorted(events, key=lambda e: (e.t, e.id), reverse=True)
    lines = [f"[{e.kind} from {e.sender or 'system'} @{e.t:.1f}s] {e.text}" for e in newest[:cap]]
    if len(newest) > cap:
        lines.append(f"... and {len(newest) - cap} more")
    return "\n".join(lines)
