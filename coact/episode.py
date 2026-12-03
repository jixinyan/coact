"""A HexaShell Episode for one CoAct agent: the Board's calls defined in its sandbox before its first reply, and
its unread news (messages, facts its partner found, arm changes, alerts, conflicts) added to the output of each
of its cells."""

from __future__ import annotations

from hexashell.runtime.episode import Episode

from .events import events_text
from .session import INIT_CELL


class CoactEpisode(Episode):
    def _setup(self) -> None:
        super()._setup()
        self._init_helpers()

    def _init_helpers(self) -> None:
        result = self.kernel.run(INIT_CELL)
        if result.error:
            raise RuntimeError(f"CoAct's init cell failed: {result.error}")
        self.rec.event({"kind": "coact_init", "agent": self.session.agent})

    def _ensure_helpers(self) -> None:
        """A cell that timed out or crashed took the worker, and the Board's functions, with it: the kernel
        starts a new worker for the next cell; define them in it first."""
        proc = getattr(self.kernel, "proc", None)
        if proc is None or proc.poll() is not None:
            self._init_helpers()

    def _cell(self, code: str) -> str:
        self._ensure_helpers()
        text = super()._cell(code)
        news = events_text(self.session.board.events.pending(self.session.agent))
        if news:
            self.rec.event({"kind": "events_delivered", "text": news})
            text += "\n" + news
        return text
