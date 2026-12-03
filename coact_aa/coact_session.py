"""CoAct's two agents on ActiveArena's S1: :class:`coact.session.CoactMixin` over the ActiveArena session, both
connected to one :mod:`.pair_server`.

What differs from CoAct on RoboTwin:
- the S1 has a head that turns its camera: the Perception agent holds it (:data:`HEAD_HOLDER`); the server
  takes head targets only from that connection, and the Manipulator's ``robot.head`` is refused with a hint;
- the world moves only when acted on (the server counts steps), but the partner's steps move it between this
  agent's calls: robot readings are read again before looking, measuring or checking a path (:meth:`refresh`);
- the S1's arms are seven-jointed: an arm taken over is commanded in the driver's joints (``model.to_hexa``).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from coact.hexa import ROLES
from coact.session import FRESH_OPS, CoactMixin

from .host import snapshot
from .session import PROMPTS, AASession

#: the agent that turns the head camera
HEAD_HOLDER = "perception"
COACT_PROMPTS = Path(__file__).resolve().parents[1] / "coact" / "prompts"
PAIR_NOTE = Path(__file__).resolve().parent / "pair_prompts" / "98_pair.md"


def pair_prompt_dir(out: Path, role: str) -> Path:
    """The ActiveArena system prompt with CoAct's shared calls (97), the note on sharing this robot (98) and the
    agent's role (99) on top."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, not {role!r}")
    target = Path(out).resolve() / "prompts"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(PROMPTS, target)
    shutil.copy(COACT_PROMPTS / "coact.md", target / "97_coact.md")
    shutil.copy(PAIR_NOTE, target / "98_pair.md")
    shutil.copy(COACT_PROMPTS / "roles" / f"{role}.md", target / "99_role.md")
    return target


class PairAASession(AASession):
    """An ActiveArena session on a server it shares with a partner."""

    def __init__(self, info, *, prompt_dir: str | Path, **kw):
        super().__init__(info, **kw)
        self._prompt_dir = str(Path(prompt_dir).resolve())

    def prompt_folder(self) -> str:
        return self._prompt_dir

    def refresh(self) -> None:
        """The robot as it is now: the partner may have stepped the world since this agent's last call."""
        if self.host is None or self.over:
            return
        from hexashell.benches.session import SimError

        try:
            proprio = self.call("state")["proprio"]
        except SimError:
            return
        host = self.host
        if host.snap is None or host.snap.step != self.step:
            host.seq += 1
        host.proprio = proprio
        host.snap = snapshot(host.model, proprio, seq=host.seq, step=self.step, facts=host.facts)
        host.driver.now = host.snap

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        if name in FRESH_OPS:
            self.refresh()
        return super().dispatch(name, args, kwargs)


class CoactAASession(CoactMixin, PairAASession):
    def _claim_parts(self, mine: set[str]) -> list[str]:
        return sorted(mine) + (["head"] if self.agent == HEAD_HOLDER else [])

    def _take_over(self, arms: set[str]) -> None:
        proprio = self.call("state")["proprio"]
        driver, model = self.host.driver, self.host.model
        for arm in arms:
            driver.command[arm] = np.asarray(model.to_hexa(arm, proprio[arm]["joints"]), float).copy()
            driver.grip_goal[arm] = float(proprio[arm]["gripper"])
        try:
            driver.send()
        except Exception:  # noqa: BLE001 - the episode is over; the next call says so
            pass

    def card(self, settings) -> tuple[str, dict]:
        text, used = super().card(settings)
        if self.agent == HEAD_HOLDER:
            text += "You hold the head: only you turn the head camera (robot.head).\n"
        else:
            text += f"The head camera is the {HEAD_HOLDER} agent's: ask it (say) to look where you need.\n"
        return text, used

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        if name == "head" and self.agent != HEAD_HOLDER:
            from hexashell.kernel.host import CallFailed

            raise CallFailed("RobotError", f"the head is the {HEAD_HOLDER} agent's: say() where it should look, or "
                                           "look with your wrist camera")
        return super().dispatch(name, args, kwargs)
