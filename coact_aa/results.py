"""Result types of the S1's own robot calls (the head), printed like HexaShell's (:mod:`hexashell.robot.results`).

The host sends results to the cell worker as pickles: the worker imports this module before it is
confined (through :mod:`.proxy`), so keep it free of imports beyond the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Head:
    """Where the head points after ``robot.head``: pitch (degrees down from level) and yaw (degrees to the
    robot's left), as asked and as reached."""

    pitch: float
    yaw: float
    asked: tuple[float, float]
    steps: int = 0
    steps_left: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return abs(self.pitch - self.asked[0]) <= 1.0 and abs(self.yaw - self.asked[1]) <= 1.0

    def __str__(self) -> str:
        left = "" if self.steps_left is None else f"  [{self.steps_left} steps left]"
        head = f"Head: pitch {self.pitch:.0f} yaw {self.yaw:.0f}"
        if not self.ok:
            head += f" (asked pitch {self.asked[0]:.0f} yaw {self.asked[1]:.0f})"
        lines = [f"{head}  {self.steps} steps{left}"] + [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __repr__ = __str__
