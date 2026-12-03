"""The ``robot`` object a cell sees in an ActiveArena episode: RoboTwin's (RoboDojo's calls, see
:mod:`hexashell.benches.robotwin.proxy`) plus the S1's head.

Units: metres, degrees.  World frame: x to the robot's right, y away from the robot, z up.  Pixels are
(x, y) = (column, row) from the top-left corner.

Imported by the sandboxed cell worker before it is confined: nothing here may import lazily.
"""

from __future__ import annotations

from hexashell.benches.robotwin import proxy as _twin
from hexashell.robot.proxy import Blocked, Dropped, NotExecuted, RobotError  # noqa: F401

from . import results  # noqa: F401 - the head's result type, unpickled in the worker


class Robot(_twin.Robot):
    def head(self, pitch=None, yaw=None):
        """Turn the head camera: ``pitch`` degrees down from level (more = steeper), ``yaw`` degrees
        to the robot's left (negative: to its right).  Left out, an angle stays as it is.  Uses steps
        (the arms hold still meanwhile); the head picture is the new view from then on.  Returns a Head
        (.pitch, .yaw, .steps)."""
        return self._call("head", (), dict(pitch=pitch, yaw=yaw))

    def __repr__(self) -> str:
        return ("robot: goto, gripper, home, wait, head | find, measure, to_world, to_pixel | "
                "task, state, image, look, camera, things")
