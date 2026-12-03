"""The host side of ``robot.*`` for ActiveArena: RoboDojo's robot calls (HexaShell's
:class:`~hexashell.robot.host.RobotHost` and its motion :class:`~hexashell.motion.driver.Driver`, unchanged) on the
S1's two arms, plus the head.

What differs from HexaShell's RoboTwin host (:class:`hexashell.benches.robotwin.host.TwinHost`) is underneath:

- the arms are the S1's, as HexaShell's six-joint chains (:class:`.rig.S1Model`): each action of the driver (six
  joints and an opening per arm) becomes the S1's 19 targets (:mod:`.protocol`), the locked joint of each arm
  at its start angle, the head where it was last turned and the torso where it started;
- a reading becomes HexaShell's: six of the seven joints, the flange from the pose of the arm's last link,
  the fingers' opening;
- ``robot.head(pitch=, yaw=)`` turns the head camera (one step, the arms holding still);
- the pictures come with depth (perception: :class:`~hexashell.vision.rgbd.DepthScene`), the head camera's
  pose changes with the head; the table top's height is the task layout's (the episode's facts).

Pictures are rendered when a call needs them, once per step and camera.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from hexashell.errors import Refused
from hexashell.kernel.host import CallFailed, Stop
from hexashell.motion.driver import EpisodeOver
from hexashell.robot.host import RobotHost
from hexashell.state import ArmReading, Snapshot
from hexashell.vision.cameras import Camera
from hexashell.vision.rgbd import DepthView, spot

from hexashell.benches.armhost import camera_checker
from hexashell.benches.session import SimError, SimRefused

from . import protocol as P
from .results import Head
from .rig import S1Model

ARMS = P.ARMS
#: spots this far (m) off the table's extent are warned of
TABLE_MARGIN = 0.05
#: a head turn has arrived within this (degrees of view); else one more step
HEAD_TOL_DEG = 1.0


def snapshot(model: S1Model, proprio: dict, *, seq: int, step: int | None, facts: dict) -> Snapshot:
    arms = {arm: ArmReading(joints=model.to_hexa(arm, proprio[arm]["joints"]),
                            flange=model.flange(arm, np.asarray(proprio[arm]["tip"], float).reshape(4, 4)),
                            gripper=float(proprio[arm]["gripper"])) for arm in ARMS}
    return Snapshot(seq=seq, arms=arms, images={}, instruction=str(facts.get("instruction") or ""), step=step,
                    step_limit=int(facts.get("step_limit") or P.step_limit(str(facts.get("task")))),
                    info={"task_name": facts.get("task"), "seed": facts.get("seed")})


def readings(proprio: dict, model: S1Model | None = None) -> dict[str, float]:
    """Joint name -> angle of the readings (arms, head, torso), by the model's joint names (the S1's by default)."""
    arm_joints = model.arm_joints if model is not None else P.ARM_JOINTS
    head_joints = model.head_joints if model is not None else P.HEAD_JOINTS
    out = {}
    for arm in ARMS:
        out.update(zip(arm_joints[arm], (float(v) for v in proprio[arm]["joints"])))
    out.update(zip(head_joints, (float(v) for v in proprio["head"])))
    out.update(zip(P.TORSO_JOINTS, (float(v) for v in proprio["torso"])))
    return out


def table_extent(table: dict) -> tuple[tuple[float, float], tuple[float, float]]:
    """The table top's extent in x and y: a fan's bounding box (its arc around the robot), else ActiveArena's
    default table (1.2 x 0.7 m around its centre)."""
    cx, cy = (float(v) for v in table.get("center_xy", (0.0, 0.0)))
    if "fan_outer_radius" in table:
        r = float(table.get("fan_double_upper_outer_radius", table["fan_outer_radius"]))
        a0 = float(table.get("fan_theta_start_world_rad", 0.0))
        a1 = float(table.get("fan_theta_end_world_rad", math.pi))
        thetas = np.linspace(a0, a1, 181)
        xs = np.r_[cx + r * np.cos(thetas), cx]
        ys = np.r_[cy + r * np.sin(thetas), cy]
        return (float(xs.min()), float(xs.max())), (float(ys.min()), float(ys.max()))
    return (cx - 0.6, cx + 0.6), (cy - 0.35, cy + 0.35)


class S1Host(RobotHost):
    """``session``: the :class:`~.session.AASession` (call, status, over, fail, over_reason)."""

    def __init__(self, session, opened: dict, model: S1Model, *, scene=None, log: Callable[[dict], None] | None = None,
                 attach: Callable[[str, np.ndarray, str], None] | None = None,
                 on_step: Callable[[int, dict, Any], None] | None = None, speed=None):
        self.session = session
        self.facts = dict(opened["facts"])
        self.model = model
        self.seq = 0
        self.log = log or (lambda event: None)
        self.cams = tuple(c for c in P.CAMERAS if c in self.facts.get("cameras", P.CAMERAS))
        self.check_cam = camera_checker(self.cams, {"left": "left_wrist", "right": "right_wrist",
                                                    "cam_head": "head"})
        self._views: tuple[int | None, dict[str, DepthView]] = (None, {})
        start = opened["start"]
        self.proprio = start
        self.head_target = np.asarray(start["head"], float).reshape(2).copy()
        self.torso_target = float(np.asarray(start["torso"], float).reshape(-1)[0])
        first = snapshot(model, start, seq=0, step=session.step, facts=self.facts)
        self.snap = first
        table = dict(self.facts.get("table") or {})
        self.table_z = round(float(table.get("top_z", 0.74)), 4)
        table_x, table_y = table_extent(table)
        rig = model.rig(table_z=self.table_z, table_x=table_x, table_y=table_y)
        super().__init__(None, first, scene=scene, log=log, attach=attach, on_step=on_step, speed=speed, rig=rig)
        self.start_grippers = {arm: first.arms[arm].gripper for arm in ARMS}
        self.log({"kind": "table", "z": self.table_z, "x": table_x, "y": table_y, "shape": table.get("shape")})

    def bind_scene(self, scene) -> None:
        scene.bind(self.views, hands={arm: (lambda arm=arm: self.driver.grasp_pose(arm)) for arm in self.rig.arms})
        self.carry = scene

    # -- the episode -------------------------------------------------------------------------------
    def over(self) -> bool:
        return self.session.over

    def over_reason(self) -> str:
        return self.session.over_reason()

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        try:
            if name == "head":
                return self._head_call(args, kwargs)
            return super().dispatch(name, args, kwargs)
        except SimRefused as exc:
            raise CallFailed("ValueError", str(exc)) from None
        except SimError as exc:
            self.session.fail(str(exc).splitlines()[0])
            raise Stop(self.session.over_reason()) from None

    def _head_call(self, args: tuple, kwargs: dict) -> Head:
        if self.over():
            raise Stop(self.over_reason())
        start_step = self.snap.step
        try:
            return self._head(*args, **kwargs)
        except EpisodeOver as exc:
            self.verdict = exc.verdict or {}
            end = self.verdict.get("step")
            into = end - start_step if end is not None and start_step is not None else 0
            self.log({"kind": "verdict", "during": "head", "step": end, "into": into})
            raise Stop(f"{self.over_reason()} (during robot.head(), {into} steps into it)") from None
        except Refused as exc:
            raise CallFailed("ValueError", str(exc)) from None
        except TypeError as exc:
            if "argument" in str(exc):
                raise CallFailed("TypeError", f"robot.head: {exc}") from None
            raise

    # -- the head --------------------------------------------------------------------------------------
    def head_angles(self) -> tuple[float, float]:
        """The head camera's (pitch, yaw) now, in degrees."""
        return self.model.view_angles(readings(self.proprio, self.model))

    def _head(self, pitch=None, yaw=None) -> Head:
        for name, value in (("pitch", pitch), ("yaw", yaw)):
            if value is not None and not (isinstance(value, (int, float)) and math.isfinite(float(value))):
                raise Refused(f"head({name}=...) is a number of degrees")
        now = readings(self.proprio, self.model)
        asked_pitch, asked_yaw = self.head_angles()
        asked = (asked_pitch if pitch is None else float(pitch), asked_yaw if yaw is None else float(yaw))
        q_yaw, q_pitch = self.model.solve_head(asked[0], asked[1], now)
        self.head_target = np.array([q_yaw, q_pitch], float)
        start = self.driver.actions
        for _ in range(2):  # one step turns the head; a second when it fell short
            self.driver.send()
            got = self.head_angles()
            if abs(got[0] - asked[0]) <= HEAD_TOL_DEG and abs((got[1] - asked[1] + 180) % 360 - 180) <= HEAD_TOL_DEG:
                break
        got = self.head_angles()
        notes = []
        reach = self.model.view_angles(dict(now, **dict(zip(self.model.head_joints, (q_yaw, q_pitch)))))
        if abs(reach[0] - asked[0]) > HEAD_TOL_DEG or abs((reach[1] - asked[1] + 180) % 360 - 180) > HEAD_TOL_DEG:
            notes.append(f"the head turns at most to pitch {reach[0]:.0f} yaw {reach[1]:.0f} that way (its joints' "
                         f"limits)")
        result = Head(pitch=round(got[0], 1), yaw=round(got[1], 1), asked=(round(asked[0], 1), round(asked[1], 1)),
                      steps=self.driver.actions - start, steps_left=self.snap.steps_left, notes=notes)
        self.log({"kind": "head", "asked": asked, "joints": [q_yaw, q_pitch], "got": got, "steps": result.steps})
        return result

    # -- the driver's link to the simulator ------------------------------------------------------
    def act(self, action: dict) -> Snapshot:
        if self.session.over:
            raise EpisodeOver(self.session.verdict)
        parts = {}
        for arm in ARMS:
            parts[arm] = self.model.to_s1(arm, action[f"{arm}_arm_joint_state"])
            parts[f"{arm}_grip"] = float(np.asarray(action[f"{arm}_ee_joint_state"], float).reshape(-1)[0])
        q = P.pack_action(left=parts["left"], left_grip=parts["left_grip"], right=parts["right"],
                          right_grip=parts["right_grip"], head=self.head_target, torso=self.torso_target)
        reply = self.session.call("act", action=np.asarray(q, float))
        self.seq += 1
        self.proprio = reply["proprio"]
        self.snap = snapshot(self.model, reply["proprio"], seq=self.seq, step=self.session.step, facts=self.facts)
        self.on_step(self.seq, reply["proprio"], q)
        return self.snap

    # -- pictures --------------------------------------------------------------------------------
    def views(self, cams=None) -> dict[str, DepthView]:
        """The cameras at this step (each rendered once per step); ``cams``: only those (unknown ones left out)."""
        names = list(self.cams) if cams is None else [c for c in (self.check_cam(c) for c in cams)]
        step = self.session.step
        if self._views[0] != step:
            self._views = (step, {})
        have = self._views[1]
        missing = [c for c in names if c not in have]
        if missing:
            obs = self.session.call("observe", cams=missing, robot_mask=True, depth=True, parts=False)["obs"]
            for cam in missing:
                c = obs["cameras"][cam]
                camera = Camera(cam, float(c["focal"]), np.asarray(c["pose"], float), int(c["width"]),
                                int(c["height"]))
                image = obs["images"][cam]
                robot = obs["robot"].get(cam)
                if robot is None:
                    robot = np.zeros(image.shape[:2], bool)
                have[cam] = DepthView(cam, image, np.asarray(obs["depth"][cam], np.float32), camera,
                                      np.asarray(robot, bool), step=int(obs["step"]))
            self.log({"kind": "render", "cams": missing, "step": obs["step"], "s": obs.get("render_s")})
        return {c: have[c] for c in names}

    def cached_views(self) -> dict[str, DepthView]:
        step, have = self._views
        return dict(have) if step == self.session.step else {}

    def pictures(self, cams=None) -> dict[str, np.ndarray]:
        return {cam: v.image for cam, v in self.views(cams).items()}

    def pictures_now(self, cams=None) -> dict[str, np.ndarray]:
        wanted = None if cams is None else [c for c in cams if c in self.cams]
        return self.pictures(wanted)

    def cameras_now(self, cams=None) -> dict:
        wanted = None if cams is None else [c for c in cams if c in self.cams]
        return {cam: v.camera for cam, v in self.views(wanted).items()}

    # -- perception --------------------------------------------------------------------------------
    def _find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        return self._need_scene().find(self.check_cam(cam), text, at=at, points=points, labels=labels, box=box)

    def _to_world(self, cam, xy, *, z=None, pair=None):
        cam = self.check_cam(cam)
        need = [cam]
        if pair is not None:
            try:
                need.append(self.check_cam(pair[0]))
            except (TypeError, IndexError):
                raise Refused("to_world(pair=(cam2, (x2, y2))): a pixel of the same point in another camera") from None
        return spot(self.views(need), cam, xy, z=z, pair=pair, check_cam=self.check_cam)

    def table_area(self) -> tuple:
        (x0, x1), (y0, y1) = self.rig.table_x, self.rig.table_y
        return (x0 - TABLE_MARGIN, x1 + TABLE_MARGIN), (y0 - TABLE_MARGIN, y1 + TABLE_MARGIN)

    def _need_scene(self):
        if self.scene is None:
            raise Refused("find and measure are not available in this run (no SAM3 service); to_world and the "
                          "pictures work")
        return self.scene
