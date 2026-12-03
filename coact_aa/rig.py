"""One episode's model of the S1 on the episode side: the arms as a HexaShell :class:`~hexashell.motion.rig.Rig`,
the S1's arm joints against HexaShell's, the head's view angles.

The model is read from the URDF the simulator built the robot from (the path is in the episode's facts),
placed where the robot's root stands, with the torso, the head and the arms as the start readings have
them.  Each arm drives all seven joints (joints 1-2 are the shoulder, 3 the upper arm's turn, 4 the elbow,
5 the forearm's turn and 6-7 a wrist; 5-7 turn about one point), HexaShell's motion code patched for seven
(:mod:`.hexapatch`); with ``lock=2`` the upper arm's turn keeps its start angle instead and the arm is a
chain of six that HexaShell drives unpatched (its hand then hardly points down: see :mod:`.hexapatch`).  The
torso folds into the chain (:func:`.kinematics.reduce_arm`).  The flange is the wrist point (the origin of
``astribot_arm_<arm>_link_7``) with HexaShell's axes: x toward the fingertips (the link's -y), y the line the
fingers close along (the link's x).

The rig changes only when the torso turns (the arms ride on it): :meth:`S1Model.rig` is made again then.

The head: two joints, yaw (``astribot_head_joint_1``) then pitch (``astribot_head_joint_2``).  A view is
given as the head camera's pitch (degrees below level) and yaw (degrees from straight ahead, +y, toward the
robot's left, -x), as the hand's angles are; :meth:`S1Model.solve_head` finds the joints for one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hexashell.motion.chain import read_urdf_joints
from hexashell.motion.rig import GripperModel, Rig

from . import gripper as G
from . import hexapatch
from . import kinematics as K
from . import protocol as P

#: tip link frame -> flange frame: x = the link's -y (toward the fingertips), y = the link's x (the fingers
#: close along it), z = x cross y = the link's z
TOOL = G.TOOL
#: the arm joint (0-based) that keeps its start angle, or None: all seven driven
LOCK = None
#: the forearm's turn (0-based among the seven): what turns the hand about its pointing direction most
ROLL = 4
#: the grasp point between the finger pads, and the fingertips, this far beyond the wrist point (m):
#: ActiveArena's TCP (``gripper_bias`` of the S1's config), in the pads' span (0.19-0.233 m); the fingertips
#: swing out from 0.215 m (open) to 0.233 m (closed): the farther, for the table checks
GRASP_REACH = 0.21
TIP_REACH = 0.233
#: metres between the pads, fully open
OPEN_GAP_M = G.OPEN_GAP_M
#: simulated seconds of a step in which nothing moves (take_action's shortest arm path: 20 physics steps
#: of 1/250 s)
STEP_S = 0.08


def finger_gap(reading: float, squeezing: bool) -> float:
    return max(0.0, OPEN_GAP_M * float(reading))


#: the reading is the opening measured between the pads, as a fraction of the full opening (:mod:`.gripper`):
#: closed on nothing it reads 0.00-0.03
GRIPPER = GripperModel(gap=finger_gap, closed=0.03, jammed=0.97, leads=False, open_gap_m=OPEN_GAP_M)


@dataclass(frozen=True, eq=False)
class S1Rig(Rig):
    """HexaShell's rig with the joint (0-based, among the driven ones) whose half turn is the hand's roll."""

    roll_joint: int = -1


class S1Model:
    def __init__(self, urdf, root_pose, q: dict[str, float], *, arm_joints=None, tips=None, head_joints=None,
                 camera_link: str = "camera_head", view_axis=(1.0, 0.0, 0.0), workdir=".", lock: int | None = LOCK,
                 tool=TOOL, grasp_reach: float = GRASP_REACH, tip_reach: float = TIP_REACH):
        self.urdf = Path(urdf)
        self.joints = read_urdf_joints(self.urdf)
        self.limits = K.urdf_limits(self.urdf)
        self.root_pose = np.asarray(root_pose, float)
        self.q = dict(q)
        self.arm_joints = {a: tuple(v) for a, v in (arm_joints or P.ARM_JOINTS).items()}
        self.tips = dict(tips or P.ARM_TIPS)
        self.head_joints = tuple(head_joints or P.HEAD_JOINTS)
        self.camera_link = camera_link
        self.view_axis = np.asarray(view_axis, float) / np.linalg.norm(view_axis)
        self.workdir = Path(workdir)
        self.lock = None if lock is None else int(lock)
        self.tool = np.asarray(tool, float)
        self.grasp_reach, self.tip_reach = float(grasp_reach), float(tip_reach)
        free = tuple(i for i in range(7) if i != self.lock)
        self.specs = {a: K.ArmSpec(arm=a, joints=self.arm_joints[a], free=free, tip=self.tips[a], tool=self.tool)
                      for a in self.arm_joints}
        self.locked = {a: np.array([self.q.get(n, 0.0) for n in self.arm_joints[a]], float) for a in self.arm_joints}
        self._rigs = 0

    # -- joints ----------------------------------------------------------------------------------------
    def to_hexa(self, arm: str, q7) -> np.ndarray:
        """HexaShell's joints of an arm (all seven, or six with one locked) from the S1's seven."""
        return np.asarray(q7, float).reshape(7)[list(self.specs[arm].free)]

    def to_s1(self, arm: str, q6) -> np.ndarray:
        """The S1's seven joints from HexaShell's: a locked joint at its start angle."""
        free = list(self.specs[arm].free)
        out = self.locked[arm].copy()
        out[free] = np.asarray(q6, float).reshape(len(free))
        return out

    def flange(self, arm: str, tip_pose) -> np.ndarray:
        """The flange (HexaShell's link6 pose) of an arm whose last link stands at ``tip_pose``."""
        out = np.asarray(tip_pose, float).copy()
        out[:3, :3] = out[:3, :3] @ self.tool
        return out

    # -- the rig ---------------------------------------------------------------------------------------
    def joint_ranges(self) -> tuple:
        """Per driven joint, the range both arms can go through (the arms' own ranges intersected)."""
        out = []
        for k in self.specs[next(iter(self.specs))].free:
            lo, hi = -math.inf, math.inf
            for spec in self.specs.values():
                a, b = self.limits.get(spec.joints[k], (-math.pi, math.pi))
                lo, hi = max(lo, a), min(hi, b)
            out.append((lo, hi))
        return tuple(out)

    def rig(self, *, table_z: float, table_x: tuple, table_y: tuple, gripper: GripperModel = GRIPPER,
            step_s: float = STEP_S) -> Rig:
        """The arms as a HexaShell rig, the torso and head where ``self.q`` has them (a new URDF file each time:
        HexaShell caches chains by file)."""
        hexapatch.install()
        chains = {a: K.reduce_arm(self.joints, self.root_pose, spec, self.q) for a, spec in self.specs.items()}
        self._rigs += 1
        path = K.write_urdf(self.workdir / f"s1_arms_{self._rigs}.urdf", chains)
        free = self.specs[next(iter(self.specs))].free
        return S1Rig(name="activearena-s1", bases={a: ((0.0, 0.0, 0.0), 0.0) for a in self.specs}, urdf=path,
                   tips={a: K.flange_link(a) for a in self.specs}, joint_ranges=self.joint_ranges(),
                   grasp_reach=self.grasp_reach, tip_reach=self.tip_reach, table_z=float(table_z),
                   table_x=tuple(table_x), table_y=tuple(table_y), gripper=gripper, step_s=float(step_s),
                   arms=tuple(self.specs), roll_joint=free.index(ROLL) if ROLL in free else -1)

    # -- forward kinematics ------------------------------------------------------------------------------
    def link_pose(self, link: str, q: dict[str, float] | None = None) -> np.ndarray:
        """World pose of any link with the joints at ``q`` (this model's readings where missing)."""
        values = dict(self.q, **(q or {}))
        pose = self.root_pose.copy()
        for joint in K.path_to(self.joints, link):
            pose = pose @ K._moved(joint, float(values.get(joint.name, 0.0)))
        return pose

    def view_angles(self, q: dict[str, float] | None = None) -> tuple[float, float]:
        """(pitch, yaw) in degrees of the head camera's line of sight."""
        d = self.link_pose(self.camera_link, q)[:3, :3] @ self.view_axis
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(d[2])))))
        yaw = math.degrees(math.atan2(-float(d[0]), float(d[1])))
        return pitch, yaw

    def head_range(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return tuple(self.limits.get(n, (-math.pi, math.pi)) for n in self.head_joints)

    def solve_head(self, pitch: float | None, yaw: float | None, q: dict[str, float] | None = None,
                   iterations: int = 40) -> tuple[float, float]:
        """Head joints (yaw, pitch) whose view comes closest to ``pitch``/``yaw`` (None: as it is now), within
        the joints' ranges."""
        values = dict(self.q, **(q or {}))
        jy, jp = self.head_joints
        (ylo, yhi), (plo, phi) = self.head_range()
        now = self.view_angles(values)
        want = (now[0] if pitch is None else float(pitch), now[1] if yaw is None else float(yaw))
        x = np.array([values.get(jy, 0.0), values.get(jp, 0.0)], float)
        lo, hi = np.array([ylo, plo]), np.array([yhi, phi])

        def err(v):
            p, y = self.view_angles(dict(values, **{jy: v[0], jp: v[1]}))
            return np.array([p - want[0], (y - want[1] + 180.0) % 360.0 - 180.0])

        e = err(x)
        for _ in range(iterations):
            if np.max(np.abs(e)) < 0.01:
                break
            jac = np.zeros((2, 2))
            for k in range(2):
                dx = np.zeros(2)
                dx[k] = 1e-4
                jac[:, k] = (err(x + dx) - e) / 1e-4
            step = np.linalg.lstsq(jac, -e, rcond=None)[0]
            step = np.clip(step, -0.3, 0.3)
            trial = np.clip(x + step, lo, hi)
            e_trial = err(trial)
            if np.sum(e_trial ** 2) >= np.sum(e ** 2) - 1e-12:
                break
            x, e = trial, e_trial
        return float(x[0]), float(x[1])
