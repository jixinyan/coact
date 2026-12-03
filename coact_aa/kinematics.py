"""An S1 arm as the chain HexaShell's motion code drives: six revolute joints from a fixed base to a flange.

HexaShell (``hexashell.motion``) plans for arms of six revolute joints, read from a URDF by
:func:`hexashell.motion.chain._revolute_chain`: the base link stands where the rig puts it, the flange
is the last joint's child, the grasp point lies ``grasp_reach`` along the flange's x axis and the fingers
close along its y axis.  The S1 has seven joints per arm on a torso that turns and tilts.  Its arm is
made into such a chain for one episode (or until the torso moves):

- the joints between the robot's root and the arm (the torso's), and the arm joints that are not
  driven (one of the seven), keep the angles they have and fold into the next driven joint's origin;
- the first driven joint's origin then holds the whole way from the world to it, so the rig's base is
  the world frame (position 0, heading 0);
- a fixed turn ``tool`` from the arm's last link to HexaShell's flange convention folds into the last
  joint (its origin turns by ``tool`` and its axis by the inverse), so the flange is that link's frame
  turned by ``tool``.

:func:`write_urdf` writes both arms' chains to a URDF of joints only that
:func:`hexashell.motion.chain.read_urdf_joints` reads back unchanged.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hexashell.motion.chain import Joint, _turn


@dataclass(frozen=True, eq=False)
class ArmSpec:
    """One arm: its joints in the action's order, which of them HexaShell drives, the link after the last
    one (whose pose the simulator reports) and the turn from that link to the flange."""

    arm: str
    joints: tuple[str, ...]
    free: tuple[int, ...]
    tip: str
    tool: np.ndarray  # 3x3: tip link frame -> flange frame (x: wrist -> fingertips, y: the fingers close)

    @property
    def free_names(self) -> tuple[str, ...]:
        return tuple(self.joints[i] for i in self.free)

    @property
    def locked(self) -> tuple[int, ...]:
        return tuple(i for i in range(len(self.joints)) if i not in self.free)


def flange_link(arm: str) -> str:
    """The flange's link name in the written URDF."""
    return f"{arm}_hexashell_flange"


def base_link(arm: str) -> str:
    return f"{arm}_hexashell_base"


def _moved(joint: Joint, angle: float) -> np.ndarray:
    """The joint's transform from its parent link to its child link at ``angle`` (or travel)."""
    if joint.kind in ("revolute", "continuous"):
        return joint.origin @ _turn(joint.axis, angle)
    if joint.kind == "prismatic":
        shift = np.eye(4)
        shift[:3, 3] = joint.axis * angle
        return joint.origin @ shift
    return joint.origin


def path_to(joints: dict[str, Joint], link: str) -> list[Joint]:
    """The joints from the URDF's root to ``link``, root first."""
    out = []
    while link in joints:
        joint = joints[link]
        out.append(joint)
        link = joint.parent
    out.reverse()
    return out


def reduce_arm(joints: dict[str, Joint], root_pose: np.ndarray, spec: ArmSpec, q: dict[str, float]) -> list[Joint]:
    """The arm's driven joints as a chain from the world frame (``root_pose``: the URDF root's world pose),
    every other joint on the way at its angle in ``q`` (0 when missing).  The flange is ``spec.tip``'s frame
    turned by ``spec.tool``; ``spec.tip`` must be the child of the last driven joint."""
    free = set(spec.free_names)
    walk = path_to(joints, spec.tip)
    names = [j.name for j in walk]
    missing = free - set(names)
    if missing:
        raise ValueError(f"{spec.arm}: joints {sorted(missing)} are not on the way to {spec.tip}")
    if walk[-1].name != spec.free_names[-1]:
        raise ValueError(f"{spec.arm}: {spec.tip} must be the child of the last driven joint "
                         f"({spec.free_names[-1]}), not of {walk[-1].name}")
    acc = np.asarray(root_pose, float)
    out: list[Joint] = []
    for joint in walk:
        if joint.name in free:
            out.append(Joint(name=joint.name, parent=out[-1].child if out else base_link(spec.arm),
                             child=joint.child, kind="revolute", origin=acc @ joint.origin, axis=joint.axis.copy()))
            acc = np.eye(4)
        else:
            acc = acc @ _moved(joint, float(q.get(joint.name, 0.0)))
    tool = np.asarray(spec.tool, float)
    last = out[-1]
    turned = np.eye(4)
    turned[:3, :3] = tool
    out[-1] = Joint(name=last.name, parent=last.parent, child=flange_link(spec.arm), kind="revolute",
                    origin=last.origin @ turned, axis=tool.T @ last.axis)
    return out


def rpy_of(rot: np.ndarray) -> tuple[float, float, float]:
    """URDF roll, pitch, yaw of a rotation (``rot = Rz(yaw) Ry(pitch) Rx(roll)``)."""
    r = np.asarray(rot, float)
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    if abs(r[2, 0]) < 1.0 - 1e-12:
        return math.atan2(r[2, 1], r[2, 2]), pitch, math.atan2(r[1, 0], r[0, 0])
    return 0.0, pitch, math.atan2(-r[0, 1], r[1, 1])  # gimbal lock: all the turn in yaw


def _num(v: float) -> str:
    return repr(float(v))


def write_urdf(path: str | Path, chains: dict[str, list[Joint]]) -> Path:
    """Both arms' chains (:func:`reduce_arm`) as a URDF of links and joints only."""
    robot = ET.Element("robot", name="s1_hexashell_arms")
    for arm, chain in chains.items():
        ET.SubElement(robot, "link", name=base_link(arm))
        for joint in chain:
            ET.SubElement(robot, "link", name=joint.child)
    for arm, chain in chains.items():
        for joint in chain:
            el = ET.SubElement(robot, "joint", name=joint.name, type="revolute")
            ET.SubElement(el, "parent", link=joint.parent)
            ET.SubElement(el, "child", link=joint.child)
            ET.SubElement(el, "origin", xyz=" ".join(_num(v) for v in joint.origin[:3, 3]),
                          rpy=" ".join(_num(v) for v in rpy_of(joint.origin[:3, :3])))
            ET.SubElement(el, "axis", xyz=" ".join(_num(v) for v in joint.axis))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    return path


def urdf_limits(path: str | Path) -> dict[str, tuple[float, float]]:
    """Joint name -> (lower, upper) of every joint with a ``<limit>`` that moves."""
    out = {}
    for el in ET.parse(path).getroot().findall("joint"):
        limit = el.find("limit")
        if el.get("type") in ("fixed", "floating", "planar") or limit is None:
            continue
        if limit.get("lower") is None or limit.get("upper") is None:
            continue
        out[el.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return out
