"""HexaShell's arm chain and inverse kinematics for arms of seven revolute joints, patched in at launch.

HexaShell (``third_party/hexashell``, read-only) plans for six-joint arms: the chain reader insists on six
revolute joints, the Jacobian is 6x6, the Levenberg-Marquardt step adds ``eye(6)``, the random seeds and the
travel weights have six entries and the table check names six links.  The S1's arm has seven joints, and with
one of them locked its hand can hardly point down (on a grid 8 cm above the table: 7 points reached with joint
3 locked, 39 with all seven).  :func:`install` replaces those six places with versions that take any number of
joints and give exactly the same results for six (``tests/aa/test_hexapatch.py`` checks that against
HexaShell's own):

- ``hexashell.motion.chain._revolute_chain``: the revolute joints up to the tip, six or seven;
- ``hexashell.motion.chain.ArmChain.jacobian``: 6 x n;
- ``hexashell.motion.ik.refine``: ``eye(n)``;
- ``hexashell.motion.ik.seeds_for``: n-joint perturbations; the half turn of the joint the rig names as the
  hand's roll (``roll_joint``; HexaShell's arms: the last);
- ``hexashell.motion.ik.travel``: weights for seven joints;
- ``hexashell.motion.ik.clearance_problems``: link names for seven joints.

Everything else in HexaShell's motion code already works for any number of joints (it reaches these through
the modules, so the patched versions are the ones used).  Install before the first chain is made.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from hexashell.motion import chain as C
from hexashell.motion import ik

#: HexaShell's own functions, as they were before the first install
ORIGINAL: dict = {}
#: travel weights of a seven-joint arm: shoulder (2), upper arm turn and elbow (1.5), forearm turn and wrist (1),
#: the last wrist joint (0.5), as HexaShell weighs its six
TRAVEL_WEIGHTS_7 = np.array([2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 0.5])
LINK_NAMES = {6: ("shoulder", "upper arm", "elbow", "forearm", "wrist", "flange"),
              7: ("shoulder", "upper arm", "upper arm", "elbow", "forearm", "wrist", "flange")}


def _revolute_chain(tip: str = "link6", path=C.URDF_PATH) -> list:
    joints = C._all_joints(path)
    chain = []
    link = tip
    while link in joints:
        joint = joints[link]
        if joint.kind not in ("revolute", "continuous"):
            break
        chain.append(joint)
        link = joint.parent
    chain.reverse()
    if len(chain) not in (6, 7):
        raise RuntimeError(f"expected 6 or 7 revolute joints up to {tip} in {path.name}, found {len(chain)}")
    return chain


def jacobian(self, q, reach: float | None = None):
    """(6 x n world Jacobian of the point ``reach`` along the flange's x axis, that point's pose)."""
    reach = self.rig.grasp_reach if reach is None else reach
    frames = self.frames(q)
    tip = C.slide(frames[-1], reach)
    p = tip[:3, 3]
    jac = np.zeros((6, len(self.joints)))
    for i, (joint, frame) in enumerate(zip(self.joints, frames)):
        a = frame[:3, :3] @ joint.axis
        o = frame[:3, 3]
        jac[:3, i] = np.cross(a, p - o)
        jac[3:, i] = a
    return jac, tip


def refine(chain, target, q0, *, reach: float | None = None, iterations: int = 160):
    """HexaShell's Levenberg-Marquardt step (``hexashell.motion.ik.refine``) for any number of joints."""
    scale = np.array([1.0, 1.0, 1.0, ik.ROT_LENGTH, ik.ROT_LENGTH, ik.ROT_LENGTH])
    q = chain.clip(q0)
    n = len(q)
    jac, pose = chain.jacobian(q, reach)
    err = ik.pose_error(target, pose)
    cost = float(np.sum((scale * err) ** 2))
    damping = 1e-3
    for _ in range(iterations):
        if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < math.radians(0.05):
            break
        jw = jac * scale[:, None]
        ew = err * scale
        h = jw.T @ jw
        g = jw.T @ ew
        step = np.linalg.solve(h + damping * (np.diag(np.diag(h)) + 1e-9 * np.eye(n)), g)
        big = float(np.max(np.abs(step)))
        if big > 0.4:
            step *= 0.4 / big
        trial = chain.clip(q + step)
        trial_jac, trial_pose = chain.jacobian(trial, reach)
        trial_err = ik.pose_error(target, trial_pose)
        trial_cost = float(np.sum((scale * trial_err) ** 2))
        if trial_cost < cost:
            q, jac, err, cost = trial, trial_jac, trial_err, trial_cost
            damping = max(damping / 4.0, 1e-7)
        else:
            damping = min(damping * 6.0, 1e4)
            if damping >= 1e4:
                break
    return ik.Solution(q=q, pos_err=float(np.linalg.norm(err[:3])), rot_err=float(np.linalg.norm(err[3:])),
                       problems=ik.clearance_problems(chain, q))


def seeds_for(chain, current, extra=(), count: int = 6) -> list:
    current = np.asarray(current, float)
    out = [current.copy()]
    roll = getattr(chain.rig, "roll_joint", len(current) - 1)
    for turn in (math.pi, -math.pi):
        q = current.copy()
        q[roll] += turn
        if chain.within_range(q):
            out.append(q)
    out.extend(np.asarray(q, float) for q in extra)
    rng = np.random.default_rng(7)
    for _ in range(count):
        out.append(chain.clip(current + rng.normal(0.0, 0.7, len(current))))
    return out


def travel(q_from, q_to) -> float:
    a, b = np.asarray(q_from, float), np.asarray(q_to, float)
    weights = ik.TRAVEL_WEIGHTS if len(a) == 6 else TRAVEL_WEIGHTS_7 if len(a) == 7 else np.ones(len(a))
    return float(np.sum(weights * np.abs(b - a)))


def clearance_problems(chain, q) -> list[str]:
    rig = chain.rig
    frames = chain.frames(q)
    problems = []
    names = LINK_NAMES.get(len(frames), LINK_NAMES[6])
    for name, frame in list(zip(names, frames))[1:]:
        if ik._over_table(frame[:3, 3], rig) and frame[2, 3] < rig.table_z + ik.JOINT_CLEARANCE:
            problems.append(f"{name} below the table top")
    tip = C.slide(frames[-1], rig.tip_reach)[:3, 3]
    if ik._over_table(tip, rig) and tip[2] < rig.table_z + ik.TIP_CLEARANCE:
        problems.append("fingertips into the table")
    return problems


PATCHES = ((C, "_revolute_chain", _revolute_chain), (C.ArmChain, "jacobian", jacobian), (ik, "refine", refine),
           (ik, "seeds_for", seeds_for), (ik, "travel", travel), (ik, "clearance_problems", clearance_problems))


def install() -> None:
    """Patch HexaShell's motion code (once; later calls do nothing)."""
    for owner, name, ours in PATCHES:
        current = getattr(owner, name)
        if current is ours:
            continue
        ORIGINAL.setdefault(name, current)
        setattr(owner, name, ours)


def with_ranges(rig, ranges):
    """The same rig with other joint ranges (one per joint)."""
    return dataclasses.replace(rig, joint_ranges=tuple(tuple(r) for r in ranges))
