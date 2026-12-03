"""Geometry of CoAct: where an arm's motion takes it and how close it comes to the other arm, on HexaShell's own
arm model (``motion.chain``, ``motion.ik``).

``driver`` is HexaShell's motion Driver (or anything with its ``rig``, ``chains`` and ``now.arms[arm].joints``):
the same rig and chain frames ``Driver.goto`` plans with.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: arm centre lines closer than this conflict (HexaShell's arm_gap: 6-8 cm apart already touch)
ARM_GAP_M = 0.12
#: angles within this many degrees of the current ones keep the current orientation exactly (Driver.goto)
SAME_DEG = 1.0


def _wrap(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def target_configs(driver, arm: str, xyz=None, pitch=None, yaw=None, roll=None, samples: int = 8, *,
                   by=None) -> list[np.ndarray] | None:
    """Joint configurations from the arm's current joints to the IK solution of the target, sampled linearly
    (``samples`` of them, both ends included); None if the target is out of reach. Angles left out keep the
    ones the arm was last asked for (else those of its current pose), as ``Driver.goto`` does."""
    from hexashell.geometry import homogeneous
    from hexashell.motion import ik
    from hexashell.motion.driver import display_angles
    from hexashell.motion.pose import rotation_of

    chain = driver.chains[arm]
    q_now = np.asarray(driver.now.arms[arm].joints, float)[:6]
    pose_now = chain.grasp_pose(q_now)
    asked = (getattr(driver, "asked", None) or {}).get(arm)
    cur = asked if asked is not None else display_angles(pose_now[:3, :3])
    point = pose_now[:3, 3].copy() if xyz is None else np.asarray(xyz, float).reshape(3)
    if by is not None:
        point = point + np.asarray(by, float).reshape(3)
    want = (cur[0] if pitch is None else float(pitch), cur[1] if yaw is None else float(yaw),
            cur[2] if roll is None else float(roll))
    if all(abs(_wrap(a - b)) <= SAME_DEG for a, b in zip(want, cur)):
        rot = pose_now[:3, :3]
    else:
        rot = rotation_of(*want)
    best, _ = ik.solve(chain, homogeneous(rot, point), q_now)
    if not best.reached:
        return None
    n = max(2, int(samples))
    return [q_now + (best.q - q_now) * (k / (n - 1)) for k in range(n)]


def arm_points(driver, arm: str, q) -> np.ndarray:
    from hexashell.motion.chain import link_points

    return link_points(driver.chains[arm], np.asarray(q, float)[:6])


def conflict(driver, arm: str, configs: Sequence, other_arm: str, other_configs: Sequence,
             gap: float = ARM_GAP_M) -> str | None:
    """The closest the two arms come over the paired samples (the shorter list held at its last
    configuration); a sentence naming the gap when it is below ``gap``."""
    from hexashell.motion.chain import arm_gap

    if not configs or not other_configs:
        return None
    n = max(len(configs), len(other_configs))
    least, at = float("inf"), 0
    for i in range(n):
        q = configs[min(i, len(configs) - 1)]
        q_other = other_configs[min(i, len(other_configs) - 1)]
        d = arm_gap(arm_points(driver, arm, q), arm_points(driver, other_arm, q_other))
        if d < least:
            least, at = d, i
    if least >= gap:
        return None
    share = at / max(1, n - 1)
    return (f"the {arm} arm would come {least * 100:.0f} cm from the {other_arm} arm "
            f"({share:.0%} of the way; at least {gap * 100:.0f} cm is needed)")
