"""The S1 gripper as ActiveArena simulates it, measured (``scripts/activearena/gripper_probe.py``, 2026-11-23).

Each hand has two fingers on a four-bar linkage: per side three revolute joints (``astribot_gripper_<arm>_joint_
L1, L2, L11`` and ``R1, R2, R11``); only the fingertip links (``Link_L11``, ``Link_R11``) collide.  ActiveArena drives
the six joints one by one toward the same target (RoboTwin's command 0 closed .. 1 open, read back from joint
L1), not as a closed linkage, and two things follow:

- Without load the pads stay parallel and the opening follows the command, not in proportion: 10 cm open,
  4.0 cm at 0.365, 0 closed (:data:`CALIBRATION`).
- On an object the fingertip joints run on to the target while L1 stays blocked: the pads tilt into a wedge,
  and L1 no longer tells the opening.  A 5.8 cm can held with the command at 0 read 0.35 on L1 (4 cm on the
  table above) with the pads 6.3 cm apart, and the wedge pressed it out of the hand on the lift; with the
  target 0.2-0.35 below the blocked L1 the pads stayed parallel and the can came up.

So the episode side reads the opening between the pads themselves (:func:`pad_gap`, from the fingertip links'
collision shapes), as a fraction of the full opening (:func:`fraction_of`); its commands are openings of the
same kind, turned into the simulator's command through the measured curve (:func:`command_for`); and a
closing target is kept :data:`SQUEEZE` inside the fingers' joint L1 (:func:`limit_close`), as ActiveArena's own
expert closes on a can (``gripper_pos=0.2``) - only once the pads are on something, so a close through the
air goes at full speed (an empty close: 6 steps, against 12 held back all the way; a close on the can: 5).
"""

from __future__ import annotations

import numpy as np

#: metres between the pads, fully open
OPEN_GAP_M = 0.10
#: (joint L1 reading as RoboTwin's command reads it, metres between the pads), without load
CALIBRATION = ((0.0, 0.0), (0.025, 0.0031), (0.065, 0.0072), (0.166, 0.0181), (0.266, 0.029), (0.365, 0.0398),
               (0.464, 0.0505), (0.563, 0.0608), (0.662, 0.0707), (0.76, 0.080), (0.855, 0.0884), (0.94, 0.0954),
               (1.0, 0.100))
#: how far (in command units) a closing target may run ahead of the fingers' joint L1 once the pads are on
#: something; and how much wider than L1 alone leaves them (fraction of the full opening) the pads are then
SQUEEZE = 0.2
CONTACT = 0.015
#: the pads along the hand (metres beyond the wrist point), and the slices the opening is measured in
PAD_X = (0.185, 0.245)
SLICE_M = 0.01
#: tip link frame -> hand frame: x = the link's -y (toward the fingertips), y = the link's x (the fingers close
#: along it), z = x cross y
TOOL = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

_JOINT = np.array([c for c, _ in CALIBRATION])
_OPENING = np.array([g for _, g in CALIBRATION]) / OPEN_GAP_M


def fraction_of(gap_m: float) -> float:
    """An opening in metres as the reading the episode side sees (0 closed .. 1 fully open)."""
    return float(min(max(gap_m / OPEN_GAP_M, 0.0), 1.0))


def opening_at(command: float) -> float:
    """The opening (fraction) the fingers come to for the simulator's command, without load."""
    return float(np.interp(command, _JOINT, _OPENING))


def command_for(fraction: float) -> float:
    """The simulator's command for an opening (fraction), without load."""
    return float(np.interp(min(max(fraction, 0.0), 1.0), _OPENING, _JOINT))


def limit_close(command: float, joint: float, opening: float) -> float:
    """The command for fingers at joint L1 ``joint`` (command units) with the pads ``opening`` apart (fraction):
    on something (the pads :data:`CONTACT` wider than L1 alone leaves them), a close is kept within
    :data:`SQUEEZE` of L1; otherwise the command goes as it is."""
    if opening - opening_at(joint) <= CONTACT:
        return float(command)
    return float(max(command, joint - SQUEEZE, 0.0))


def hand_points(points, tip_pose) -> np.ndarray:
    """World points in the hand's frame: from the wrist point (the tip link's origin), x toward the fingertips,
    y along the line the fingers close on."""
    tip = np.asarray(tip_pose, float)
    frame = tip[:3, :3] @ TOOL
    return (np.asarray(points, float) - tip[:3, 3]) @ frame


def pad_gap(a, b, pad_x=PAD_X, slice_m=SLICE_M) -> float | None:
    """The narrowest opening between two fingers' points (hand frame), slice by slice along the pads; None when
    no slice holds both."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = (a, b) if a[:, 1].mean() <= b[:, 1].mean() else (b, a)
    gaps = []
    for x in np.arange(pad_x[0], pad_x[1] + 1e-9, slice_m):
        near_lo = lo[np.abs(lo[:, 0] - x) <= slice_m / 2]
        near_hi = hi[np.abs(hi[:, 0] - x) <= slice_m / 2]
        if len(near_lo) and len(near_hi):
            gaps.append(float(near_hi[:, 1].min() - near_lo[:, 1].max()))
    return min(gaps) if gaps else None
