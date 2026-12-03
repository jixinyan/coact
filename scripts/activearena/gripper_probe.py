"""The S1 gripper measured in the simulator (ActiveArena's Python, one GPU), for :mod:`coact_aa.rig`'s gripper model:

    source scripts/activearena/env.sh && HEXA_EGL_DEVICE=7 \\
        $AA_PY scripts/activearena/gripper_probe.py check_cola_date 100050 renders/aa-gripper

Opens the episode and, with the arms held still, commands the right gripper from open to closed.  At each
command it reads the gripper (0 closed .. 1 open, as the adapter reads it) and measures the fingers from their
collision shapes in the hand's frame (x toward the fingertips from the wrist point, y the line the fingers
close along): per 1 cm slice along x the gap between the two fingers, and how far the fingertips reach.  Also
prints the gripper joints' drive, the fingers' and the task object's friction and mass, and the object's
radius by height.  Writes everything to probe.json under the output folder.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, os.environ.get("HEXASHELL_ROOT") or str(Path(__file__).resolve().parents[2] / "third_party" / "hexashell"))

import numpy as np  # noqa: E402

from coact_aa import gripper as G  # noqa: E402
from coact_aa import protocol as P  # noqa: E402
from coact_aa import rig as R  # noqa: E402
from coact_aa import server as S  # noqa: E402

ARM = "right"
COMMANDS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
SLICES = np.round(np.arange(0.14, 0.30, 0.01), 3)


def shape_points(shape) -> np.ndarray:
    """A collision shape's corner points in its link's frame."""
    local = shape.get_local_pose().to_transformation_matrix()
    if hasattr(shape, "get_vertices"):
        v = np.asarray(shape.get_vertices(), float) * np.asarray(shape.get_scale(), float).reshape(1, 3)
    elif hasattr(shape, "get_half_size"):
        h = np.asarray(shape.get_half_size(), float)
        v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
    elif hasattr(shape, "get_radius"):
        r = float(shape.get_radius())
        half = float(shape.get_half_length()) if hasattr(shape, "get_half_length") else 0.0
        v = np.array([[sx * (half + r), sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    else:
        return np.zeros((0, 3))
    return (local[:3, :3] @ v.T).T + local[:3, 3]


def world_points(component) -> np.ndarray:
    pose = component.get_pose().to_transformation_matrix() if hasattr(component, "get_pose") else np.eye(4)
    pts = [shape_points(s) for s in component.get_collision_shapes()]
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    return (pose[:3, :3] @ pts.T).T + pose[:3, 3]


def materials(component) -> list:
    out = []
    for s in component.get_collision_shapes():
        m = s.get_physical_material()
        out.append({"shape": type(s).__name__, "static": float(m.static_friction),
                    "dynamic": float(m.dynamic_friction), "restitution": float(m.restitution)})
    return out


def fingers(sim) -> dict:
    """The gripper's finger links by side (L, R)."""
    prefix = f"astribot_gripper_{ARM}_Link_"
    out = {"L": [], "R": []}
    for name, link in sim.links.items():
        if name.startswith(prefix):
            out[name[len(prefix)]].append((name, link))
    return out


def measure(sim) -> dict:
    tip = sim.tips[ARM].get_pose().to_transformation_matrix()
    frame = tip[:3, :3] @ R.TOOL
    sides = {}
    for side, links in fingers(sim).items():
        pts = np.concatenate([world_points(link) for _, link in links])
        sides[side] = (frame.T @ (pts - tip[:3, 3]).T).T
    lo_side, hi_side = sorted(sides, key=lambda s: float(np.mean(sides[s][:, 1])))
    rows = []
    for x in SLICES:
        a = sides[lo_side][np.abs(sides[lo_side][:, 0] - x) <= 0.005]
        b = sides[hi_side][np.abs(sides[hi_side][:, 0] - x) <= 0.005]
        if len(a) and len(b):
            rows.append({"x": float(x), "gap": round(float(np.min(b[:, 1]) - np.max(a[:, 1])), 4)})
    return {"slices": rows, "tip_x": round(float(max(np.max(s[:, 0]) for s in sides.values())), 4),
            "min_gap": min((r["gap"] for r in rows), default=None)}


def pad_gap(sim) -> float:
    rows = [r for r in measure(sim)["slices"] if 0.185 <= r["x"] <= 0.235]
    return min(r["gap"] for r in rows) if rows else float("nan")


def can_pose(env):
    can = getattr(env, "can", None)
    entity = can.actor if hasattr(can, "actor") else can
    return np.round(np.asarray(entity.get_pose().p, float), 4).tolist()


def replay(task: str, seed: int, states: str, last: int, close: float = 0.0) -> None:
    """The right arm's joints of an episode (states.jsonl) sent again as targets, the gripper open until its
    reading first fell, then the opening ``close`` (wire units: the server converts it); per step the reading,
    joint L1, the pads' gap, the finger joints, the can."""
    states = str(Path(states).resolve())  # before prepare() moves into ActiveArena's folder
    S.prepare()
    server = S.Server()
    server.handle("open", {"task": task, "seed": seed})
    sim = server.sim
    rows = [json.loads(line) for line in open(states)]
    closing = False
    names = [j.get_name() for j in sim.entity.get_active_joints()]
    fingers_q = [i for i, n in enumerate(names) if n.startswith(f"astribot_gripper_{ARM}_joint")]
    for row in rows[1:last + 1]:
        closing = closing or row[ARM]["gripper"] < 0.95
        a = P.pack_action(left=row["left"]["joints"], left_grip=1.0, right=row["right"]["joints"],
                          right_grip=close if closing else 1.0, head=row["head"], torso=row["torso"][0])
        server.handle("act", {"action": a})
        q = sim._q()
        print(f"step {row['step']:3d} opening asked {close if closing else 1.0:.2f} reading {sim.gripper_reading(ARM):.3f} "
              f"joint L1 {sim.finger_joint(ARM):.3f} (episode {row[ARM]['gripper']:.3f}) pad gap {pad_gap(sim) * 100:5.1f} cm  can {can_pose(sim.env)}  "
              f"fingers " + " ".join(f"{names[i][-3:]}={q[i]:+.2f}" for i in fingers_q), flush=True)
    server.handle("close", {})


def main(task: str, seed: int, out: str) -> None:
    out_dir = Path(out).resolve()
    S.prepare()
    out_dir.mkdir(parents=True, exist_ok=True)
    server = S.Server()
    server.handle("open", {"task": task, "seed": seed})
    sim = server.sim
    env = sim.env
    report = {"task": task, "seed": seed, "drive": {}, "finger_friction": {}, "sweep": []}

    for joint in sim.entity.get_active_joints():
        if joint.get_name().startswith(f"astribot_gripper_{ARM}"):
            report["drive"][joint.get_name()] = {k: float(getattr(joint, k)) for k in ("stiffness", "damping",
                                                                                      "force_limit")
                                                 if hasattr(joint, k)}
    for side, links in fingers(sim).items():
        for name, link in links:
            report["finger_friction"][name] = materials(link)

    can = getattr(env, "can", None)
    if can is not None:
        entity = can.actor if hasattr(can, "actor") else can
        body = [c for c in entity.get_components() if hasattr(c, "get_collision_shapes")][0]
        pts = world_points(body)
        center = pts.mean(axis=0)
        z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
        profile = []
        for z in np.linspace(z0, z1, 9):
            near = pts[np.abs(pts[:, 2] - z) <= (z1 - z0) / 16]
            if len(near):
                profile.append({"z": round(float(z), 4),
                                "radius": round(float(np.max(np.hypot(near[:, 0] - center[0], near[:, 1] - center[1]))), 4)})
        report["object"] = {"center_xy": [round(float(v), 4) for v in center[:2]],
                            "mass": float(body.get_mass()) if hasattr(body, "get_mass") else None,
                            "friction": materials(body), "z": [round(z0, 4), round(z1, 4)],
                            "radius_by_height": profile}

    def hold(grip: float):
        p = sim.proprio()
        return P.pack_action(left=p["left"]["joints"], left_grip=p["left"]["gripper"], right=p["right"]["joints"],
                             right_grip=G.opening_at(grip), head=p["head"], torso=float(p["torso"][0]))

    for command in COMMANDS:
        readings = []
        for _ in range(12 if command == 0.0 else 6):
            server.handle("act", {"action": hold(command)})
            readings.append(round(sim.finger_joint(ARM), 4))
            if command > 0.0 and len(readings) >= 2 and abs(readings[-1] - readings[-2]) < 1e-3:
                break
        index = sim.fingers[ARM][0]
        row = {"command": command, "reading": readings[-1], "readings": readings,
               "joint": round(float(sim._q()[index]), 4), **measure(sim)}
        report["sweep"].append(row)
        print(f"cmd {command:.1f} reading {row['reading']:.3f} joint {row['joint']:+.3f} min gap {row['min_gap']} "
              f"tip x {row['tip_x']}  " + " ".join(f"{r['x']:.2f}:{r['gap'] * 100:.1f}" for r in row["slices"]),
              flush=True)
    print("object", json.dumps({k: v for k, v in report.get("object", {}).items() if k != "friction"}), flush=True)
    print("closed readings", report["sweep"][-1]["readings"], flush=True)
    (out_dir / "probe.json").write_text(json.dumps(report, indent=1))
    server.handle("close", {})


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[4] == "--replay":
        replay(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[5]), float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
    else:
        main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    sys.stdout.flush()
    import os

    os._exit(0)
