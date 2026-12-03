"""Smoke test of the ActiveArena server in-process (ActiveArena's Python, one GPU), no HexaShell episode:

    source scripts/activearena/env.sh && HEXA_EGL_DEVICE=7 \\
        $AA_PY scripts/activearena/smoke_server.py check_cola_date 100050 renders/aa-smoke

Opens the episode, prints its facts, holds still for two steps, turns the head yaw and pitch one step each,
renders every camera with depth after each, and writes the colour pictures (PNG) and a JSON of the readings
under the output folder.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, os.environ.get("HEXASHELL_ROOT") or str(Path(__file__).resolve().parents[2] / "third_party" / "hexashell"))

import numpy as np  # noqa: E402

from coact_aa import protocol as P  # noqa: E402
from coact_aa import server as S  # noqa: E402


def plain(value):
    if isinstance(value, np.ndarray):
        return np.round(value, 5).tolist()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main(task: str, seed: int, out: str) -> None:
    out_dir = Path(out).resolve()
    S.prepare()  # chdir to ActiveArena
    out_dir.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    server = S.Server()
    t0 = time.time()
    opened = server.handle("open", {"task": task, "seed": seed})
    facts, start = opened["facts"], opened["start"]
    print("open", round(time.time() - t0, 1), "s:", json.dumps(plain({k: v for k, v in facts.items()
                                                                       if k != "joint_limits"}), indent=1))
    print("status", server.status())
    log = {"facts": plain(facts), "steps": []}

    def hold(head=None):
        p = server.sim.proprio()
        return P.pack_action(left=p["left"]["joints"], left_grip=p["left"]["gripper"], right=p["right"]["joints"],
                             right_grip=p["right"]["gripper"], head=p["head"] if head is None else head,
                             torso=float(p["torso"][0]))

    def shoot(tag: str) -> None:
        obs = server.handle("observe", {"cams": None, "depth": True, "robot_mask": True})["obs"]
        for cam, image in obs["images"].items():
            imageio.imwrite(out_dir / f"{tag}_{cam}.png", image)
            d = obs["depth"][cam]
            print(f"  {tag} {cam}: {image.shape} depth {float(np.nanmin(d)):.3f}..{float(np.nanmax(d)):.3f} "
                  f"robot px {int(obs['robot'][cam].sum())} render {obs['render_s']} s")
        p = server.sim.proprio()
        log["steps"].append({"tag": tag, "status": server.status(), "proprio": plain(p),
                             "cameras": plain(obs["cameras"])})

    shoot("start")
    for i in range(2):
        t1 = time.time()
        server.handle("act", {"action": hold()})
        print(f"hold {i + 1}: {time.time() - t1:.2f} s", server.status())
    head0 = np.asarray(server.sim.proprio()["head"], float)
    for tag, head in (("yaw+0.6", head0 + [0.6, 0.0]), ("pitch-0.4", head0 + [0.6, -0.4])):
        t1 = time.time()
        server.handle("act", {"action": hold(head)})
        got = server.sim.proprio()["head"]
        print(f"head {tag}: asked {np.round(head, 3)} got {np.round(got, 3)} in {time.time() - t1:.2f} s",
              server.status())
        shoot(tag)
    links = server.handle("links", {"names": ["camera_head", *P.ARM_TIPS.values()]})["poses"]
    log["links"] = plain(links)
    (out_dir / "smoke.json").write_text(json.dumps(log, indent=1))
    server.handle("close", {})
    print("done in", round(time.time() - t0, 1), "s ->", out_dir)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "renders/aa-smoke")
    os._exit(0)
