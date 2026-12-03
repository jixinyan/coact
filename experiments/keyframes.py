"""Side-by-side keyframe videos of episodes that ran without the server's recorder: each method's latest camera
snapshot (HexaShell saves one per camera after every cell) on one simulated-time axis, with what each agent was doing.

    python experiments/keyframes.py OUT.mp4 LABEL=JOB_DIR [LABEL=JOB_DIR ...] [--dt 0.5] [--speed 4]

Snapshots are taken when a cell ends, so a frame shows the world as of the last cell that moved; it is not a
continuous video. Needs OpenCV (the agent venv) and ffmpeg (for an H.264 file). Method-side tooling.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

STEP_S = 0.2
CAMS = ("head", "left_wrist", "right_wrist")
COL_W, HEAD_H, WRIST_H, BAR_H = 640, 480, 240, 150
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _records(job: Path) -> dict[str, Path]:
    """agent name -> its newest HexaShell record (a pair job has one per role)."""
    out = {}
    pair = job / "agent" / "pair.json"
    roles = list(json.loads(pair.read_text())["agents"]) if pair.exists() else [None]
    for role in roles:
        base = job / "agent" / role if role else job / "agent"
        recs = sorted((p.parent for p in base.glob("*/cells.jsonl")), key=lambda p: p.stat().st_mtime)
        if recs:
            out[role or "agent"] = recs[-1]
    return out


def _caption(code: str) -> str:
    m = re.search(r"say\((['\"])(.*?)\1", code, re.S)
    text = m.group(2) if m else next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
    return text.encode("ascii", "replace").decode()


def load(job: Path) -> dict:
    """Snapshots [(t, cam, path)], captions per agent [(t, text)], and the end (success, t)."""
    shots, captions = [], {}
    for agent, rec in _records(job).items():
        for cam in CAMS:
            start = sorted(rec.glob(f"pictures/*_start_{cam}.jpg"))
            if start:
                shots.append((0.0, cam, start[0]))
        caps = []
        for line in (rec / "cells.jsonl").read_text().splitlines():
            c = json.loads(line)
            t0, t1 = float(c.get("step_before") or 0) * STEP_S, float(c.get("step_after") or 0) * STEP_S
            caps.append((t0, _caption(c.get("code", ""))))
            for cam in CAMS:
                p = rec / "frames" / f"cell{int(c['cell']):03d}_{cam}.jpg"
                if p.exists():
                    shots.append((t1, cam, p))
        captions[agent] = caps
    res = json.loads((job / "server" / "result.json").read_text())
    end_t = res.get("success_time_s") if res.get("success") else res.get("sim_time_end")
    return {"shots": sorted(shots, key=lambda s: s[0]), "captions": captions, "success": bool(res.get("success")),
            "end": float(end_t or 0)}


def _latest(items, t):
    best = None
    for item in items:
        if item[0] <= t:
            best = item
    return best


def _text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def column(label: str, ep: dict, t: float, cache: dict) -> np.ndarray:
    col = np.zeros((HEAD_H + WRIST_H + BAR_H, COL_W, 3), np.uint8)
    t_view = min(t, ep["end"])
    for cam, (x, y, w, h) in {"head": (0, 0, COL_W, HEAD_H), "left_wrist": (0, HEAD_H, COL_W // 2, WRIST_H),
                              "right_wrist": (COL_W // 2, HEAD_H, COL_W // 2, WRIST_H)}.items():
        shot = _latest([s for s in ep["shots"] if s[1] == cam], t_view)
        if shot is None:
            continue
        if shot[2] not in cache:
            cache[shot[2]] = cv2.imread(str(shot[2]))
        col[y:y + h, x:x + w] = cv2.resize(cache[shot[2]], (w, h))
        _text(col, f"{cam} @ {shot[0]:.0f}s", (x + 6, y + 20), 0.5)
    bar_y = HEAD_H + WRIST_H
    done = t >= ep["end"]
    status = (f"SUCCESS at {ep['end']:.1f}s" if ep["success"] else f"ended at {ep['end']:.1f}s, no success") \
        if done else f"t = {t:5.1f} s"
    _text(col, f"{label}   {status}", (8, bar_y + 24), 0.7,
          (120, 255, 120) if done and ep["success"] else (255, 255, 255) if not done else (120, 120, 255), 2)
    y = bar_y + 50
    for agent, caps in ep["captions"].items():
        cap = _latest(caps, t_view)
        if cap is None:
            continue
        for i, line in enumerate(_wrap(f"{agent[:5]}: {cap[1]}", 78)[:2]):
            _text(col, line, (8, y), 0.48, (230, 230, 160))
            y += 20
        y += 6
    return col


def render(out: Path, episodes: list[tuple[str, dict]], dt: float, speed: float) -> None:
    fps = speed / dt
    t_end = max(ep["end"] for _, ep in episodes) + 3 * dt * speed
    raw = out.with_suffix(".raw.mp4")
    w = COL_W * len(episodes) + 8 * (len(episodes) - 1)
    h = HEAD_H + WRIST_H + BAR_H
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cache: dict = {}
    t = 0.0
    while t <= t_end:
        cols = [column(label, ep, t, cache) for label, ep in episodes]
        sep = np.full((h, 8, 3), 60, np.uint8)
        frame = cols[0]
        for c in cols[1:]:
            frame = np.hstack([frame, sep, c])
        writer.write(frame)
        t += dt
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", str(out)], check=True)
    raw.unlink()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("jobs", nargs="+", help="LABEL=JOB_DIR")
    ap.add_argument("--dt", type=float, default=0.5, help="simulated seconds per video frame")
    ap.add_argument("--speed", type=float, default=4.0, help="simulated seconds per video second")
    args = ap.parse_args(argv)
    episodes = []
    for item in args.jobs:
        label, _, path = item.partition("=")
        episodes.append((label, load(Path(path))))
    render(args.out, episodes, args.dt, args.speed)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
