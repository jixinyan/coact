"""A batch of ActiveArena episodes played by HexaShell: tasks x the first N seeds of a part of their seed lists,
several at once over a few GPUs, and a summary per task.

    source scripts/activearena/env.sh && $HEXASHELL_PY scripts/activearena/batch.py \\
        --name baseline-1 --runs 3 --gpus 1,6,7 --per-gpu 2 -- \\
        --set api_base=URL --set api_key_file=FILE --set model=MODEL

Tasks default to ``coact_aa.protocol.BASELINE_TASKS``, the part to ``test`` (the evaluation's first 50 seeds, whose
instructions come from the unseen templates). Each episode is ``python -m coact_aa.run --task T --seed S
--egl G --out OUT [what follows --]``; its console output goes to ``OUT/batches/NAME/logs/T_sS.log``, one JSON
line per finished episode to ``OUT/batches/NAME/episodes.jsonl``, and the summary to ``summary.json`` there.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def plan(tasks, seeds_of: dict, runs: int) -> list[tuple[str, int]]:
    """(task, seed) for the first ``runs`` seeds of each task, round by round (every task's first seed, then
    every task's second...), so the first episodes to finish cover all tasks."""
    short = [t for t in tasks if len(seeds_of[t]) < runs]
    if short:
        raise ValueError(f"fewer than {runs} seeds for {', '.join(short)}")
    return [(t, int(seeds_of[t][i])) for i in range(runs) for t in tasks]


def summarize(rows) -> dict:
    """Per task: runs, successes, rate, mean steps, how the episodes ended; overall: runs, successes, rate over
    episodes and the mean of the task rates."""
    tasks: dict[str, dict] = {}
    for row in rows:
        t = tasks.setdefault(row["task"], {"runs": 0, "success": 0, "steps": [], "ends": Counter()})
        t["runs"] += 1
        t["success"] += int(bool(row.get("success")))
        if row.get("step") is not None:
            t["steps"].append(row["step"])
        t["ends"]["error" if row.get("error") else str(row.get("end"))] += 1
    out = {}
    for name, t in tasks.items():
        out[name] = {"runs": t["runs"], "success": t["success"], "rate": t["success"] / t["runs"],
                     "mean_steps": (sum(t["steps"]) / len(t["steps"])) if t["steps"] else None,
                     "ends": dict(t["ends"])}
    runs = sum(t["runs"] for t in out.values())
    success = sum(t["success"] for t in out.values())
    return {"tasks": out, "overall": {"runs": runs, "success": success, "rate": success / runs if runs else 0.0,
                                      "task_mean_rate": (sum(t["rate"] for t in out.values()) / len(out)) if out
                                      else 0.0}}


def table(summary: dict) -> str:
    lines = [f"{'task':32s} {'success':>8s} {'rate':>5s} {'steps':>6s}  ends"]
    for name, t in summary["tasks"].items():
        steps = f"{t['mean_steps']:.0f}" if t["mean_steps"] is not None else "-"
        ends = ", ".join(f"{k} {v}" for k, v in sorted(t["ends"].items()))
        lines.append(f"{name:32s} {t['success']:>3d}/{t['runs']:<4d} {t['rate']:>5.0%} {steps:>6s}  {ends}")
    o = summary["overall"]
    lines.append(f"{'all':32s} {o['success']:>3d}/{o['runs']:<4d} {o['rate']:>5.0%}         "
                 f"(mean of the task rates {o['task_mean_rate']:.0%})")
    return "\n".join(lines)


#: method -> the module that plays one episode (HexaShell alone, or CoAct's two agents on a pair server)
METHODS = {"hexashell": "coact_aa.run", "coact": "coact_aa.run_pair"}


def episode_cmd(method: str, task: str, seed: int, gpu: str, out: Path, extra: list[str]) -> list[str]:
    """The command line of one episode. A CoAct episode gets a folder of its own (two agents and the server)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, not {method!r}")
    where = Path(out) / "coact" / f"{task}_s{seed}" if method == "coact" else Path(out)
    return [sys.executable, "-m", METHODS[method], "--task", task, "--seed", str(seed), "--egl", gpu,
            "--out", str(where), *extra]


def pair_row(summary: dict) -> dict:
    """A CoAct episode's summary line as a row of the batch: the manipulator's end, both agents' turns."""
    agents = summary.get("agents") or {}
    return {**summary, "end": (agents.get("manipulator") or {}).get("end"),
            "turns": sum(int(a.get("turns") or 0) for a in agents.values()), "step_limit":
            (agents.get("manipulator") or {}).get("step_limit")}


def run_one(task: str, seed: int, gpu: str, out: Path, logs: Path, extra: list[str], timeout_s: float,
            method: str = "hexashell") -> dict:
    cmd = episode_cmd(method, task, seed, gpu, out, extra)
    t0 = time.time()
    log = logs / f"{task}_s{seed}.log"
    with open(log, "w") as fh:
        try:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    row = {"task": task, "seed": seed, "gpu": gpu, "seconds": round(time.time() - t0, 1)}
    last = [ln for ln in log.read_text(errors="replace").splitlines() if ln.startswith("{")]
    try:
        summary = json.loads(last[-1])
        row.update(pair_row(summary) if method == "coact" else summary)
    except (IndexError, ValueError):
        row["error"] = f"no summary (exit {code}); see {log}"
    return row


def main(argv=None) -> int:
    args, extra = argparse.ArgumentParser(), None
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    sys.path.insert(0, str(ROOT))
    from coact_aa import protocol as P

    ap = argparse.ArgumentParser(prog="batch.py", description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default=",".join(P.BASELINE_TASKS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--part", default="test", choices=("test", "dev"))
    ap.add_argument("--task-config", default=P.DEFAULT_CONFIG, choices=P.CONFIGS)
    ap.add_argument("--gpus", default=os.environ.get("HEXASHELL_EGL_DEVICE", "0"))
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results" / "activearena"))
    ap.add_argument("--timeout-s", type=float, default=float(P.EPISODE_S) + 600)
    ap.add_argument("--method", default="hexashell", choices=sorted(METHODS))
    args = ap.parse_args(argv)
    extra = list(extra or [])
    if args.task_config != P.DEFAULT_CONFIG:
        extra = ["--task-config", args.task_config, *extra]

    root = os.environ["AA_ROOT"]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        P.check_task(t)
    seeds_of = {t: P.seeds(root, t, args.part, args.task_config) for t in tasks}
    jobs = plan(tasks, seeds_of, args.runs)
    out = Path(args.out)
    batch = out / "batches" / args.name
    logs = batch / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    gpus: queue.Queue = queue.Queue()
    for _ in range(args.per_gpu):
        for g in args.gpus.split(","):
            gpus.put(g.strip())
    slots = gpus.qsize()
    print(f"{len(jobs)} episodes, {slots} at a time on GPUs {args.gpus}; batch {batch}", flush=True)
    rows, lock = [], threading.Lock()

    def work(job):
        gpu = gpus.get()
        try:
            row = run_one(*job, gpu, out, logs, extra, args.timeout_s, args.method)
        finally:
            gpus.put(gpu)
        with lock:
            rows.append(row)
            with open(batch / "episodes.jsonl", "a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{len(rows)}/{len(jobs)}] {row['task']} s{row['seed']}: "
                  f"{'SUCCESS' if row.get('success') else row.get('error') or row.get('end')} "
                  f"step {row.get('step')} turns {row.get('turns')} ({row['seconds']:.0f} s)", flush=True)

    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(work, jobs))
    summary = summarize(rows)
    summary.update(name=args.name, method=args.method, part=args.part, task_config=args.task_config, runs_per_task=args.runs,
                   extra=extra, episodes=rows)
    (batch / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(table(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
