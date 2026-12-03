"""One ActiveArena episode played by HexaShell: ``python -m coact_aa.run --task check_cola_date --seed 100050``.

As ``python -m hexashell.benches.run`` for the benchmarks HexaShell knows: agent settings from the benchmark's
limits (:data:`.protocol.REPLIES` replies, :data:`.protocol.EPISODE_S` s), then ``--config`` (HexaShell's
``config/benches.yml`` format), then ``HEXASHELL_<NAME>`` environment variables, then ``--set name=value``.
Machine settings: ``--python``, ActiveArena's Python (default ``$AA_PY``); ``--env-file``, ``export`` lines the
server needs; ``--egl``, the GPU that renders (``$HEXASHELL_EGL_DEVICE``); ``--sim-socket``, a warm server
(``python -m coact_aa.daemon``).  ``--task-config``: ``info_gathering_demo`` (ActiveArena's ID setting, the
default) or ``info_gathering_randomized`` (OOD).  ``--seed``: one of the task's list seeds (the first 50 are
the evaluation's, the other 50 are for development).  The record goes under ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from . import protocol as P
from .launch import HEXASHELL_ROOT, ROOT, use_kernel, use_worker_root


def settings_for(task: str, config: str | None, sets: list[str]):
    from hexashell.benches.run import load_config
    from hexashell.runtime.episode import Settings

    P.check_task(task)
    cfg = {"max_turns": P.REPLIES, "budget_s": P.EPISODE_S, "ladder": False, "depth": True,
           **load_config(config)}
    settings = Settings.from_config(cfg)
    names = {f.name for f in fields(Settings)}
    for item in sets:
        name, sep, value = item.partition("=")
        if not sep or name not in names:
            raise SystemExit(f"--set {item!r}: NAME=VALUE with NAME one of {', '.join(sorted(names))}")
        kind = type(getattr(settings, name))
        if kind is bool:
            setattr(settings, name, value.strip().lower() in ("1", "true", "yes", "on"))
        else:
            setattr(settings, name, kind(value))
    return settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coact_aa.run", description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True, choices=P.tasks())
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--task-config", default=P.DEFAULT_CONFIG, choices=P.CONFIGS)
    ap.add_argument("--no-wrist", action="store_true", help="without the wrist cameras")
    ap.add_argument("--out", default=str(ROOT / "results" / "activearena"))
    ap.add_argument("--config", default=str(HEXASHELL_ROOT / "config" / "benches.yml"))
    ap.add_argument("--python", default=None, help="ActiveArena's Python (default $AA_PY)")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--egl", default=None, help="GPU index for rendering")
    ap.add_argument("--sim-socket", default=None, help="a warm server's unix socket (python -m coact_aa.daemon)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args(argv)

    python = args.python or os.environ.get("AA_PY")
    if not python:
        ap.error("--python or $AA_PY: ActiveArena's Python")
    egl = args.egl if args.egl is not None else os.environ.get("HEXASHELL_EGL_DEVICE")
    settings = settings_for(args.task, args.config, args.set)

    from hexashell.runtime.episode import Episode

    from .session import AASession

    use_worker_root()
    use_kernel()
    session = AASession({"task_name": args.task, "eval_seed": args.seed, "task_config": args.task_config,
                         "wrist": not args.no_wrist}, python=python, env_file=args.env_file, egl_device=egl)
    session.sim_socket = args.sim_socket or None
    episode = Episode(session, settings, Path(args.out))
    episode.run()
    result = episode.rec.dir / "result.json"
    summary = {"record": str(episode.rec.dir)}
    if result.exists():
        data = json.loads(result.read_text())
        summary.update({k: data.get(k) for k in ("task", "seed", "success", "step", "step_limit", "end", "turns",
                                                 "errors")})
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
