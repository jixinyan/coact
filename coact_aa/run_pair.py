"""One CoAct episode on ActiveArena's S1: a manipulator and a perception agent, each a HexaShell agent in its own
thread, on one :mod:`.pair_server`, sharing a Board.

    python -m coact_aa.run_pair --task check_cola_date --seed 100000 --out DIR
        [--owners left=manipulator,right=perception] [--task-config ...] [--config FILE] [--set k=v ...]
        [--python $AA_PY] [--env-file F] [--egl G]

The pair server runs in ActiveArena's Python (its log, ``result.json`` and ``events.jsonl`` under
``DIR/server``); each agent's record goes under ``DIR/<role>``, ``DIR/pair.json`` holds the Board's log as
:mod:`coact.run_pair` writes it. Agent settings as :mod:`coact_aa.run` makes them (``--set script=...{role}...``
plays scripted cells, without the model).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from coact.board import Board
from coact.episode import CoactEpisode
from coact.run_pair import ROLES, agent_ended, parse_owners
from dapm_bench.harness.run_single import summary

from . import protocol as P
from .launch import HEXASHELL_ROOT, server_env, use_kernel, use_worker_root
from .run import settings_for

#: how long the pair server may take to listen (building ActiveArena's first scene can be slow)
SERVER_READY_S = 900.0


def start_pair_server(python: str, sock: Path, out: Path, *, env_file: str | None, egl: str | None):
    out.mkdir(parents=True, exist_ok=True)
    sock.unlink(missing_ok=True)
    log = open(out / "server.log", "wb")
    proc = subprocess.Popen([python, "-m", "coact_aa.pair_server", str(sock), "--out", str(out)],
                            env=server_env(env_file, egl), stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + SERVER_READY_S
    while not sock.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"the pair server ended before listening: see {out / 'server.log'}")
        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("the pair server did not listen in time")
        time.sleep(0.5)
    return proc


def run_pair(task: str, seed: int, *, out: Path, owners: dict, overrides: list[str], config: str | None,
             python: str, env_file: str | None = None, egl: str | None = None,
             task_config: str = P.DEFAULT_CONFIG) -> dict:
    from .coact_session import CoactAASession, pair_prompt_dir

    out = Path(out).resolve()          # the server runs in ActiveArena's folder: every path it gets is absolute
    out.mkdir(parents=True, exist_ok=True)
    sock = Path("/tmp/coact_sock") / f"aa_{os.getpid()}_{int(time.time())}.sock"
    sock.parent.mkdir(exist_ok=True)
    server = start_pair_server(python, sock, out / "server", env_file=env_file, egl=egl)
    t0 = time.monotonic()
    use_worker_root()
    use_kernel()
    # the Board's times: seconds since the start (ActiveArena counts steps, which wait while nobody moves)
    board = Board(agents=ROLES, owners=owners, clock=lambda: round(time.monotonic() - t0, 2))
    changes: list[dict] = []
    board.subscribe(lambda o: changes.append({"t": board.clock(), **o}))
    episodes = {}
    for role in ROLES:
        session = CoactAASession({"task_name": task, "eval_seed": int(seed), "task_config": task_config,
                                  "wrist": True}, python=python, env_file=env_file, egl_device=egl,
                                 prompt_dir=pair_prompt_dir(out / role, role), agent=role, board=board)
        session.sim_socket = str(sock)
        episodes[role] = CoactEpisode(session, settings_for(task, config, overrides), out / role)
    sessions = {role: ep.session for role, ep in episodes.items()}
    ended: set[str] = set()
    ended_lock = threading.Lock()

    def run(role: str) -> None:
        try:
            episodes[role].run()
        finally:
            with ended_lock:
                agent_ended(board, role, sessions, ended)

    threads = {role: threading.Thread(target=run, args=(role,), name=role, daemon=True) for role in ROLES}
    for th in threads.values():
        th.start()
    while any(th.is_alive() for th in threads.values()):
        if any(ep.session.status.get("over") for ep in episodes.values()):
            for ep in episodes.values():
                ep.session.finished = True
            board.close()
        time.sleep(0.5)
    for th in threads.values():
        th.join()
    board.close()
    try:
        server.wait(timeout=300)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=30)
    result_path = out / "server" / "result.json"
    record = {"task": task, "seed": seed, "owners_start": owners, "wall_s": round(time.monotonic() - t0, 1),
              "server": json.loads(result_path.read_text()) if result_path.exists() else None,
              "server_exit": server.returncode,
              "board": board.log(), "owner_changes": changes,
              "agents": {role: summary(ep) for role, ep in episodes.items()}}
    (out / "pair.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coact_aa.run_pair", description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True, choices=P.tasks())
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--owners", default="left=manipulator,right=perception")
    ap.add_argument("--task-config", default=P.DEFAULT_CONFIG, choices=P.CONFIGS)
    ap.add_argument("--config", default=str(HEXASHELL_ROOT / "config" / "benches.yml"))
    ap.add_argument("--python", default=None, help="ActiveArena's Python (default $AA_PY)")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--egl", default=None, help="GPU index for rendering")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args(argv)
    python = args.python or os.environ.get("AA_PY")
    if not python:
        ap.error("--python or $AA_PY: ActiveArena's Python")
    egl = args.egl if args.egl is not None else os.environ.get("HEXASHELL_EGL_DEVICE")
    record = run_pair(args.task, args.seed, out=Path(args.out), owners=parse_owners(args.owners),
                      overrides=args.set, config=args.config, python=python, env_file=args.env_file, egl=egl,
                      task_config=args.task_config)
    server = record.get("server") or {}
    print(json.dumps({"success": server.get("success"), "step": server.get("step"),
                      "steps_merged": server.get("steps_merged"), "agents": record["agents"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
