"""One CoAct episode: a manipulator and a perception agent, each a HexaShell agent in its own thread, on one
real-time server, sharing a Board (messages, shared facts, arm ownership, and each agent's news).

    python -m coact.run_pair --task T --seed S --sim-socket SOCK --out DIR
        [--owners left=manipulator,right=perception] [--config FILE] [--set k=v ...]

When the server says the episode is over, the Board closes (every blocking call returns) and both agents stop
(after the reply they are waiting for). Writes ``DIR/pair.json``: the Board's log (news, shared facts, arm
history), the arm hand-overs, and each agent's replies and end.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from dapm_bench.harness.records import agent_results, tokens
from dapm_bench.harness.run_single import summary

from .board import Board
from .episode import CoactEpisode
from .session import DEFAULT_CONFIG, CoactSession, make_episode

ROLES = ("manipulator", "perception")


def parse_owners(text: str) -> dict[str, str | None]:
    owners: dict[str, str | None] = {"left": None, "right": None}
    for item in filter(None, (s.strip() for s in text.split(","))):
        arm, _, who = item.partition("=")
        if arm not in owners or (who and who not in ROLES):
            raise SystemExit(f"--owners {text!r}: arm=role pairs, arms left/right, roles {ROLES}")
        owners[arm] = who or None
    return owners


def agent_ended(board: Board, role: str, sessions: dict, ended: set) -> None:
    """One agent stopped (finish, its reply limit, an error): its arms go to its partner, who is told, unless the
    partner has stopped too (``ended``: the roles that stopped before); without the manipulator nothing more can
    be done, so the perception agent stops too."""
    other = next(r for r in ROLES if r != role)
    handed = [arm for arm, who in board.owners().items() if who == role] if other not in ended else []
    for arm in handed:
        board.give(role, arm, other, why=f"{role} stopped")
    ended.add(role)
    if other not in ended:
        board.events.post("alert", f"{role} has stopped" + (f"; its {' and '.join(handed)} arm(s) are yours"
                                                            if handed else ""), to=other, sender=role)
    if role == "manipulator":
        sessions["perception"].finished = True


def run_pair(task: str, seed: int, *, sim_socket: str, out: Path, owners: dict, overrides: list[str],
             config: str | None = str(DEFAULT_CONFIG)) -> dict:
    t0 = time.monotonic()
    sessions: dict = {}
    # the Board's times are simulated seconds (what robot.state()'s step counts): the latest any agent knows
    board = Board(agents=ROLES, owners=owners,
                  clock=lambda: round(max([s.status.get("sim_time", 0.0) for s in sessions.values()] or [0.0]), 2))
    changes: list[dict] = []
    board.subscribe(lambda o: changes.append({"t": board.clock(), "wall": round(time.monotonic() - t0, 2), **o}))
    episodes = {role: make_episode(task, seed, sim_socket=sim_socket, out=Path(out) / role, overrides=overrides,
                                   role=role, session_cls=CoactSession, episode_cls=CoactEpisode, config=config,
                                   agent=role, board=board)
                for role in ROLES}
    sessions.update({role: ep.session for role, ep in episodes.items()})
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
                ep.session.finished = True   # the other agent stops after the reply it waits for
            board.close()                    # and a cell blocked on the Board returns at once
        time.sleep(0.5)
    for th in threads.values():
        th.join()
    board.close()
    record = {"task": task, "seed": seed, "owners_start": owners, "wall_s": round(time.monotonic() - t0, 1),
              "board": board.log(), "owner_changes": changes,
              "agents": {role: summary(ep) for role, ep in episodes.items()}}
    (Path(out) / "pair.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    (Path(out) / "metrics.json").write_text(json.dumps(metrics(out, record), indent=2))
    return record


def metrics(out: Path, record: dict) -> dict:
    """The pair's own numbers for the benchmark's row (agent/metrics.json): both agents' replies, the Board's
    messages and shared objects, the hand-overs, and the tokens of both."""
    board = record.get("board") or {}
    m = {"replies": sum(int(a.get("turns") or 0) for a in record["agents"].values()),
         "replies_by_agent": {k: a.get("turns") for k, a in record["agents"].items()},
         "messages": sum(1 for e in board.get("events", []) if e.get("kind") == "message"),
         "shares": len(board.get("objects") or []),
         "handovers": len(record.get("owner_changes") or [])}
    last = {role: rs[-1] for role in record["agents"] if (rs := agent_results(Path(out) / role))}
    if not last:
        return {**m, "errors": ["no agent record"]}
    m["tokens"] = sum(tokens(r) for r in last.values())
    m["gateway_lost_s"] = round(sum(float(r.get("gateway_lost_s") or 0) for r in last.values()), 1)
    m["ends"] = {role: r.get("end") for role, r in last.items()}
    bad = [role for role, r in last.items() if r.get("end") in ("error", "gateway_error")]
    if bad:
        m["errors"] = [f"agent error: {', '.join(bad)}"]
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coact.run_pair", description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sim-socket", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--owners", default="left=manipulator,right=perception")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    record = run_pair(args.task, args.seed, sim_socket=args.sim_socket, out=Path(args.out),
                      owners=parse_owners(args.owners), overrides=args.set, config=args.config)
    print(json.dumps({"agents": record["agents"], "events": len(record["board"]["events"]),
                      "owner_changes": len(record["owner_changes"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
