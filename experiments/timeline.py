"""One episode as a timeline in simulated time: each agent's cells (code and output), the Board's events (CoAct
v1: messages, arm changes, requests, reports, conflicts, alerts, motions; CoAct-mini: messages and shares), and
the server's verdict (success, when the key information was first seen). For a CoAct v1 pair, two summary lines:
the seconds spent in each allocation of the arms (left-right: M, P or - for nobody), and the latency from each
perception request to its first report.

    python experiments/timeline.py JOB_DIR [--code 400] [--out 400]

JOB_DIR is one job folder of ``experiments/compare.py`` (``server/`` and ``agent/`` inside). Method-side tooling
for reading transcripts; the benchmark's evaluator does not use it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

STEP_S = 0.2
#: the Board events listed among the cells (messages are listed as SAY; views, moves and validity are not)
LISTED = ("arm", "fact", "request", "report", "conflict", "alert", "motion", "occlusion")
CODES = {"manipulator": "M", "perception": "P", None: "-"}


def allocation_line(pair: dict, end_s: float | None) -> str | None:
    """``allocation: M-P 10s, M-M 20s, ...``: time in each allocation of the arms, in order of first use."""
    board = pair.get("board")
    if board is None:
        return None
    owners = dict(pair.get("owners_start") or {"left": "manipulator", "right": "perception"})
    changes = sorted((h for h in board.get("arms", []) if h.get("kind") == "owner"), key=lambda h: float(h["t"]))
    end = float(end_s) if end_s is not None else (float(changes[-1]["t"]) if changes else 0.0)

    def label() -> str:
        text = f"{CODES.get(owners.get('left'), '?')}-{CODES.get(owners.get('right'), '?')}"
        return "idle" if text == "---" else text

    spans: dict[str, float] = {}
    t = 0.0
    for h in changes:
        spans[label()] = spans.get(label(), 0.0) + max(0.0, float(h["t"]) - t)
        t = float(h["t"])
        owners[h["arm"]] = h["to"]
    spans[label()] = spans.get(label(), 0.0) + max(0.0, end - t)
    return "allocation: " + ", ".join(f"{k} {v:.0f}s" for k, v in spans.items() if v > 0)


def requests_line(pair: dict) -> str | None:
    """``requests: N answered, median Xs, K unanswered``: perception requests to their first report."""
    info = ((pair.get("board") or {}).get("requests") or {}).get("info") or []
    if not info:
        return None
    lat = [float(r["reports"][0]["t"]) - float(r["t"]) for r in info if r.get("reports")]
    left = sum(1 for r in info if not r.get("reports"))
    return (f"requests: {len(lat)} answered" + (f", median {statistics.median(lat):.1f}s" if lat else "")
            + (f", {left} unanswered" if left else ""))


def _short(text: str, n: int) -> str:
    text = " ⏎ ".join(line.rstrip() for line in str(text).strip().splitlines() if line.strip())
    return text if len(text) <= n else text[: n - 1] + "…"


def _cells(record: Path) -> list[dict]:
    path = record / "cells.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _llm_seconds(record: Path) -> dict[int, float]:
    """turn -> seconds the model took for that reply (the agent record's ``reply`` events)."""
    path, out = record / "events.jsonl", {}
    if path.exists():
        for line in path.read_text().splitlines():
            e = json.loads(line) if line.strip() else {}
            if e.get("kind") == "reply":
                out[int(e["turn"])] = float(e.get("seconds") or 0)
    return out


def _records(agent_dir: Path) -> dict[str, Path]:
    """role -> the newest episode record of that role under ``agent/``."""
    out: dict[str, Path] = {}
    pair = agent_dir / "pair.json"
    roles = list(json.loads(pair.read_text())["agents"]) if pair.exists() else [None]
    for role in roles:
        base = agent_dir / role if role else agent_dir
        recs = sorted((p.parent for p in base.glob("*/cells.jsonl")), key=lambda p: p.stat().st_mtime)
        if recs:
            out[role or "single"] = recs[-1]
    return out


def timeline(job: Path, code_n: int = 400, out_n: int = 400) -> str:
    lines: list[str] = [f"# {job.name}"]
    res = job / "server" / "result.json"
    if res.exists():
        r = json.loads(res.read_text())
        lines.append(f"server: success={r.get('success')} success_time={r.get('success_time_s')} "
                     f"sim_end={r.get('sim_time_end')} wall={r.get('wall_s')} frozen={r.get('frozen_s')} "
                     f"error={r.get('error')}")
    rows = job.parent / "rows.jsonl"
    if rows.exists():
        for line in rows.read_text().splitlines():
            row = json.loads(line)
            if Path(row.get("dir", "")).name == job.name:
                lines.append(f"row: key_seen={row.get('key_seen_s')} informed={row.get('informed')} "
                             f"replies={row.get('replies')} msgs={row.get('messages')} shares={row.get('shares')} "
                             f"handovers={row.get('handovers')} tokens={row.get('tokens')} ends={row.get('ends')}")
    pair_path = job / "agent" / "pair.json"
    pair = json.loads(pair_path.read_text()) if pair_path.exists() else {}
    end_s = json.loads(res.read_text()).get("sim_time_end") if res.exists() else None
    lines += [x for x in (allocation_line(pair, end_s), requests_line(pair)) if x]
    items: list[tuple[float, str]] = []
    for role, rec in _records(job / "agent").items():
        res_a = rec / "result.json"
        if res_a.exists():
            a = json.loads(res_a.read_text())
            lines.append(f"{role}: end={a.get('end')} turns={a.get('turns')} step={a.get('step')} "
                         f"finish={str(a.get('finish'))[:200]!r}")
        llm = _llm_seconds(rec)
        cells = _cells(rec)
        busy: dict[str, float] = {}
        for c in cells:
            for call in c.get("calls") or []:
                kind = {"goto": "move", "gripper": "move", "home": "move", "wait": "wait"}.get(call["name"], "other")
                busy[kind] = busy.get(kind, 0.0) + float(call.get("s") or 0)
        lines.append(f"{role} time: llm {sum(llm.values()):.0f}s over {len(llm)} replies, cells "
                     f"{sum(float(c.get('seconds') or 0) for c in cells):.0f}s (move {busy.get('move', 0):.0f}s, "
                     f"wait {busy.get('wait', 0):.0f}s, other {busy.get('other', 0):.0f}s)")
        for c in cells:
            # step_before is the step the agent last knew (the end of its previous cell): [t0, t1] spans the
            # model's reply and the cell
            t0 = float(c.get("step_before") or 0) * STEP_S
            t1 = float(c.get("step_after") or 0) * STEP_S
            think = f" llm {llm[c['turn']]:.0f}s" if c.get("turn") in llm else ""
            err = f" ERROR {_short(c['error'], 200)}" if c.get("error") else ""
            items.append((t0, f"[{t0:6.1f}-{t1:6.1f}] {role[:5].upper()} cell {c.get('cell')} "
                              f"(run {c.get('seconds')}s{think}){err}\n    CODE: {_short(c.get('code', ''), code_n)}"
                              f"\n    OUT:  {_short(c.get('output', ''), out_n)}"))
    seen: set[tuple] = set()
    for e in (pair.get("board") or {}).get("events", []):
        key = (e.get("t"), e.get("kind"), e.get("sender"), e.get("text"))
        if key in seen:            # an event posted to both agents is listed once
            continue
        seen.add(key)
        t = float(e.get("t") or 0)
        if e["kind"] == "message":
            items.append((t, f"[{t:6.1f}] SAY {e.get('sender')}: {_short(e['text'], 300)}"))
        elif e["kind"] in LISTED:
            items.append((t, f"[{t:6.1f}] {e['kind'].upper()} {e.get('sender') or 'system'}: {_short(e['text'], 300)}"))
    if pair:
        for m in pair.get("messages", []):
            t = float(m.get("t") or 0)
            if m["kind"] == "say":
                items.append((t, f"[{t:6.1f}] SAY {m['from']}: {_short(m['text'], 300)}"))
            elif m["kind"] == "share":
                fact = {k: v for k, v in m.items() if k not in ("kind", "t", "from", "name")}
                items.append((t, f"[{t:6.1f}] SHARE {m['from']} {m['name']}: {_short(json.dumps(fact), 300)}"))
            else:
                items.append((t, f"[{t:6.1f}] {m['kind'].upper()} {_short(json.dumps(m), 200)}"))
    lines += [text for _, text in sorted(items, key=lambda x: x[0])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job", type=Path)
    ap.add_argument("--code", type=int, default=400)
    ap.add_argument("--out", type=int, default=400)
    args = ap.parse_args(argv)
    sys.stdout.write(timeline(args.job, args.code, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
