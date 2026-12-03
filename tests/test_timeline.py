"""experiments/timeline.py on a CoAct v1 pair: board events among the cells, allocation time, request latency."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M, P = "manipulator", "perception"


def load():
    spec = importlib.util.spec_from_file_location("timeline", ROOT / "experiments" / "timeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def event(t, kind, sender, to, text):
    return {"id": int(t * 10), "t": t, "kind": kind, "sender": sender, "to": to, "text": text, "data": {}}


def job(tmp_path: Path) -> Path:
    j = tmp_path / "find_in_bins_easy_s0_coact"
    _write(j / "server" / "result.json", {"success": True, "success_time_s": 48.0, "sim_time_end": 50.0})
    arms = [{"kind": "request", "t": 9.0, "req": "a1", "by": M, "status": "pending"},
            {"kind": "owner", "t": 10.0, "arm": "right", "from": P, "to": M, "why": "a1: grasp", "req": "a1"},
            {"kind": "owner", "t": 30.0, "arm": "left", "from": M, "to": P, "why": "a2 granted", "req": "a2"}]
    events = [event(10.0, "arm", M, P, "your right arm went to manipulator (a1: grasp)"),
              event(12.0, "request", M, P, "r1: glue stick - position to 5 mm"),
              event(16.0, "report", P, M, "r1: glue_stick"),
              event(20.0, "message", P, M, "found it"),
              event(25.0, "conflict", None, M, "the left arm would come 4 cm from the right arm"),
              event(25.0, "conflict", None, P, "the left arm would come 4 cm from the right arm"),
              event(26.0, "view", M, P, "the left_wrist camera moved (m1 done)")]
    info = [{"id": "r1", "t": 12.0, "by": M, "target": "glue stick", "status": "closed",
             "reports": [{"t": 16.0, "by": P, "req": "r1", "objects": ["glue_stick"]}]},
            {"id": "r2", "t": 40.0, "by": M, "target": "lid", "status": "open", "reports": []}]
    _write(j / "agent" / "pair.json", {
        "owners_start": {"left": M, "right": P}, "agents": {M: {"turns": 3}, P: {"turns": 2}}, "owner_changes": [],
        "board": {"events": events, "arms": arms, "requests": {"arms": [], "info": info}, "objects": [],
                  "subtasks": []}})
    return j


def test_allocation_and_request_lines(tmp_path):
    text = load().timeline(job(tmp_path))
    assert "allocation: M-P 10s, M-M 20s, P-M 20s" in text
    assert "requests: 1 answered, median 4.0s, 1 unanswered" in text


def test_board_events_are_interleaved_once(tmp_path):
    lines = load().timeline(job(tmp_path)).splitlines()
    arm = [l for l in lines if "ARM" in l and "went to manipulator" in l]
    conflict = [l for l in lines if "CONFLICT" in l]
    assert len(arm) == 1 and arm[0].lstrip().startswith("[  10.0]")
    assert len(conflict) == 1                                     # one line for an event both agents got
    assert any("REPORT" in l and "r1: glue_stick" in l for l in lines)
    assert any("SAY perception" in l and "found it" in l for l in lines)
    assert not any("the left_wrist camera moved" in l for l in lines)   # view events are not listed


def test_allocation_without_changes_is_the_start(tmp_path):
    j = job(tmp_path)
    pair = json.loads((j / "agent" / "pair.json").read_text())
    pair["board"]["arms"] = []
    (j / "agent" / "pair.json").write_text(json.dumps(pair))
    assert "allocation: M-P 50s" in load().timeline(j)
