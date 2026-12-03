"""run_pair's wiring: the hand-over of its arms when one agent stops, and CoactEpisode's helpers after a sandbox
restart."""

import pytest

pytest.importorskip("httpx")       # HexaShell's agent side; the agent venv has it
pytest.importorskip("hexashell.benches.robotwin.session")

from coact.board import Board  # noqa: E402


class _Session:
    finished = False


def test_an_agent_that_stops_hands_its_arms_to_its_partner():
    from coact.run_pair import agent_ended

    b = Board()
    sessions = {"manipulator": _Session(), "perception": _Session()}
    agent_ended(b, "perception", sessions, set())
    assert b.owners() == {"left": "manipulator", "right": "manipulator"}
    news = b.inbox("manipulator")
    assert any(n["kind"] == "alert" and "perception has stopped" in n["text"] for n in news)
    assert sessions["manipulator"].finished is False


def test_the_pair_ends_when_the_manipulator_stops():
    from coact.run_pair import agent_ended

    b = Board()
    sessions = {"manipulator": _Session(), "perception": _Session()}
    agent_ended(b, "manipulator", sessions, set())
    assert sessions["perception"].finished is True
    assert b.owners()["left"] == "perception"


def test_arms_are_not_handed_back_to_an_agent_that_already_stopped():
    from coact.run_pair import agent_ended

    b = Board()
    sessions = {"manipulator": _Session(), "perception": _Session()}
    ended = set()
    agent_ended(b, "perception", sessions, ended)
    agent_ended(b, "manipulator", sessions, ended)
    assert b.owners() == {"left": "manipulator", "right": "manipulator"}   # kept, not given back


class _Proc:
    def __init__(self, alive):
        self.alive = alive

    def poll(self):
        return None if self.alive else 1


class _Kernel:
    def __init__(self, alive):
        self.proc, self.ran = _Proc(alive), []

    def run(self, code):
        self.ran.append(code)

        class R:
            error = None
        return R()


@pytest.mark.parametrize("alive,reinit", [(True, False), (False, True)])
def test_helpers_are_defined_again_after_a_restart(alive, reinit):
    from coact.episode import CoactEpisode
    from coact.session import INIT_CELL

    ep = object.__new__(CoactEpisode)
    ep.kernel = _Kernel(alive)
    ep.rec = type("Rec", (), {"event": lambda self, e: None})()
    ep.session = type("S", (), {"agent": "perception"})()
    ep._ensure_helpers()
    assert (ep.kernel.ran == [INIT_CELL]) is reinit


def _write(path, data):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_the_pair_reports_its_numbers_for_the_benchmarks_row(tmp_path):
    """agent/metrics.json: replies of both agents, the Board's messages and shared objects, hand-overs, tokens."""
    from coact.run_pair import metrics

    record = {"agents": {"manipulator": {"turns": 4}, "perception": {"turns": 7}}, "owner_changes": [{}, {}],
              "board": {"events": [{"kind": "message", "text": "soap in bin 2"}, {"kind": "arm", "text": "x"},
                                   {"kind": "request", "text": "r1"}],
                        "objects": [{"id": "soap"}, {"id": "bin"}]}}
    for role, toks in (("manipulator", 100), ("perception", 300)):
        _write(tmp_path / role / f"x_{role}-1" / "result.json",
               {"turns": 1, "end": "episode_over", "gateway_lost_s": 1.0, "tokens": {"prompt": toks}})
    m = metrics(tmp_path, record)
    assert m["replies"] == 11 and m["replies_by_agent"] == {"manipulator": 4, "perception": 7}
    assert m["messages"] == 1 and m["shares"] == 2 and m["handovers"] == 2 and m["tokens"] == 400
    assert m["gateway_lost_s"] == 2.0 and m["ends"] == {"manipulator": "episode_over", "perception": "episode_over"}
    assert "errors" not in m


def test_an_agent_that_errored_is_in_the_pairs_errors(tmp_path):
    from coact.run_pair import metrics

    record = {"agents": {"manipulator": {"turns": 1}, "perception": {"turns": 0}}, "owner_changes": [], "board": {}}
    _write(tmp_path / "manipulator" / "a-1" / "result.json", {"turns": 1, "end": "episode_over", "tokens": {}})
    _write(tmp_path / "perception" / "b-1" / "result.json", {"turns": 0, "end": "gateway_error", "tokens": {}})
    assert metrics(tmp_path, record)["errors"] == ["agent error: perception"]
