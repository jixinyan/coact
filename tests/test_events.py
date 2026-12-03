"""coact.events: per-agent event queues, waiting on them, and their summary in a cell's output."""

import threading
import time

import pytest

from coact.events import EVENT_LINES, MAX_BLOCK_S, Event, Events, events_text

AGENTS = ("manipulator", "perception")


def test_post_to_others_and_pending_marks_read():
    ev = Events(AGENTS, clock=lambda: 1.0)
    ev.post("message", "hi", sender="perception")
    assert [e.text for e in ev.pending("manipulator")] == ["hi"]
    assert ev.pending("manipulator") == [] and ev.pending("perception") == []


def test_post_to_named_agents_and_fields():
    ev = Events(AGENTS, clock=lambda: 2.5)
    (e,) = ev.post("fact", "glue found", to="manipulator", sender="perception", data={"req": "r1"})
    assert (e.t, e.kind, e.sender, e.to, e.text, e.data) == (2.5, "fact", "perception", "manipulator",
                                                              "glue found", {"req": "r1"})
    both = ev.post("alert", "x", to=AGENTS)
    assert [x.to for x in both] == list(AGENTS)


def test_pending_filters_kinds_and_peek_keeps_unread():
    ev = Events(AGENTS, clock=lambda: 0.0)
    ev.post("message", "m", to="manipulator")
    ev.post("fact", "r", to="manipulator")
    assert [e.text for e in ev.pending("manipulator", kinds=("fact",))] == ["r"]
    assert [e.text for e in ev.pending("manipulator", peek=True)] == ["m"]
    assert [e.text for e in ev.pending("manipulator")] == ["m"]
    assert ev.pending("manipulator") == []


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        Events(AGENTS, clock=lambda: 0.0).post("gossip", "x", to="manipulator")


def test_wait_returns_on_post_from_another_thread():
    ev = Events(AGENTS, clock=lambda: 0.0)
    threading.Timer(0.05, lambda: ev.post("fact", "done", to="manipulator")).start()
    t0 = time.monotonic()
    got = ev.wait("manipulator", kinds=("fact",), timeout=5)
    assert [e.text for e in got] == ["done"] and time.monotonic() - t0 < 1.0
    assert ev.pending("manipulator") == []


def test_wait_ignores_other_kinds():
    ev = Events(AGENTS, clock=lambda: 0.0)
    ev.post("message", "chat", to="manipulator")
    assert ev.wait("manipulator", kinds=("fact",), timeout=0.05) == []
    assert [e.text for e in ev.pending("manipulator")] == ["chat"]


def test_wait_times_out_empty():
    ev = Events(AGENTS, clock=lambda: 0.0)
    t0 = time.monotonic()
    assert ev.wait("perception", timeout=0.05) == []
    assert time.monotonic() - t0 < 0.5


def test_close_wakes_waiters_and_later_waits_return_at_once():
    ev = Events(AGENTS, clock=lambda: 0.0)
    out = []
    th = threading.Thread(target=lambda: out.append(ev.wait("perception", timeout=30)))
    th.start()
    time.sleep(0.05)
    ev.close()
    th.join(timeout=1.0)
    assert not th.is_alive() and out == [[]] and ev.closed
    t0 = time.monotonic()
    assert ev.wait("perception", timeout=30) == [] and time.monotonic() - t0 < 0.1


def test_history_keeps_every_event_in_order():
    ev = Events(AGENTS, clock=lambda: 0.0)
    ev.post("message", "a", sender="perception")
    ev.post("arm", "b", to=AGENTS)
    assert [(h["kind"], h["to"]) for h in ev.history()] == [("message", "manipulator"), ("arm", "manipulator"),
                                                             ("arm", "perception")]


def test_events_text_caps():
    evs = [Event(i, float(i), "motion", "perception", "manipulator", f"e{i}", {}) for i in range(50)]
    text = events_text(evs)
    assert text.splitlines()[0].startswith("[motion from perception @49.0s] e49")
    assert len(text.splitlines()) == EVENT_LINES + 1 and text.endswith("... and 38 more")
    assert events_text([]) == ""


def test_constants():
    assert MAX_BLOCK_S == 120.0 and EVENT_LINES == 12
