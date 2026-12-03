"""coact.board (v2): CoAct-mini's Board (messages, arms, shared facts) plus measurements shared by themselves and
news that a cell can wait for."""

import json
import threading
import time

from coact.board import Board

M, P = "manipulator", "perception"


def thing(label, xyz, err_mm=2.0, **kw):
    return {"id": 1, "label": label, "found": True, "center_xyz": xyz, "err_mm": err_mm, "size": (0.07, 0.07, 0.12),
            "top": 0.84, "grip_yaw": 0.0, "views": ["head", "right_wrist"], **kw}


def test_say_is_news_for_the_partner_read_once():
    b = Board(clock=lambda: 1.5)
    b.say(P, "the car is in the centre cup")
    assert b.inbox(P) == []                                   # not one's own
    (m,) = b.inbox(M)
    assert (m["kind"], m["from"], m["t"], m["text"]) == ("message", P, 1.5, "the car is in the centre cup")
    assert b.inbox(M) == []


def test_claim_takes_a_free_arm_and_asks_the_holder_for_a_held_one():
    b = Board(owners={"left": M, "right": P})
    seen = []
    b.subscribe(seen.append)
    out = b.claim(M, "right")
    assert out["ok"] is False and out["held_by"] == P and b.owners()["right"] == P and seen == []
    (ask,) = b.inbox(P)
    assert ask["kind"] == "arm" and "give('right', 'manipulator')" in ask["text"]
    assert b.give(P, "right", M)["ok"] and b.owners()["right"] == M and seen[-1]["right"] == M
    assert "gave you the right arm" in b.inbox(M)[0]["text"]
    assert b.release(M, "right")["ok"] and b.owners()["right"] is None
    assert b.claim(P, "right")["ok"] and b.owners()["right"] == P


def test_a_partners_idle_empty_second_arm_goes_to_a_claim_at_once():
    """drawer_fetch (v2): the Manipulator held both arms and left one unmoved for 270 s while Perception asked for
    an arm to look with."""
    t = [0.0]
    b = Board(owners={"left": M, "right": M}, clock=lambda: t[0])
    empty = lambda holder, arm: True  # noqa: E731
    t[0] = 19.0
    assert b.claim(P, "right", empty=empty)["ok"] is False and b.owners()["right"] == M     # asked instead
    b.inbox(M)
    t[0] = 20.0
    out = b.claim(P, "right", empty=empty)
    assert out["ok"] and out["taken_from"] == M and b.owners()["right"] == P
    (news,) = b.inbox(M, ("arm",))
    assert "took your right arm" in news["text"] and "claim('right')" in news["text"]
    assert b.log()["arms"][-1]["why"] == "idle"


def test_an_arm_in_use_holding_something_or_the_holders_only_one_is_not_taken():
    t = [100.0]
    b = Board(owners={"left": M, "right": M}, clock=lambda: t[0])
    t[0] = 200.0
    assert b.claim(P, "right")["ok"] is False                                 # nothing says it is empty
    assert b.claim(P, "right", empty=lambda h, a: False)["ok"] is False       # it holds something
    b.set_moving("right", M)
    assert b.idle("right") == 0.0
    assert b.claim(P, "right", empty=lambda h, a: True)["ok"] is False        # it moves
    b.set_moving("right", None)                                               # it stopped just now
    assert b.claim(P, "right", empty=lambda h, a: True)["ok"] is False
    t[0] = 220.0
    assert b.claim(P, "right", empty=lambda h, a: True)["ok"]
    t[0] = 500.0
    assert b.claim(P, "left", empty=lambda h, a: True)["ok"] is False         # the holder's only arm
    assert b.owners() == {"left": M, "right": P}


def test_an_arm_just_handed_over_is_not_idle():
    t = [0.0]
    b = Board(owners={"left": M, "right": P}, clock=lambda: t[0])
    t[0] = 50.0
    assert b.give(P, "right", M)["ok"]
    assert b.claim(P, "right", empty=lambda h, a: True)["ok"] is False
    t[0] = 70.0
    assert b.claim(P, "right", empty=lambda h, a: True)["ok"]


def test_give_and_release_need_the_arm():
    b = Board(owners={"left": M, "right": P})
    assert b.give(M, "right", P)["ok"] is False
    assert b.release(P, "left")["ok"] is False


def test_share_publishes_a_named_fact_and_tells_the_partner():
    b = Board(clock=lambda: 4.0)
    b.share(P, "target_cup", {"xyz": [0.0, -0.04, 0.77], "err_m": 0.01, "note": "has the car"})
    fact = b.shared("target_cup")
    assert fact["xyz"] == [0.0, -0.04, 0.77] and fact["by"] == P and fact["t"] == 4.0
    assert set(b.shared()) == {"target_cup"}
    (n,) = b.inbox(M)
    assert n["kind"] == "fact" and "target_cup" in n["text"] and "has the car" in n["text"]


def test_a_measurement_becomes_a_fact_merged_per_object():
    b = Board()
    assert b.ingest(P, thing("blue cup", (0.185, -0.035, 0.773))) == "blue_cup"
    assert b.ingest(M, thing("blue cup", (-0.19, -0.03, 0.76))) == "blue_cup_2"       # another cup
    assert b.ingest(M, thing("blue cup", (0.187, -0.036, 0.774), err_mm=1.0)) == "blue_cup"   # the same one again
    fact = b.shared("blue_cup")
    assert fact["xyz"] == [0.187, -0.036, 0.774] and fact["err_m"] == 0.001 and fact["by"] == M
    assert fact["size"] == [0.07, 0.07, 0.12] and fact["top"] == 0.84 and fact["views"] == ["head", "right_wrist"]
    assert b.ingest(P, thing("cup", (0.0, 0.0, 0.0), found=False)) is None


def test_a_rougher_measurement_that_agrees_keeps_the_precise_position():
    b = Board()
    b.ingest(P, thing("blue cup", (0.185, -0.035, 0.773), err_mm=1.0))
    b.ingest(M, thing("blue cup", (0.19, -0.03, 0.76), err_mm=36.0))                  # head only, ±36 mm
    fact = b.shared("blue_cup")
    assert fact["xyz"] == [0.185, -0.035, 0.773] and fact["err_m"] == 0.001


def test_the_partner_hears_of_new_or_moved_objects_not_of_small_refinements():
    b = Board()
    b.ingest(P, thing("blue cup", (0.185, -0.035, 0.773), err_mm=3.0))
    assert [n["kind"] for n in b.inbox(M)] == ["fact"]
    b.ingest(P, thing("blue cup", (0.186, -0.035, 0.773), err_mm=2.5))
    assert b.inbox(M) == []
    b.ingest(P, thing("blue cup", (0.205, -0.035, 0.773), err_mm=2.5))                # moved 2 cm
    assert [n["kind"] for n in b.inbox(M)] == ["fact"]
    assert b.inbox(P) == []                                   # one's own measurements are not news


def test_wait_shared_returns_when_the_fact_arrives():
    b = Board()
    threading.Timer(0.2, lambda: b.share(P, "coaster", {"xyz": [0.0, -0.15, 0.72], "err_m": 0.003})).start()
    t0 = time.monotonic()
    fact = b.wait_shared("coaster", timeout=5)
    assert fact["xyz"] == [0.0, -0.15, 0.72] and time.monotonic() - t0 < 2
    assert b.wait_shared("nothing", timeout=0.2) is None


def test_wait_shared_newer_than_waits_for_an_update():
    t = [1.0]
    b = Board(clock=lambda: t[0])
    b.share(P, "cup", {"xyz": [0.1, 0.0, 0.8], "err_m": 0.01})
    assert b.wait_shared("cup", newer_than=1.0, timeout=0.2) is None

    def later():
        t[0] = 2.0
        b.share(P, "cup", {"xyz": [0.1, 0.0, 0.8], "err_m": 0.002})

    threading.Timer(0.2, later).start()
    assert b.wait_shared("cup", newer_than=1.0, timeout=5)["err_m"] == 0.002


def test_wait_inbox_returns_news_as_it_arrives_and_close_wakes_it():
    b = Board()
    threading.Timer(0.2, lambda: b.say(P, "found it")).start()
    (n,) = b.wait_inbox(M, timeout=5)
    assert n["text"] == "found it"
    b.say(P, "a message")
    assert b.wait_inbox(M, kinds=("alert",), timeout=0.2) == []          # not the kind waited for
    threading.Timer(0.2, b.close).start()
    t0 = time.monotonic()
    assert b.wait_inbox(M, kinds=("alert",), timeout=5) == [] and time.monotonic() - t0 < 2
    assert b.wait_shared("x", timeout=5) is None


def test_moving_arms_are_known():
    b = Board()
    assert b.moving("left") is None
    b.set_moving("left", M, {"xyz": [0.1, 0.0, 0.9]})
    assert b.moving("left") == M and b.moving_goal("left") == {"xyz": [0.1, 0.0, 0.9]}
    b.set_moving("left", None)
    assert b.moving("left") is None


def test_board_log_is_json():
    b = Board(clock=lambda: 2.0)
    b.say(P, "found it")
    b.share(P, "cup", {"xyz": [0.1, 0.0, 0.8], "err_m": 0.004})
    b.ingest(M, thing("coaster", (0.0, -0.15, 0.72)))
    b.give(P, "right", M)
    log = json.loads(json.dumps(b.log()))
    assert [e["kind"] for e in log["events"]] == ["message", "fact", "fact", "arm"]
    assert set(log["facts"]) == {"cup", "coaster"} and log["objects"] == ["cup", "coaster"]
    assert log["arms"] == [{"kind": "owner", "t": 2.0, "arm": "right", "from": P, "to": M, "why": "given"}]


def test_a_measurement_of_a_pixel_is_named_spot():
    b = Board()
    assert b.ingest(M, thing("at (447, 231)", (-0.23, -0.06, 0.73))) == "spot"
    assert b.ingest(M, thing("at (120, 80)", (0.2, 0.1, 0.73))) == "spot_2"
    assert b.ingest(P, thing("at (450, 229)", (-0.231, -0.06, 0.731))) == "spot"
