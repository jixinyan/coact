"""coact.cell_init: the functions every cell has, and the one-line-per-item printout of news and shared facts."""

import pickle

from coact.cell_init import cell_init

NEWS = {"id": 7, "t": 12.4, "kind": "fact", "from": "perception", "text": "blue_cup_2: (0.000, -0.044, 0.774)"}
FACT = {"label": "blue cup", "xyz": [0.0049, -0.0471, 0.7731], "err_m": 0.004, "size": [0.071, 0.071, 0.125],
        "top": 0.8315, "by": "perception", "t": 84.26, "views": ["head", "right_wrist"], "grip_yaw": 0.0}


def sandbox(results: dict) -> dict:
    calls = []

    class Robot:
        def _call(self, name, args, kwargs):
            calls.append((name, args, kwargs))
            return results.get(name)

    ns = {"robot": Robot(), "calls": calls}
    exec(cell_init(["say", "inbox", "wait_inbox", "shared", "give"]), ns)
    return ns


def test_every_op_is_a_function_that_calls_the_robot():
    ns = sandbox({"say": None})
    ns["say"]("hello")
    ns["give"]("right", "manipulator")
    assert ns["calls"] == [("say", ("hello",), {}), ("give", ("right", "manipulator"), {})]


def test_news_prints_one_line_each_and_stays_dicts():
    ns = sandbox({"inbox": [NEWS, {**NEWS, "id": 8, "t": 13.0, "kind": "message", "from": None, "text": "hi"}]})
    out = ns["inbox"]()
    assert repr(out) == ("[fact from perception @12.4s] blue_cup_2: (0.000, -0.044, 0.774)\n"
                         "[message from system @13.0s] hi")
    assert str(out) == repr(out) and out[1]["text"] == "hi" and len(out) == 2


def test_shared_facts_print_one_line_each_and_one_fact_is_a_dict():
    ns = sandbox({"shared": {"blue_cup_2": FACT, "target": {"xyz": [0, 0, 0.8], "note": "has the car",
                                                             "by": "perception", "t": 3.0}}})
    out = ns["shared"]()
    lines = repr(out).split("\n")
    assert lines[0] == ("blue_cup_2: (0.005, -0.047, 0.773) ±4 mm size 0.071×0.071×0.125 top 0.832 "
                        "by perception at 84.3 s")
    assert lines[1].startswith("target: (0.000, 0.000, 0.800) by perception at 3.0 s note: has the car")
    assert out["blue_cup_2"]["views"] == ["head", "right_wrist"]
    ns["shared"]("blue_cup_2")
    assert ns["calls"][-1] == ("shared", ("blue_cup_2",), {})


def test_an_empty_list_prints_as_one():
    ns = sandbox({"wait_inbox": []})
    assert repr(ns["wait_inbox"](timeout=1)) == "[]" and ns["wait_inbox"](timeout=1) == []


def test_printed_lists_and_tables_cross_the_wire_plain():
    ns = sandbox({"inbox": [NEWS], "shared": {"blue_cup_2": FACT}})
    back = pickle.loads(pickle.dumps(ns["inbox"]()))      # what a cell passing it back to a call sends
    assert type(back) is list and back == [NEWS]
    table = pickle.loads(pickle.dumps(ns["shared"]()))
    assert type(table) is dict and table == {"blue_cup_2": FACT}
