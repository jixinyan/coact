"""coact_aa.protocol: the benchmark's tasks, the S1's action on the wire and the seeds."""

import json

import pytest

from coact_aa import protocol as P


def test_35_tasks_in_five_categories():
    assert len(P.TASKS) == 35
    assert set(P.TASKS.values()) == {"SS", "SL", "ML", "IA", "MD"}
    assert P.category("check_cola_date") == "IA"
    assert P.category("click_bell_rotate_view") == "SS"
    assert P.step_limit("rank_backside_rgb_blocks") == 697
    with pytest.raises(ValueError):
        P.check_task("adjust_bottle")


def test_demo_tasks_are_benchmark_tasks_mostly_ia():
    cats = [P.category(t) for t in P.DEMO_TASKS]
    assert 3 <= len(P.DEMO_TASKS) <= 5
    assert cats.count("IA") >= 2 and ("SS" in cats or "SL" in cats)


def test_baseline_tasks_cover_every_category():
    assert set(P.DEMO_TASKS) <= set(P.BASELINE_TASKS)
    assert {P.category(t) for t in P.BASELINE_TASKS} == set(P.CATEGORY_NAMES)
    assert len(set(P.BASELINE_TASKS)) == len(P.BASELINE_TASKS)


def test_wire_action_layout():
    a = P.pack_action(left=[1, 2, 3, 4, 5, 6, 7], left_grip=0.5, right=[8, 9, 10, 11, 12, 13, 14], right_grip=1.0,
                      head=(0.1, 0.9), torso=-0.2)
    assert len(a) == P.ACTION_DIM == 19
    assert a[:7] == [1, 2, 3, 4, 5, 6, 7] and a[7] == 0.5 and a[8:15] == [8, 9, 10, 11, 12, 13, 14] and a[15] == 1.0
    assert a[P.HEAD_YAW] == 0.1 and a[P.HEAD_PITCH] == 0.9 and a[P.TORSO] == -0.2
    parts = P.unpack_action(a)
    assert parts["head"] == (0.1, 0.9) and parts["torso"] == -0.2 and parts["right_grip"] == 1.0
    with pytest.raises(ValueError):
        P.unpack_action(a[:18])


def test_env_action_turns_absolute_head_and_torso_into_deltas():
    a = P.pack_action(left=[0] * 7, left_grip=1, right=[0] * 7, right_grip=0, head=(0.3, 1.1), torso=0.5)
    env = P.env_action(a, head_now=(0.1, 1.0), torso_now=0.2)
    assert len(env) == 19 and env[:16] == a[:16]
    assert env[16:] == pytest.approx([0.2, 0.1, 0.3])


def test_seed_parts(tmp_path):
    entries = [{"seed": 100000 + i, "info": {"{A}": str(i)}} for i in range(100)]
    lists = tmp_path / "eval_seed_lists" / "info_gathering_demo"
    lists.mkdir(parents=True)
    (lists / "check_cola_date.json").write_text(json.dumps({"entries": entries}))
    assert P.seeds(tmp_path, "check_cola_date", "test")[:2] == [100000, 100001]
    assert len(P.seeds(tmp_path, "check_cola_date", "test")) == 50
    assert P.seeds(tmp_path, "check_cola_date", "dev")[0] == 100050
    assert P.seed_info(tmp_path, "check_cola_date", 100051) == {"{A}": "51"}
    with pytest.raises(ValueError):
        P.seed_info(tmp_path, "check_cola_date", 7)
