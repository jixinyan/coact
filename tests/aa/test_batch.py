"""scripts/activearena/batch.py: a batch of ActiveArena episodes - which episodes, in what order, and the summary."""

import importlib.util
import sys

import pytest

from conftest import ROOT

SPEC = importlib.util.spec_from_file_location("aa_batch", ROOT / "scripts" / "activearena" / "batch.py")
B = importlib.util.module_from_spec(SPEC)
sys.modules["aa_batch"] = B
SPEC.loader.exec_module(B)


def test_plan_takes_the_first_seeds_round_by_round():
    jobs = B.plan(["a", "b"], {"a": [1, 2, 9], "b": [3, 4, 9]}, runs=2)
    assert jobs == [("a", 1), ("b", 3), ("a", 2), ("b", 4)]


def test_plan_refuses_too_few_seeds():
    with pytest.raises(ValueError, match="b"):
        B.plan(["a", "b"], {"a": [1, 2], "b": [3]}, runs=2)


def test_summary_per_task_and_overall():
    rows = [{"task": "a", "seed": 1, "success": True, "step": 100, "end": "episode_over"},
            {"task": "a", "seed": 2, "success": False, "step": 200, "end": "finish"},
            {"task": "b", "seed": 3, "success": False, "error": "server died"}]
    s = B.summarize(rows)
    assert s["tasks"]["a"] == {"runs": 2, "success": 1, "rate": 0.5, "mean_steps": 150.0,
                               "ends": {"episode_over": 1, "finish": 1}}
    assert s["tasks"]["b"]["runs"] == 1 and s["tasks"]["b"]["success"] == 0
    assert s["tasks"]["b"]["ends"] == {"error": 1}
    assert s["overall"] == {"runs": 3, "success": 1, "rate": pytest.approx(1 / 3), "task_mean_rate": 0.25}


def test_table_lists_every_task():
    s = B.summarize([{"task": "a", "seed": 1, "success": True, "step": 10, "end": "episode_over"}])
    text = B.table(s)
    assert "a" in text and "1/1" in text and "100%" in text


def test_a_coact_episode_runs_the_pair_in_a_folder_of_its_own(tmp_path):
    episode_cmd, pair_row = B.episode_cmd, B.pair_row

    single = episode_cmd("hexashell", "check_cola_date", 100000, "3", tmp_path, ["--set", "x=1"])
    pair = episode_cmd("coact", "check_cola_date", 100000, "3", tmp_path, ["--set", "x=1"])
    assert single[2] == "coact_aa.run" and single[single.index("--out") + 1] == str(tmp_path)
    assert pair[2] == "coact_aa.run_pair"
    assert pair[pair.index("--out") + 1] == str(tmp_path / "coact" / "check_cola_date_s100000")
    assert pair[-2:] == ["--set", "x=1"]
    row = pair_row({"success": True, "step": 80, "agents": {"manipulator": {"end": "finish", "turns": 9,
                                                                            "step_limit": 280},
                                                            "perception": {"end": "stopped", "turns": 7}}})
    assert row["end"] == "finish" and row["turns"] == 16 and row["step_limit"] == 280 and row["success"]
