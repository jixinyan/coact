"""CoAct's prompt files on top of the harness's prompt (coact.hexa)."""

import pytest

from coact.hexa import realtime_prompt_dir

# -- CoAct's prompt files ------------------------------------------------------------------------------------------
from pathlib import Path  # noqa: E402

PROMPTS = Path(__file__).resolve().parents[1] / "coact" / "prompts"
#: object words of the demo tasks' scenes and instructions, which no CoAct prompt may name
OBJECT_WORDS = ("glue", "marker", "cup", "mug", "pen", "drawer", "microwave", "tray", "pot", "pots", "lid", "lids",
                "shell", "shells", "toycar", "toy car", "turntable", "bin", "bins", "apple", "soap", "occluder",
                "label", "expired", "bottle", "bowl")


def test_coact_prompt_only_for_roles(tmp_path):
    assert not (realtime_prompt_dir(tmp_path / "a") / "97_coact.md").exists()
    out = realtime_prompt_dir(tmp_path / "b", role="perception")
    names = sorted(p.name for p in out.glob("*.md"))
    assert names[-3:] == ["97_coact.md", "98_realtime.md", "99_role.md"]
    assert (out / "97_coact.md").read_text(encoding="utf-8") == (PROMPTS / "coact.md").read_text(encoding="utf-8")


def test_realtime_prompt_dir_with_role(tmp_path):
    out = realtime_prompt_dir(tmp_path, role="perception")
    names = sorted(p.name for p in out.glob("*.md"))
    assert names[-2:] == ["98_realtime.md", "99_role.md"]
    assert "Perception" in (out / "99_role.md").read_text(encoding="utf-8")


def test_unknown_role_rejected(tmp_path):
    with pytest.raises(ValueError):
        realtime_prompt_dir(tmp_path, role="pilot")


def test_prompts_name_every_op():
    pytest.importorskip("hexashell.benches.robotwin.session")
    from coact.session import BOARD_OPS

    text = (PROMPTS / "coact.md").read_text(encoding="utf-8")
    absent = [n for n in BOARD_OPS if f"`{n}(" not in text]
    assert absent == []


def test_prompts_stay_short():
    """CoAct-mini's role prompts were ~320 words; v1's 1,800 words of prompt made every reply slower."""
    sizes = {p.name: len(p.read_text(encoding="utf-8").split())
             for p in (PROMPTS / "coact.md", PROMPTS / "roles" / "manipulator.md", PROMPTS / "roles" / "perception.md")}
    assert sizes["coact.md"] <= 500 and sizes["manipulator.md"] <= 450 and sizes["perception.md"] <= 450, sizes


def test_prompts_are_generic():
    import re

    from dapm_bench.tasks import DEMO

    for path in (PROMPTS / "coact.md", PROMPTS / "roles" / "manipulator.md", PROMPTS / "roles" / "perception.md"):
        text = path.read_text(encoding="utf-8").lower()
        assert [t for t in DEMO if t in text] == [], path
        assert [w for w in OBJECT_WORDS if re.search(rf"\b{w}\b", text)] == [], path


def test_role_prompts_state_the_duties():
    shared = (PROMPTS / "coact.md").read_text(encoding="utf-8")
    m = (PROMPTS / "roles" / "manipulator.md").read_text(encoding="utf-8")
    p = (PROMPTS / "roles" / "perception.md").read_text(encoding="utf-8")
    assert "look for it yourself" in shared and "never\n   in `robot.wait` loops" in shared
    assert "end the cell with\n   `wait_inbox(timeout=30)`" in shared
    for call in ("shared(", "say(", "claim(", "finish"):
        assert call in m, call
    for call in ("share(", "say(", "give(", "alert(", "wait_inbox("):
        assert call in p, call
    assert "Do not call `finish`" in p and "second viewpoint" in p




def test_the_idle_time_in_the_prompt_is_the_boards():
    from coact.board import IDLE_S

    text = (PROMPTS / "coact.md").read_text(encoding="utf-8")
    assert f"still and empty for {IDLE_S:.0f} s" in text and f"stood still and empty for {IDLE_S:.0f} s goes home" in text
