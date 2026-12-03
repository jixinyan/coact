"""coact_aa.coact_session: the pair prompt, the parts each agent claims, and the head refused to the Manipulator."""

import pytest

from coact_aa.coact_session import HEAD_HOLDER, CoactAASession, pair_prompt_dir


def test_the_pair_prompt_is_activearenas_with_coacts_calls_the_sharing_note_and_the_role(tmp_path):
    target = pair_prompt_dir(tmp_path, "perception")
    names = sorted(p.name for p in target.glob("*.md"))
    assert names[:2] == ["01_rules.md", "02_world.md"]
    assert names[-3:] == ["97_coact.md", "98_pair.md", "99_role.md"]
    assert "Perception" in (target / "99_role.md").read_text()
    assert "robot.head()" in (target / "98_pair.md").read_text()
    with pytest.raises(ValueError):
        pair_prompt_dir(tmp_path, "observer")


def _session(agent):
    s = object.__new__(CoactAASession)
    s.agent = agent
    return s


def test_the_head_goes_with_the_perception_agents_claims_only():
    assert _session(HEAD_HOLDER)._claim_parts({"right"}) == ["right", "head"]
    assert _session("manipulator")._claim_parts({"left", "right"}) == ["left", "right"]


def test_the_manipulator_may_not_turn_the_head():
    from hexashell.kernel.host import CallFailed

    with pytest.raises(CallFailed, match="the head is the perception agent's"):
        _session("manipulator").dispatch("head", (), {"pitch": 10})
