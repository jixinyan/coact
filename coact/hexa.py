"""CoAct's prompt files, on top of the harness's real-time copy of HexaShell's prompt
(:func:`dapm_bench.harness.hexa.realtime_prompt_dir`): the shared calls and rules (97, before the real-time
note) and the agent's role (99)."""

from __future__ import annotations

from pathlib import Path

from dapm_bench.harness.hexa import realtime_prompt_dir as _realtime_prompt_dir

PROMPTS = Path(__file__).resolve().parent / "prompts"
ROLES = ("manipulator", "perception")


def role_files(role: str) -> dict[str, Path]:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, not {role!r}")
    return {"97_coact.md": PROMPTS / "coact.md", "99_role.md": PROMPTS / "roles" / f"{role}.md"}


def realtime_prompt_dir(out: Path, role: str | None = None, realtime: bool = True) -> Path:
    """The harness's prompt folder for one CoAct agent (no role: the harness's own)."""
    return _realtime_prompt_dir(out, role_files(role) if role else None, realtime=realtime)
