"""python -m coact.bench: the benchmark's evaluator, with CoAct's pair named as the agent "coact"."""

import shlex


def test_the_pair_is_named_as_an_agent_of_the_evaluator(monkeypatch):
    import coact.bench as cli

    seen = {}
    monkeypatch.setattr(cli, "_evaluator", lambda: type("C", (), {"main": staticmethod(lambda argv: seen.setdefault("argv", argv) and 0)}))
    cli.main(["--tasks", "demo", "--methods", "coact", "hexashell", "--out", "r", "--set", "api_base=http://x/v1"])
    argv = seen["argv"]
    assert argv[:6] == ["--tasks", "demo", "--methods", "coact", "hexashell", "--out"]
    name, _, cmd = argv[argv.index("--agent") + 1].partition("=")
    parts = shlex.split(cmd)
    assert name == "coact" and parts[1:3] == ["-m", "coact.run_pair"]
    for field in ("{task}", "{seed}", "{socket}", "{out}"):
        assert field in parts
    assert parts[-2:] == ["--set", "api_base=http://x/v1"]
    assert argv[-2:] == ["--set", "api_base=http://x/v1"]          # the built-in baseline gets the settings too


def test_the_evaluator_is_the_benchmarks():
    import coact.bench as cli

    assert hasattr(cli._evaluator(), "BUILTIN")
