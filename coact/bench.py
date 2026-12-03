"""CoAct on DAPM-Bench: the benchmark's evaluator (its experiments/compare.py), with CoAct's pair as the agent "coact".

    python -m coact.bench --tasks demo --tiers easy hard --seeds-per 3 --methods coact hexashell \\
        --gpus 0 --parallel 3 --out results/coact [--set api_base=URL --set api_key_file=FILE]

``--set`` items (HexaShell settings: the model's endpoint, its key file, ...) go to both of the pair's agents and to
the built-in single-agent baseline; every other option is the evaluator's.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import sys


def _evaluator():
    from dapm_bench.harness.hexa import ROOT

    spec = importlib.util.spec_from_file_location("compare", ROOT / "experiments" / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def agent_cmd(sets: list[str]) -> str:
    """The pair's command, with the evaluator's per-job fields left for it to fill in."""
    cmd = [shlex.quote(sys.executable), "-m", "coact.run_pair", "--task", "{task}", "--seed", "{seed}",
           "--sim-socket", "{socket}", "--out", "{out}"]
    for item in sets:
        cmd += ["--set", shlex.quote(item)]
    return " ".join(cmd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args, rest = ap.parse_known_args(argv)
    sets = [x for item in args.set for x in ("--set", item)]
    return _evaluator().main(rest + ["--agent", f"coact={agent_cmd(args.set)}"] + sets)


if __name__ == "__main__":
    sys.exit(main())
