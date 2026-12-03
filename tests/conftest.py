"""Test setup: this checkout, DAPM-Bench (third_party/dapm-bench) and HexaShell (inside it) are importable."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party" / "dapm-bench"
HEXASHELL = BENCH / "third_party" / "hexashell"
for path in (ROOT, BENCH, HEXASHELL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
