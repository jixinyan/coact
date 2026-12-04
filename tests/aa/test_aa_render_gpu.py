"""RENDER_GPU reaches ActiveArena's server and episode side as the card they render on."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_render_gpu_sets_the_runtime_card():
    base = {k: v for k, v in os.environ.items() if k not in ("HEXA_EGL_DEVICE", "HEXASHELL_EGL_DEVICE")}
    code = "import os, coact_aa; print(os.environ.get('HEXA_EGL_DEVICE'), os.environ.get('HEXASHELL_EGL_DEVICE'))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**base, "RENDER_GPU": "6"},
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "6 6"
