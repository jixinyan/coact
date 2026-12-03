"""What lets HexaShell, unmodified, run an episode whose modules live in coact_aa: the simulator server's
environment and module check, and the cell worker's import root."""

import subprocess
import sys

import pytest

from conftest import HEXASHELL, ROOT

from coact_aa import launch


def test_server_module_check_takes_ours_and_hexashell_benches():
    assert launch.check_server_module("coact_aa.server") == "coact_aa.server"
    assert launch.check_server_module("hexashell.benches.robotwin.server") == "hexashell.benches.robotwin.server"
    for bad in ("os", "coact_aa.server; rm", "coact.board"):
        with pytest.raises(ValueError):
            launch.check_server_module(bad)


def test_server_env_has_both_roots_and_no_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("PYTHONHOME", "/nowhere")
    env = launch.server_env(None, "3")
    assert env["PYTHONPATH"].split(":")[:2] == [str(ROOT), str(HEXASHELL)]
    assert env["HEXA_EGL_DEVICE"] == "3"
    assert "OPENAI_API_KEY" not in env and "PYTHONHOME" not in env


def test_worker_root_imports_hexashell_and_our_proxy_in_isolated_mode(tmp_path):
    root = launch.worker_root(tmp_path / "wr")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import hexashell.robot.proxy, coact_aa.proxy; "
            "print(coact_aa.proxy.Robot.head.__name__)")
    out = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(root)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "head"
    # made again in the same place: the same links
    assert launch.worker_root(tmp_path / "wr") == root


def test_daemon_refuses_a_module_outside_the_benches():
    from coact_aa import daemon

    with pytest.raises(SystemExit):
        daemon.main(["os", "/tmp/never.sock"])


def test_kernel_takes_our_proxy_once_installed(tmp_path):
    from hexashell.runtime import episode

    launch.use_kernel()
    kernel = episode.Kernel(tmp_path / "ws", lambda *a: None, proxy="coact_aa.proxy")
    assert kernel.proxy == "coact_aa.proxy"
    with pytest.raises(ValueError):
        episode.Kernel(tmp_path / "ws", lambda *a: None, proxy="os.path")
