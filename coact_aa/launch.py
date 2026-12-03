"""How an ActiveArena episode runs on HexaShell without changing HexaShell (``third_party/hexashell`` is
read-only): the two places where HexaShell expects its own package, and what is put in their stead.

- The simulator server: :class:`hexashell.benches.session.SimServer` only starts modules under
  ``hexashell.benches.`` and puts only HexaShell on the server's path.  :class:`SimServer` here also takes
  ``coact_aa.server`` and puts this repository first on the path (:func:`server_env`); a warm server is
  :mod:`coact_aa.daemon`, which takes the same ``hello``.
- The cell worker: :class:`hexashell.kernel.host.Kernel` only takes proxy modules under ``hexashell.``
  (:class:`Kernel` here also takes ``coact_aa.proxy``; :func:`use_kernel` makes it the one episodes start),
  and the worker runs ``python -I`` with HexaShell's root as its only extra path entry
  (``hexashell.kernel.host.ROOT``) and imports the session's proxy module from there.  :func:`worker_root`
  makes a folder with ``hexashell`` and ``coact_aa`` linked side by side, and :func:`use_worker_root` makes
  it the kernel's root, so the worker imports :mod:`coact_aa.proxy` (the robot with ``head``).  The
  worker confines itself after those imports, as before (its read-only paths follow the links).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import hexashell
from hexashell.benches import session as bench_session

ROOT = Path(__file__).resolve().parents[1]
#: HexaShell's checkout, where Python imports it from (this repository's third_party/hexashell, or DAPM-Bench's)
HEXASHELL_ROOT = Path(hexashell.__file__).parent.parent
#: the module prefixes a simulator server may come from
SERVER_PREFIXES = ("hexashell.benches.", "coact_aa.")
_hexashell_server_env = bench_session.server_env


def check_server_module(module: str) -> str:
    if not module.startswith(SERVER_PREFIXES) or not all(p.isidentifier() for p in module.split(".")):
        raise ValueError(f"not a simulator server module: {module!r}")
    return module


def server_env(env_file: str | None, egl_device: str | None) -> dict[str, str]:
    """HexaShell's server environment (no Python settings, no credentials, the benchmark's ``export`` lines,
    the GPU), with this repository and HexaShell on the path."""
    env = _hexashell_server_env(env_file, egl_device)
    env["PYTHONPATH"] = f"{ROOT}:{HEXASHELL_ROOT}"
    return env


class SimServer(bench_session.SimServer):
    """HexaShell's SimServer for a server module of this repository."""

    def __init__(self, module: str, python: str, *, env_file: str | None = None, egl_device: str | None = None,
                 log_path: Path | None = None, timeout_s: float = 900.0, address: str | None = None):
        # the parent checks the module against its own prefix: give it one it takes, then ours
        super().__init__("hexashell.benches.robotwin.server", python, env_file=env_file, egl_device=egl_device,
                         log_path=log_path, timeout_s=timeout_s, address=address)
        self.module = check_server_module(module)

    def start(self) -> None:
        saved = bench_session.server_env
        bench_session.server_env = server_env  # what the parent's start() calls
        try:
            super().start()
        finally:
            bench_session.server_env = saved


#: the proxy modules a cell worker may import besides HexaShell's
PROXY_MODULES = ("coact_aa.proxy",)


def kernel_class():
    from hexashell.kernel import host

    class Kernel(host.Kernel):
        """HexaShell's cell kernel, for a proxy module of this repository too."""

        def __init__(self, workspace, dispatch, *, proxy: str = host.DEFAULT_PROXY, **kwargs):
            ours = proxy in PROXY_MODULES
            super().__init__(workspace, dispatch, proxy=host.DEFAULT_PROXY if ours else proxy, **kwargs)
            self.proxy = proxy

    return Kernel


def use_kernel() -> None:
    """Make the episodes of this process start their cell kernel as :func:`kernel_class` makes it."""
    from hexashell.runtime import episode

    if not getattr(episode.Kernel, "coact_aa", False):
        kernel = kernel_class()
        kernel.coact_aa = True
        episode.Kernel = kernel


def worker_root(where: str | Path | None = None) -> Path:
    """A folder holding links to the ``hexashell`` and ``coact_aa`` packages (made once, kept)."""
    folder = Path(where) if where else Path(tempfile.gettempdir()) / f"coact-aa-worker-root-{os.getuid()}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, target in (("hexashell", HEXASHELL_ROOT / "hexashell"), ("coact_aa", ROOT / "coact_aa")):
        link = folder / name
        if link.is_symlink() and Path(os.readlink(link)) == target:
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target, target_is_directory=True)
    return folder


def use_worker_root(where: str | Path | None = None) -> Path:
    """Make the cell worker import from :func:`worker_root` (for this process's episodes)."""
    from hexashell.kernel import host

    host.ROOT = worker_root(where)
    return host.ROOT
