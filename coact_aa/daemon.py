"""A warm ActiveArena server: one process serves one episode after another.

    python -m coact_aa.daemon [MODULE] SOCKET [--max-episodes N] [--idle-s S]

HexaShell's warm server (:mod:`hexashell.benches.daemon`: the ``hello`` naming the module and the
episode's log, then the episode's requests until ``close``), for a server module of this repository
(``coact_aa.server`` by default), which HexaShell's own daemon refuses.  Runs in ActiveArena's Python;
an episode plays on it with ``--sim-socket SOCKET``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import socket
import sys
import time

from hexashell.benches.daemon import episode, listen

SERVER_PREFIXES = ("hexashell.benches.", "coact_aa.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coact_aa.daemon", description=__doc__.splitlines()[0])
    ap.add_argument("module", nargs="?", default="coact_aa.server")
    ap.add_argument("socket")
    ap.add_argument("--max-episodes", type=int, default=0, help="end after this many episodes (0: never)")
    ap.add_argument("--idle-s", type=float, default=0.0, help="end after this long without an episode (0: never)")
    args = ap.parse_args(argv)
    if not args.module.startswith(SERVER_PREFIXES) or not all(p.isidentifier() for p in args.module.split(".")):
        ap.error(f"not a simulator server module: {args.module!r}")
    t0 = time.time()
    mod = importlib.import_module(args.module)
    prepare = getattr(mod, "prepare", None)
    if prepare is not None:
        prepare()
    server = mod.Server()
    server.warm = True
    listener = listen(args.socket)
    listener.settimeout(args.idle_s if args.idle_s > 0 else None)
    print(f"{time.strftime('%F %T')} warm server {args.module} pid {os.getpid()} ready on {args.socket} "
          f"after {time.time() - t0:.1f} s", flush=True)
    number = 0
    try:
        while not args.max_episodes or number < args.max_episodes:
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                print(f"{time.strftime('%F %T')} no episode for {args.idle_s:.0f} s: ending", flush=True)
                break
            t1 = time.time()
            with conn:
                how = episode(conn, server, args.module, number + 1)
            if how is not None:
                number += 1
                print(f"{time.strftime('%F %T')} episode {number}: {how} after {time.time() - t1:.0f} s", flush=True)
    finally:
        listener.close()
        with contextlib.suppress(OSError):
            os.unlink(args.socket)
    return 0


if __name__ == "__main__":
    sys.exit(main())
