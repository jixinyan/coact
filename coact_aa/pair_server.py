"""One ActiveArena episode shared by two connections, for CoAct's two agents on the S1:
``python -m coact_aa.pair_server SOCKET [--out DIR] [--join-s 0.15]`` (ActiveArena's Python).

The agents' sessions connect as to a warm server (HexaShell's ``hello`` on the socket). The first ``open``
builds the episode and gives that connection every part; the second joins it (same task and seed). A
connection moves only the parts it holds (``claim`` with exactly those parts: ``left``, ``right``, ``head``):
each ``act`` sends the 19 targets of the wire (:mod:`.protocol`), the server keeps the held parts' and leaves the
rest at their holders' last targets. The torso stays where it started.

ActiveArena's world moves only when acted on and its budget counts steps (``take_action`` calls), so the
server does not run a clock: an ``act`` is one step. When both connections are moving (each acted within
``MOVING_S``), an ``act`` waits up to ``join_s`` for the other's, and one step carries both: two arms moving at
once cost the budget what one agent moving both would.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from . import protocol as P

#: the parts a connection may hold, as slices of the wire's 19 targets (the torso, index 18, is held by none)
PARTS = {"left": slice(P.LEFT_ARM.start, P.LEFT_GRIP + 1), "right": slice(P.RIGHT_ARM.start, P.RIGHT_GRIP + 1),
         "head": slice(P.HEAD_YAW, P.HEAD_PITCH + 1)}
#: a connection whose last act is this recent (wall seconds) is moving: the partner's act waits for its next
MOVING_S = 1.0


class Refused(Exception):
    """A request the server will not carry out (the client gets the reason)."""


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def start_targets(proprio: dict) -> np.ndarray:
    """The 19 targets that hold the robot where it is."""
    return np.asarray(P.pack_action(left=proprio["left"]["joints"], left_grip=proprio["left"]["gripper"],
                                    right=proprio["right"]["joints"], right_grip=proprio["right"]["gripper"],
                                    head=proprio["head"][:2], torso=float(np.asarray(proprio["torso"])[0])), float)


class PairServer:
    def __init__(self, sim, *, join_s: float = 0.15, out_dir: Path | None = None):
        self.sim = sim
        self.join_s = float(join_s)
        self.out_dir = Path(out_dir) if out_dir else None
        self.cv = threading.Condition()       # every simulator call and every change below happens under it
        self.owners: dict[str, int | None] = {p: None for p in PARTS}
        self.targets: np.ndarray | None = None
        self.key: tuple[str, int] | None = None
        self.facts: dict = {}
        self.open_conns: set[int] = set()
        self.seen_conns: set[int] = set()
        self.lost: dict[int, list[str]] = {}
        self.last_act: dict[int, float] = {}
        self.waiting: set[int] = set()
        self.step_no = 0
        self.merged = 0                       # steps that carried an act of each connection
        self.events: list[dict] = []
        self.finished = threading.Event()
        self.t0 = time.time()

    def _event(self, conn: int, op: str, **data) -> None:
        self.events.append({"wall": round(time.time() - self.t0, 3), "conn": conn, "op": op, **_plain(data)})

    # -- requests ----------------------------------------------------------------------------------------------
    def handle(self, conn: int, op: str, args: dict) -> dict:
        if op in ("hello", "ping"):
            return {"pid": os.getpid()}
        if op == "open":
            return self._open(conn, args)
        with self.cv:
            if self.key is None or conn not in self.open_conns:
                raise Refused(f"no episode: send open first (got {op!r})")
        if op == "act":
            return self._act(conn, args.get("action"))
        if op == "claim":
            return self._claim(conn, list(args.get("arms") or []))
        if op == "close":
            self._close(conn)
            return {}
        with self.cv:
            if op in ("state", "clock"):
                return {"proprio": self.sim.proprio()}
            if op == "links":
                return {"poses": self.sim.link_poses(list(args.get("names") or []))}
            if op == "observe":
                try:
                    return {"obs": self.sim.observe(args.get("cams"), robot_mask=bool(args.get("robot_mask", True)),
                                                    depth=bool(args.get("depth", True)),
                                                    parts=bool(args.get("parts", False)))}
                except ValueError as exc:
                    raise Refused(str(exc)) from None
        raise Refused(f"unknown operation {op!r}")

    def status(self) -> dict:
        with self.cv:
            return self.sim.status() if self.key is not None else {}

    def take_lost(self, conn: int) -> list[str]:
        with self.cv:
            return self.lost.pop(conn, [])

    def _open(self, conn: int, args: dict) -> dict:
        task, seed = str(args.get("task")), int(args.get("seed"))
        with self.cv:
            if self.key is None:
                t0 = time.time()
                try:
                    self.facts = self.sim.open(task, seed, config=args.get("config") or P.DEFAULT_CONFIG,
                                               wrist=bool(args.get("wrist", True)),
                                               instruction_type=args.get("instruction_type"), video=args.get("video"))
                except ValueError as exc:
                    raise Refused(str(exc)) from None
                self.key = (task, seed)
                self.targets = start_targets(self.sim.proprio())
                self.owners = {p: conn for p in PARTS}       # the first connection holds everything at first
                self.facts = {**self.facts, "setup_s": round(time.time() - t0, 2)}
            elif self.key != (task, seed):
                raise Refused(f"this server runs {self.key[0]} seed {self.key[1]}, not {task} seed {seed}")
            self.open_conns.add(conn)
            self.seen_conns.add(conn)
            self._event(conn, "open", task=task, seed=seed)
            return {"facts": self.facts, "start": self.sim.proprio()}

    def _claim(self, conn: int, parts: list[str]) -> dict:
        bad = [p for p in parts if p not in PARTS]
        if bad:
            raise Refused(f"unknown part(s) {bad}: use {list(PARTS)}")
        with self.cv:
            for p in PARTS:
                holder = self.owners[p]
                if p in parts:
                    if holder is not None and holder != conn:
                        self.lost.setdefault(holder, []).append(p)
                    self.owners[p] = conn
                elif holder == conn:
                    self.owners[p] = None
            self._event(conn, "claim", parts=parts, owners=dict(self.owners))
            return {"owners": {**self.owners, "self": conn}}

    def _act(self, conn: int, action) -> dict:
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.size != P.ACTION_DIM or not np.all(np.isfinite(a)):
            raise Refused(f"an action is {P.ACTION_DIM} finite numbers (see coact_aa.protocol)")
        with self.cv:
            for p, sl in PARTS.items():
                if self.owners[p] == conn:
                    self.targets[sl] = a[sl]
            self.waiting.add(conn)
            mine = self.step_no
            deadline = time.monotonic() + self.join_s
            while self.step_no == mine:
                now = time.monotonic()
                late = [c for c in self.open_conns if c != conn and c not in self.waiting
                        and now - self.last_act.get(c, -1e9) < MOVING_S]
                if not late or now >= deadline:
                    if len(self.waiting) > 1:
                        self.merged += 1
                    self.sim.act(self.targets.copy())
                    self.step_no += 1
                    self.waiting.clear()
                    self.cv.notify_all()
                    break
                self.cv.wait(deadline - now)
            self.last_act[conn] = time.monotonic()
            return {"proprio": self.sim.proprio()}

    def _close(self, conn: int) -> None:
        with self.cv:
            if conn not in self.open_conns:
                return
            self.open_conns.discard(conn)
            for p in PARTS:
                if self.owners[p] == conn:
                    self.owners[p] = None
            self.waiting.discard(conn)
            self.cv.notify_all()
            self._event(conn, "close")
            last = not self.open_conns
        if last:
            self._finish()

    def _finish(self) -> None:
        if self.finished.is_set():
            return
        with self.cv:
            status = dict(self.sim.status())
            result = {"task": self.key[0], "seed": self.key[1], **status, "steps_merged": self.merged,
                      "connections": len(self.seen_conns), "wall_total_s": round(time.time() - self.t0, 2)}
            if self.out_dir is not None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                (self.out_dir / "result.json").write_text(json.dumps(_plain(result), indent=2))
                with open(self.out_dir / "events.jsonl", "w", encoding="utf-8") as f:
                    for e in self.events:
                        f.write(json.dumps(e) + "\n")
            try:
                self.sim.close()
            finally:
                self.finished.set()


# -- the socket --------------------------------------------------------------------------------------------------
def serve_connection(server: PairServer, sock: socket.socket, conn: int) -> None:
    from hexashell.benches import wire

    try:
        while True:
            try:
                request = wire.recv(sock)
            except wire.WireError:
                break
            op = str(request.get("op", ""))
            t0 = time.time()
            try:
                reply = {"ok": True, **server.handle(conn, op, request.get("args") or {})}
            except Refused as exc:
                reply = {"ok": False, "kind": "refused", "error": str(exc)}
            except Exception as exc:  # noqa: BLE001 - reported to the client
                reply = {"ok": False, "kind": "crash", "error": f"{type(exc).__name__}: {exc}",
                         "trace": traceback.format_exc()[-6000:]}
            reply["status"] = server.status() if op not in ("hello", "ping") else {}
            lost = server.take_lost(conn)
            if lost:
                reply["lost"] = lost
            reply["seconds"] = round(time.time() - t0, 3)
            try:
                wire.send(sock, reply)
            except wire.WireError:
                break
            if op == "close":
                break
    finally:
        sock.close()
        server._close(conn)            # a dropped connection counts as closed


def serve(socket_path: str, server: PairServer) -> None:
    """Serve one episode; returns once every connection that opened it has closed."""
    import itertools

    path = Path(socket_path)
    path.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(8)
    listener.settimeout(0.2)
    ids = itertools.count(1)
    threads = []
    print(f"{time.strftime('%F %T')} pair server pid {os.getpid()} ready on {socket_path}", flush=True)
    try:
        while not server.finished.is_set():
            try:
                sock, _ = listener.accept()
            except socket.timeout:
                continue
            sock.settimeout(None)
            t = threading.Thread(target=serve_connection, args=(server, sock, next(ids)), daemon=True)
            t.start()
            threads.append(t)
    finally:
        listener.close()
        path.unlink(missing_ok=True)
        for t in threads:
            t.join(timeout=120)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m coact_aa.pair_server", description=__doc__.splitlines()[0])
    ap.add_argument("socket")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--join-s", type=float, default=0.15)
    args = ap.parse_args(argv)
    out = args.out.resolve() if args.out else None      # before prepare(): ActiveArena's code changes the folder
    from .server import prepare

    prepare()
    from .sim import AASim

    serve(args.socket, PairServer(AASim(), join_s=args.join_s, out_dir=out))


if __name__ == "__main__":
    main()
