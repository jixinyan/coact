"""The ActiveArena simulator server: ``python -m coact_aa.server <fd>`` (or warm: ``python -m coact_aa.daemon``).

Started by the episode side (:class:`coact_aa.session.AASession`, through :class:`coact_aa.launch.SimServer`)
with one end of a socket pair as file descriptor ``fd``, in ActiveArena's Python environment.  It speaks
HexaShell's simulator protocol (:mod:`hexashell.benches.wire` messages answered by
:func:`hexashell.benches.armserver.serve`), as HexaShell's RoboTwin server does:

- ``open(task, seed, config='info_gathering_demo', wrist=True)``: build the episode; replies with its facts
  and the robot's start readings;
- ``act(action)``: one step, 19 absolute targets (:mod:`.protocol`); replies with the robot's readings;
- ``observe(cams, robot_mask, depth, parts)``: render cameras;
- ``state``, ``links(names)``, ``ping``, ``close``.

Every reply carries the episode status (step, horizon, success, over, and failure when the task's own
failure check ended it).  The GPU that renders is ``$HEXA_EGL_DEVICE`` (an nvidia-smi index), made the only
CUDA device before SAPIEN is imported.
"""

from __future__ import annotations

import os
import socket
import sys
import time


def prepare() -> None:
    """Before SAPIEN is imported: the GPU, the Vulkan driver, ActiveArena on the path."""
    gpu = os.environ.get("HEXA_EGL_DEVICE", "").strip()
    if gpu:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # nvidia-smi's numbering
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    for icd in ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"):
        if os.path.exists(icd):
            os.environ.setdefault("VK_ICD_FILENAMES", icd)
            break
    os.environ.setdefault("ACTIVEARENA_DEBUG_TIMING", "0")
    os.environ.setdefault("ACTIVEARENA_SKIP_RENDER_TEST", "1")
    from .sim import ensure_path

    ensure_path()


class Server:
    #: ActiveArena's evaluation empties SAPIEN's cache of meshes and textures every clear_cache_freq (5) episodes
    clear_cache_every = 5

    def __init__(self):
        from .sim import AASim

        self.sim = AASim()
        self.warm = False
        self.closed = 0

    def handle(self, op: str, args: dict) -> dict:
        from hexashell.benches.armserver import Refused

        if op == "ping":
            return {"pid": os.getpid()}
        if op == "open":
            try:
                return self.open(**args)
            except ValueError as exc:
                raise Refused(str(exc)) from None
        if op == "close":
            if self.sim.env is not None:
                self.closed += 1
                self.sim.close(clear_cache=not self.warm or self.closed % self.clear_cache_every == 0)
            return {}
        if self.sim.env is None:
            raise Refused("no episode: send open first")
        if op == "act":
            try:
                self.sim.act(args["action"])
            except ValueError as exc:
                raise Refused(str(exc)) from None
            return {"proprio": self.sim.proprio()}
        if op == "state":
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
        return self.sim.status()

    def open(self, task: str, seed: int, config: str | None = None, wrist: bool = True,
             instruction_type: str | None = None, video: str | None = None) -> dict:
        from . import protocol as P

        t0 = time.time()
        facts = self.sim.open(str(task), int(seed), config=config or P.DEFAULT_CONFIG, wrist=bool(wrist),
                              instruction_type=instruction_type, video=video)
        return {"facts": facts, "start": self.sim.proprio(), "seconds": round(time.time() - t0, 2)}


def main(argv: list[str]) -> None:
    prepare()
    from hexashell.benches.armserver import serve

    sock = socket.socket(fileno=int(argv[0]))
    try:
        serve(sock, Server())
    finally:
        sock.close()


if __name__ == "__main__":
    main(sys.argv[1:])
