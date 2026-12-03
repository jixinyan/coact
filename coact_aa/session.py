"""An ActiveArena episode: the simulator server, the robot calls, the task card and the verdict.

The server (:mod:`.server`) runs in ActiveArena's Python environment; :class:`AASession` starts it (through
:class:`.launch.SimServer`), opens the episode (task, seed), builds the S1's model from the URDF the server
names (:class:`.rig.S1Model`, checked against the arms' poses the server reports) and answers the cells'
robot calls through :class:`.host.S1Host`.  The system prompt is :file:`coact_aa/prompts/`.  Records:
``server.log`` (the server's output), ``s1_arms_*.urdf`` (the arms as HexaShell drives them) next to the
usual files; ``states.jsonl`` has one line per step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from hexashell.benches.armhost import describe
from hexashell.benches.robotwin.host import closing_yaw
from hexashell.benches.session import BenchSession
from hexashell.motion.driver import display_angles
from hexashell.motion.ik import speed_named
from hexashell.runtime.session import Attach

from . import protocol as P
from .host import S1Host, readings
from .launch import SimServer
from .rig import S1Model

PROMPTS = Path(__file__).resolve().parent / "prompts"
CAMERA_WORDS = {"head": "on the robot's head, turned with robot.head()",
                "left_wrist": "on the left hand, looking along its fingers",
                "right_wrist": "on the right hand, looking along its fingers"}
#: the arms' flange from the model and from the simulator may differ by this much (m) at the start
MODEL_TOL_M = 0.002


def view_axis(camera_pose_gl: np.ndarray, link_pose: np.ndarray) -> np.ndarray:
    """The head camera link's axis (in the link's frame) that its picture looks along: the camera's -z (an
    OpenGL camera pose), among the link's six signed axes the closest to it."""
    look = -np.asarray(camera_pose_gl, float)[:3, 2]
    axes = np.vstack([np.eye(3), -np.eye(3)])
    world = axes @ np.asarray(link_pose, float)[:3, :3].T
    return axes[int(np.argmax(world @ look))]


def video_path(rec_dir) -> str:
    """Where the simulator writes the episode's video: absolute, as the simulator's process works in ActiveArena's
    checkout, not here."""
    return str((Path(rec_dir) / "video.mp4").resolve())


class AASession(BenchSession):
    bench = "activearena"
    proxy = "coact_aa.proxy"
    server_module = "coact_aa.server"
    #: the first ray-traced picture of a process can take minutes on a busy machine
    server_timeout_s = 1800.0

    def __init__(self, info: dict[str, Any], *, python: str, env_file: str | None = None,
                 egl_device: str | None = None):
        super().__init__(info, python=python, env_file=env_file, egl_device=egl_device)
        self.task = P.check_task(str(info["task_name"]))
        self.seed = int(info["eval_seed"])
        self.config = str(info.get("task_config") or P.DEFAULT_CONFIG)
        self.wrist = bool(info.get("wrist", True))
        self.rec = None
        self.host: S1Host | None = None
        self.model: S1Model | None = None
        self.facts: dict[str, Any] = {}
        self.first: dict[str, np.ndarray] = {}

    # -- names -----------------------------------------------------------------------------------
    def prompt_folder(self) -> str:
        return str(PROMPTS)  # an absolute folder: HexaShell joins it to its prompts/ and gets it back

    def record_name(self) -> str | None:
        return f"{self.task}_s{self.seed}"

    def labels(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed}

    # -- lifetime ------------------------------------------------------------------------------
    def start_server(self, log_path: Path | None) -> None:
        self.server = SimServer(self.server_module, self.python, env_file=self.env_file, egl_device=self.egl_device,
                                log_path=log_path, timeout_s=self.server_timeout_s, address=self.sim_socket)
        self.server.start()

    def open(self, settings, rec, attach: Attach) -> None:
        self.rec = rec
        self.start_server(Path(rec.dir) / "server.log")
        opened = self.call("open", task=self.task, seed=self.seed, config=self.config, wrist=self.wrist,
                           video=video_path(rec.dir))
        self.facts = dict(opened["facts"])
        rec.event({"kind": "sim_open", **{k: v for k, v in opened.items() if k not in ("ok", "status", "start")},
                   **self.server_facts()})
        self.model = self._model(opened)
        self._log_state(0, opened["start"], None)
        scene = self._scene(settings)
        self.host = S1Host(self, opened, self.model, scene=scene, log=rec.event, attach=attach,
                           on_step=self._log_state, speed=speed_named(settings.motion))
        self.perception = scene is not None
        self.first = self.host.pictures()

    def _model(self, opened: dict) -> S1Model:
        """The S1's model, its head camera's line of sight and its arms checked against the simulator."""
        facts, start = self.facts, opened["start"]
        root = np.asarray(facts["root_pose"], float)
        model = S1Model(facts["urdf"], root, readings(start), workdir=Path(self.rec.dir))
        links = self.call("links", names=[model.camera_link, *P.ARM_TIPS.values()])["poses"]
        obs = self.call("observe", cams=["head"], robot_mask=False, depth=False, parts=False)["obs"]
        if model.camera_link in links:
            model.view_axis = view_axis(obs["cameras"]["head"]["pose"], links[model.camera_link])
        check = {}
        for arm in P.ARMS:
            want = np.asarray(start[arm]["tip"], float)
            got = model.link_pose(P.ARM_TIPS[arm])
            check[arm] = round(float(np.linalg.norm(got[:3, 3] - want[:3, 3])), 5)
        self.rec.event({"kind": "s1_model", "urdf": str(model.urdf), "view_axis": model.view_axis.tolist(),
                        "tip_error_m": check, "head_view": model.view_angles()})
        bad = {a: e for a, e in check.items() if e > MODEL_TOL_M}
        if bad:
            self.errors.append(f"the S1 model is off the simulator's arms by {bad} m at the start")
        return model

    def _scene(self, settings):
        if not settings.sam3_url:
            return None
        try:
            from hexashell.vision.rgbd import DepthScene

            cams = [c for c in P.CAMERAS if c in self.facts.get("cameras", P.CAMERAS)]
            from hexashell.benches.armhost import camera_checker

            check = camera_checker(cams, {"left": "left_wrist", "right": "right_wrist"})
            return DepthScene(settings.sam3_url, cams=cams, check_cam=check, log=self.rec.event,
                              closing_yaw=closing_yaw)
        except Exception as exc:  # noqa: BLE001 - run without perception, and say so
            self.errors.append(f"perception unavailable: {exc}")
            self.rec.event({"kind": "perception_unavailable", "error": str(exc)})
            return None

    def close(self) -> None:
        if self.host is not None and self.host.scene is not None:
            try:
                self.host.scene.close()
            except Exception:  # noqa: BLE001
                pass
        super().close()

    # -- during the episode ----------------------------------------------------------------------
    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        return self.host.dispatch(name, args, kwargs)

    @property
    def instruction(self) -> str | None:
        return self.facts.get("instruction")

    def over_reason(self) -> str:
        if self.status.get("failure") and not self.failure:
            return f"the task's own check failed ({self.status['failure']}); the episode is over"
        return describe(self.status, finished=self.finished, failure=self.failure)

    def over_text(self) -> str:
        return f"The episode is over: {self.over_reason()}."

    def frames(self) -> dict[str, np.ndarray]:
        if self.failure or self.host is None:
            return {}
        try:
            views = self.host.cached_views()
            if "head" not in views:
                views.update(self.host.views(["head"]))
            return {cam: v.image for cam, v in views.items()}
        except Exception as exc:  # noqa: BLE001 - a record, not worth the episode
            self.rec.event({"kind": "frames_failed", "error": str(exc)})
            return {}

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first[cam]) for cam in P.CAMERAS if cam in self.first]

    def card(self, settings) -> tuple[str, dict]:
        host = self.host
        f = self.facts
        pitch, yaw = host.head_angles()
        lines = ["# Task card", "",
                 f"Instruction (from the benchmark; it is authoritative): {self.instruction!r}",
                 f"Task: {self.task} (ActiveArena, {P.CATEGORY_NAMES[P.category(self.task)]})",
                 f"Step budget: {self.step_limit or P.step_limit(self.task)} steps for the whole episode (used so far: "
                 f"{self.step or 0}). The episode ends by itself the moment the task is done.",
                 f"Table top: z = {host.table_z:.3f} ({f.get('table', {}).get('shape', 'rect')} table).",
                 f"Head camera: pitch {pitch:.0f} yaw {yaw:.0f} (robot.head(pitch=, yaw=) turns it).",
                 "Start pose of each arm (robot.home() returns to it):"]
        for arm in host.rig.arms:
            pose = host.driver.start_pose[arm]
            p, y, r = (round(v) + 0 for v in display_angles(pose[:3, :3]))
            xyz = ", ".join(f"{v:.3f}" for v in pose[:3, 3])
            lines.append(f"- {arm}: grasp point ({xyz}), pitch {p} yaw {y} roll {r}, gripper "
                         f"{host.start_grippers[arm]:.2f}")
        shown = [c for c in P.CAMERAS if c in self.first]
        words = "; ".join(f"{c} ({CAMERA_WORDS[c]})" for c in shown)
        lines.append(f"Pictures 1-{len(shown)} below: {words}, at the start; they stay in the conversation.")
        used = {"task": self.task, "category": P.category(self.task), "table_z": host.table_z, "head": [pitch, yaw]}
        return "\n".join(lines) + "\n", used

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        f = self.facts
        return {"task": self.task, "seed": self.seed, "category": f.get("category"), "config": self.config,
                "seed_part": f.get("seed_part"), "instruction": self.instruction,
                "instruction_from": f.get("instruction_from"), "failure_check": self.status.get("failure"),
                "setup_s": f.get("setup_s")}

    # -- records ---------------------------------------------------------------------------------
    def _log_state(self, seq: int, proprio: dict, action) -> None:
        record: dict[str, Any] = {"seq": seq, "step": self.step}
        for arm in P.ARMS:
            a = proprio[arm]
            tip = np.asarray(a["tip"], float)
            record[arm] = {"joints": [round(float(v), 5) for v in np.asarray(a["joints"], float)],
                           "wrist_xyz": [round(float(v), 5) for v in tip[:3, 3]],
                           "gripper": round(float(a["gripper"]), 4)}
        record["head"] = [round(float(v), 5) for v in np.asarray(proprio["head"], float)]
        record["torso"] = [round(float(v), 5) for v in np.asarray(proprio["torso"], float)]
        if action is not None:
            record["action"] = [round(float(v), 5) for v in np.asarray(action, float)]
        self.rec.state(record)
