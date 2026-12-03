"""ActiveArena in the server process: one episode, its steps, its pictures.

Runs in ActiveArena's own Python environment (Python 3.10, SAPIEN 3.0.0b1, mplib 0.2.1, cuRobo), with the
working directory and ``sys.path`` set to the ActiveArena checkout (:func:`.server.prepare`).

An episode is built the way ActiveArena's ``script/eval_policy.py`` builds one: the task config's settings
(``info_gathering_demo`` by default), the embodiment config of the S1, ``eval_mode``, then
``setup_demo(now_ep_num, seed, is_test=True, **args)`` and the instruction made from the seed list's facts
for the seed (``generate_episode_descriptions``, the ``unseen`` templates for an evaluation seed and the
``seen`` ones for a development seed, one of them picked with the episode's random state, as there).
Differences, all on the observation side: the wrist cameras are on (``collect_wrist_camera``), no
video is written, and the cameras render only when pictures are asked for.

A step is one ``take_action`` with joint targets: the wire's 19 absolute targets
(:mod:`.protocol`), the head and torso turned into the changes ``take_action`` takes.

What leaves this process: the robot's readings (the arms' joint angles, the pose of each arm's last
link, the fingers' opening, the head's and torso's angles), the pictures (colour, depth, the robot's
pixels or parts), the camera models, the step count, success and failure, and the facts an episode side
needs to model the robot (the URDF it was built from and where its root stands) and the table.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import io
import os
import sys
import time

import numpy as np

from . import gripper as G
from . import protocol as P
from . import video as V

ARMS = P.ARMS
#: the fixed cameras on the scene that go beside the robot's head camera in an episode's video:
#: ``head_camera`` (ActiveArena's static camera across the table, facing the robot - not the robot's
#: ``camera_head``) and ``world_camera2`` (above and behind the robot's right shoulder, onto the table)
VIDEO_SCENE_CAMERAS = ("head_camera", "world_camera2")


def aa_root() -> str:
    root = os.environ.get("AA_ROOT") or os.environ.get("ACTIVEARENA_ROOT")
    if not root:
        raise RuntimeError("AA_ROOT is not set: the ActiveArena checkout (scripts/activearena/env.sh)")
    return root


@contextlib.contextmanager
def quiet():
    """ActiveArena prints progress on every step; keep it out of the server log."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _shape_points(shape) -> np.ndarray:
    """A collision shape's corner points in its link's frame (convex meshes: their vertices)."""
    local = pose_matrix(shape.get_local_pose())
    if hasattr(shape, "get_vertices"):
        v = np.asarray(shape.get_vertices(), float) * np.asarray(shape.get_scale(), float).reshape(1, 3)
    elif hasattr(shape, "get_half_size"):
        h = np.asarray(shape.get_half_size(), float)
        v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
    else:
        return np.zeros((0, 3))
    return v @ local[:3, :3].T + local[:3, 3]


def pose_matrix(pose) -> np.ndarray:
    """4x4 of a SAPIEN pose (quaternion w, x, y, z)."""
    w, x, y, z = (float(v) for v in pose.q)
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [float(v) for v in pose.p]
    return m


def _yaml(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def task_args(task: str, config: str, *, wrist: bool = True) -> dict:
    """The arguments of ``setup_demo``, as ActiveArena's evaluation makes them (``script/eval_policy.py``)."""
    root = aa_root()
    configs = os.path.join(root, "task_config")
    args = _yaml(os.path.join(configs, f"{config}.yml"))
    args.update(task_name=task, task_config=config, ckpt_setting="hexashell", policy_name="hexashell")
    cameras = _yaml(os.path.join(configs, "_camera_config.yml"))
    head_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = cameras[head_type]["h"]
    args["head_camera_w"] = cameras[head_type]["w"]
    kinds = args["embodiment"]
    if len(kinds) != 1:
        raise RuntimeError(f"expected one embodiment for both arms, not {kinds}")
    robot_file = _yaml(os.path.join(configs, "_embodiment_config.yml"))[kinds[0]]["file_path"]
    if not os.path.isabs(robot_file):
        robot_file = os.path.join(root, robot_file)
    embodiment = _yaml(os.path.join(robot_file, "config.yml"))
    args.update(left_robot_file=robot_file, right_robot_file=robot_file, dual_arm_embodied=True,
                left_embodiment_config=embodiment, right_embodiment_config=copy.deepcopy(embodiment))
    args["camera"] = dict(args["camera"], collect_wrist_camera=bool(wrist))
    # no video (the episode side keeps its own pictures), no data saving, no viewer; evaluation mode sets
    # the task's step limit from _eval_step_limit.yml
    args.update(eval_video_log=False, collect_data=False, save_data=False, render_freq=0, eval_mode=True)
    args.pop("eval_video_save_dir", None)
    return args


def make_instruction(task: str, info: dict, kind: str, test_num: int = P.TEST_SEEDS) -> str:
    """An episode's instruction, as ActiveArena's evaluation makes it: one of the ``kind`` descriptions made
    from the seed's facts, picked with the global random state (as the evaluation picks it)."""
    from generate_episode_instructions import generate_episode_descriptions

    found = generate_episode_descriptions(task, [info], test_num)
    if not found or not found[0].get(kind):
        raise RuntimeError(f"no {kind} instruction could be made for {task} from {info}")
    return str(np.random.choice(found[0][kind]))


class AASim:
    """One ActiveArena episode at a time."""

    def __init__(self):
        self.env = None
        self.task: str | None = None
        self.seed: int | None = None
        self.config: str = P.DEFAULT_CONFIG
        self.instruction: str | None = None
        self.cams: dict = {}
        self.entity = None
        self.joint_index: dict[str, int] = {}
        self.robot_ids: np.ndarray = np.zeros(0, int)
        self.part_lut: np.ndarray = np.zeros(1, np.uint8)
        self.tips: dict = {}
        self.fingers: dict = {}
        self.facts: dict = {}
        self.video = None
        self.video_cams: list = []

    # -- the episode ---------------------------------------------------------------------------------
    def open(self, task: str, seed: int, config: str = P.DEFAULT_CONFIG, wrist: bool = True,
             instruction_type: str | None = None, video: str | None = None) -> dict:
        P.check_task(task)
        if config not in P.CONFIGS:
            raise ValueError(f"{config!r} is not one of {', '.join(P.CONFIGS)}")
        seed = int(seed)
        root = aa_root()
        info = P.seed_info(root, task, seed, config)  # refuses seeds without a list entry
        part = P.seed_part(root, task, seed, config)
        kind = instruction_type or ("unseen" if part == "test" else "seen")
        self.close(clear_cache=False)
        t0 = time.time()
        args = task_args(task, config, wrist=wrist)
        module = importlib.import_module(f"envs.{task}")
        env = getattr(module, task)()
        try:
            with quiet():
                env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        except Exception:
            with contextlib.suppress(Exception), quiet():
                env.close_env(clear_cache=True)
            raise
        env.eval_seed = seed
        self.env, self.task, self.seed, self.config = env, task, seed, config
        self.instruction = make_instruction(task, info, kind)
        env.set_instruction(instruction=self.instruction)
        self._bind(args)
        self._start_video(video)
        self.facts = {"task": task, "seed": seed, "config": config, "category": P.category(task),
                      "seed_part": part, "instruction": self.instruction, "instruction_from": f"the task's {kind} "
                      "descriptions", "step_limit": int(env.step_lim), "setup_s": round(time.time() - t0, 1),
                      "cameras": list(self.cams), **self._robot_facts(args), "table": self._table_facts()}
        return dict(self.facts)

    def _bind(self, args: dict) -> None:
        env = self.env
        robot = env.robot
        self.entity = robot.left_entity
        self.joint_index = {j.get_name(): i for i, j in enumerate(self.entity.get_active_joints())}
        cams = env.cameras
        self.cams = {}
        for ours, theirs in P.CAMERAS.items():
            cam = cams.get_camera_by_name(theirs)
            if cam is not None:
                self.cams[ours] = cam
        names = {}
        entities = {id(e): e for e in (robot.left_entity, robot.right_entity)}.values()
        links = {}
        for entity in entities:
            for link in entity.get_links():
                names[int(link.entity.per_scene_id)] = link.get_name()
                links[link.get_name()] = link
        self.robot_ids = np.array(sorted(names), int)
        self.part_lut = np.zeros(max(names, default=0) + 1, np.uint8)
        for i, name in names.items():
            self.part_lut[i] = P.part_of(name)
        self.tips = {arm: links[P.ARM_TIPS[arm]] for arm in ARMS}
        self.links = links
        self.fingers = {}
        for arm, gripper, scale in (("left", robot.left_gripper, robot.left_gripper_scale),
                                    ("right", robot.right_gripper, robot.right_gripper_scale)):
            joint, mult, offset = gripper[0]
            index = self.entity.get_active_joints().index(joint)
            self.fingers[arm] = (index, float(mult), float(offset), float(scale[0]), float(scale[1]))
        # the fingers' collision shapes (only the fingertip links have them), by side, in their links' frames
        self.pads = {}
        for arm in ARMS:
            prefix = f"astribot_gripper_{arm}_Link_"
            sides = {"L": [], "R": []}
            for name, link in links.items():
                if name.startswith(prefix) and name[len(prefix)] in sides:
                    pts = [_shape_points(shape) for shape in link.get_collision_shapes()]
                    pts = [p for p in pts if len(p)]
                    if pts:
                        sides[name[len(prefix)]].append((link, np.concatenate(pts)))
            self.pads[arm] = sides

    def _robot_facts(self, args: dict) -> dict:
        robot_file = args["left_robot_file"]
        embodiment = args["left_embodiment_config"]
        root = self.entity.get_root_pose() if hasattr(self.entity, "get_root_pose") else self.entity.get_pose()
        limits = {}
        for joint in self.entity.get_active_joints():
            lim = np.asarray(joint.get_limits(), float).reshape(-1)
            if lim.size >= 2:
                limits[joint.get_name()] = [float(lim[0]), float(lim[1])]
        return {"urdf": os.path.join(robot_file, embodiment["urdf_path"]), "root_pose": pose_matrix(root),
                "joint_limits": limits, "arm_joints": {a: list(P.ARM_JOINTS[a]) for a in ARMS},
                "head_joints": list(P.HEAD_JOINTS), "torso_joints": list(P.TORSO_JOINTS),
                "gripper_bias": float(embodiment.get("gripper_bias", 0.0))}

    def _table_facts(self) -> dict:
        env = self.env
        out = {"shape": str(getattr(env, "rotate_table_shape", "rect")),
               "top_z": float(getattr(env, "rotate_table_top_z", 0.74 + float(getattr(env, "table_z_bias", 0.0)))),
               "center_xy": [float(v) for v in np.asarray(getattr(env, "rotate_table_center_xy", [0.0, 0.0]),
                                                          float).reshape(-1)[:2]]}
        for key in ("fan_outer_radius", "fan_inner_radius", "fan_theta_start_world_rad", "fan_theta_end_world_rad",
                    "fan_double_upper_outer_radius", "fan_double_upper_inner_radius", "fan_double_layer_gap"):
            value = getattr(env, f"rotate_{key}", None)
            if value is not None:
                out[key] = float(value)
        return out

    @property
    def step(self) -> int:
        return int(self.env.take_action_cnt) if self.env is not None else 0

    @property
    def horizon(self) -> int:
        return int(self.env.step_lim) if self.env is not None else 0

    @property
    def success(self) -> bool:
        return bool(self.env is not None and self.env.eval_success)

    @property
    def failed(self) -> bool:
        return bool(self.env is not None and getattr(self.env, "eval_failed", False))

    @property
    def over(self) -> bool:
        return self.success or self.failed or self.step >= self.horizon

    def status(self) -> dict:
        if self.env is None:
            return {}
        out = {"step": self.step, "horizon": self.horizon, "success": self.success, "over": self.over}
        if self.failed:
            out["failure"] = str(getattr(self.env, "eval_failure_reason", None) or "the task's failure check")
        return out

    # -- the robot -----------------------------------------------------------------------------------
    def _q(self) -> np.ndarray:
        return np.asarray(self.entity.get_qpos(), float)

    def joints(self, names) -> np.ndarray:
        q = self._q()
        return np.array([q[self.joint_index[n]] for n in names], float)

    def finger_joint(self, arm: str, q: np.ndarray | None = None) -> float:
        """The fingers' joint L1 as RoboTwin's gripper command reads it (0 closed .. 1 open)."""
        q = self._q() if q is None else q
        index, mult, offset, lo, hi = self.fingers[arm]
        return float(((q[index] - offset) / mult - lo) / (hi - lo))

    def pad_gap(self, arm: str) -> float | None:
        """Metres between the finger pads, measured from the fingertip links' collision shapes (:mod:`.gripper`)."""
        sides = self.pads.get(arm) or {}
        if not all(sides.get(s) for s in ("L", "R")):
            return None
        tip = pose_matrix(self.tips[arm].get_pose())
        points = {}
        for side, links in sides.items():
            world = []
            for link, local in links:
                m = pose_matrix(link.get_pose())
                world.append(local @ m[:3, :3].T + m[:3, 3])
            points[side] = G.hand_points(np.concatenate(world), tip)
        return G.pad_gap(points["L"], points["R"])

    def gripper_reading(self, arm: str, q: np.ndarray | None = None) -> float:
        """The opening between the pads, 0 closed .. 1 fully open (10 cm); from joint L1 through the measured
        curve when the pads cannot be measured (it is right only without load)."""
        gap = self.pad_gap(arm)
        if gap is None:
            return G.opening_at(self.finger_joint(arm, q))
        return G.fraction_of(gap)

    def proprio(self) -> dict:
        robot = self.env.robot
        q = self._q()
        targets = {"left": robot.get_left_arm_jointState(), "right": robot.get_right_arm_jointState()}
        out = {}
        for arm in ARMS:
            out[arm] = {"joints": np.array([q[self.joint_index[n]] for n in P.ARM_JOINTS[arm]], float),
                        "tip": pose_matrix(self.tips[arm].get_pose()),
                        "gripper": self.gripper_reading(arm, q),
                        "finger_joint": self.finger_joint(arm, q),
                        "target": np.asarray(targets[arm][:7], float),
                        "grip_command": float(targets[arm][7])}
        out["head"] = np.array([q[self.joint_index[n]] for n in P.HEAD_JOINTS], float)
        out["torso"] = np.array([q[self.joint_index[n]] for n in P.TORSO_JOINTS], float)
        return out

    def act(self, action) -> None:
        """One step: the 19 absolute targets of the wire (:mod:`.protocol`)."""
        a = np.asarray(action, float).reshape(-1)
        if a.size != P.ACTION_DIM or not np.all(np.isfinite(a)):
            raise ValueError(f"an action is {P.ACTION_DIM} finite numbers: left arm 1-7, left gripper, right arm 1-7, "
                             "right gripper, head yaw, head pitch, torso yaw")
        if self.over:
            return
        q = self._q()
        for arm, k in (("left", P.LEFT_GRIP), ("right", P.RIGHT_GRIP)):
            # an opening between the pads -> the simulator's command, a close kept near the fingers (.gripper)
            a[k] = G.limit_close(G.command_for(min(max(a[k], 0.0), 1.0)), self.finger_joint(arm, q),
                                 self.gripper_reading(arm, q))
        env = self.env
        head_now = np.asarray(env._get_head_joint_state_now(), float).reshape(-1)
        torso_now = np.asarray(env._get_torso_joint_state_now(), float).reshape(-1)
        step = P.env_action(a, head_now=head_now[:2], torso_now=torso_now[0] if torso_now.size else 0.0)
        with quiet():
            env.take_action(np.asarray(step, float), action_type="qpos")
        self._record()

    # -- pictures ------------------------------------------------------------------------------------
    def parts_of(self, seg: np.ndarray) -> np.ndarray:
        lut = self.part_lut
        seg = np.asarray(seg).astype(np.int64)
        inside = (seg >= 0) & (seg < len(lut))
        return np.where(inside, lut[np.clip(seg, 0, len(lut) - 1)], 0).astype(np.uint8)

    def observe(self, cams=None, robot_mask: bool = True, depth: bool = True, parts: bool = False) -> dict:
        names = list(self.cams) if not cams else [str(c) for c in cams]
        for name in names:
            if name not in self.cams:
                raise ValueError(f"no camera {name!r} (cameras: {', '.join(self.cams)})")
        t0 = time.time()
        with quiet():
            self.env._update_render()  # the head and wrist cameras follow their links
        images, depths, robot, part_maps, cameras = {}, {}, {}, {}, {}
        for name in names:
            cam = self.cams[name]
            cam.take_picture()
            rgba = cam.get_picture("Color")
            rgba8 = (rgba * 255).clip(0, 255).astype(np.uint8)
            images[name] = np.ascontiguousarray(rgba8[..., :3])
            if depth:
                position = cam.get_picture("Position")
                depths[name] = (-position[..., 2] * (rgba8[..., 3] / 255.0)).astype(np.float32)
            if robot_mask or parts:
                seg = cam.get_picture("Segmentation")[..., 1]
                if robot_mask:
                    robot[name] = np.isin(seg, self.robot_ids)
                if parts:
                    part_maps[name] = self.parts_of(seg)
            k = np.asarray(cam.get_intrinsic_matrix(), float)
            cameras[name] = {"focal": float(k[0, 0]), "focal_y": float(k[1, 1]), "k": k,
                             "center": (float(k[0, 2]), float(k[1, 2])), "pose": np.asarray(cam.get_model_matrix(), float),
                             "width": int(cam.get_width()), "height": int(cam.get_height())}
        out = {"images": images, "depth": depths, "robot": robot, "cameras": cameras, "step": self.step,
               "render_s": round(time.time() - t0, 2)}
        if parts:
            out["parts"] = part_maps
        return out

    def link_poses(self, names) -> dict:
        """World poses of some of the robot's links (for checking a kinematic model against the simulator)."""
        return {n: pose_matrix(self.links[n].get_pose()) for n in names if n in self.links}

    # -- the video -----------------------------------------------------------------------------------
    def _start_video(self, path: str | None) -> None:
        """A video of the episode at ``path`` (None: none): the robot's head camera and the fixed scene
        cameras (:data:`VIDEO_SCENE_CAMERAS`) side by side, a frame at the start and after every step
        (:mod:`.video`)."""
        self.video = None
        if not path:
            return
        try:
            cams = [self.cams["head"]] if "head" in self.cams else []
            for name in VIDEO_SCENE_CAMERAS:
                cam = self.env.cameras.get_camera_by_name(name)
                if cam is not None:
                    cams.append(cam)
        except Exception as exc:  # noqa: BLE001 - a record, not worth the episode
            print(f"no video: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return
        if cams:
            self.video_cams = cams
            self.video = V.Recorder(path)
            self._record()

    def _record(self) -> None:
        if self.video is None:
            return
        try:
            with quiet():
                self.env._update_render()
            images = []
            for cam in self.video_cams:
                cam.take_picture()
                images.append((cam.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8))
            self.video.add(V.tile(images))
        except Exception as exc:  # noqa: BLE001 - a record, not worth the episode
            print(f"video stopped: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self.video.close()
            self.video = None

    def close(self, clear_cache: bool = True) -> None:
        if getattr(self, "video", None) is not None:
            self.video.close()
            self.video = None
        if self.env is not None:
            env, self.env = self.env, None
            with quiet():
                env.close_env(clear_cache=clear_cache)


def ensure_path() -> None:
    """ActiveArena's packages (``envs``, ``description/utils``) on the path, its checkout the working directory."""
    root = aa_root()
    for path in (root, os.path.join(root, "description", "utils"), os.path.join(root, "policy")):
        if path not in sys.path:
            sys.path.append(path)
    os.chdir(root)
