"""The ActiveArena benchmark as HexaShell plays it: tasks, seeds, the S1's action on the wire, cameras.

Tasks: the 35 of ActiveArena's ``task_config/eval_seed_task_whitelist.yml`` with their categories
(``docs/task_categories.md``: SS single-object search, SL single-object loop, ML multi-object loop, IA
interactive information acquisition, MD multi-object decision) and step limits
(``task_config/_eval_step_limit.yml``), at ActiveArena 1bf2c77.

Seeds: ``eval_seed_lists/<config>/<task>.json`` holds 100 ordered seeds the expert solves, each with the
episode facts its instruction is made from; the benchmark evaluates the first 50 (:data:`TEST_SEEDS`).
Development runs use the other 50 ('dev'), so an instruction can be made for them the same way.

The action on the wire (``act``): 19 absolute targets - left arm joints 1-7, left gripper, right arm joints
1-7, right gripper, head yaw (``astribot_head_joint_1``), head pitch (``astribot_head_joint_2``), torso yaw
(``astribot_torso_joint_4``); radians.  A gripper value is an opening between the pads (0 closed .. 1 the
full 10 cm), as the readings give it; the server turns it into RoboTwin's gripper command
(:mod:`.gripper`).  The environment's own ``take_action`` takes 19 numbers with the last three as changes
from where those joints are now (:func:`env_action`); ActiveArena's policies send 18
(:data:`POLICY_LAYOUT`: torso and head pitch, absolute) and its adapter makes the 19 from them.

Pure Python: both the episode side and the simulator server import it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

#: task -> category
TASKS = {
    **dict.fromkeys(("click_bell_rotate_view", "press_stapler_rotate_view", "shake_bottle_horizontally_rotate_view",
                     "shake_bottle_rotate_view", "turn_switch_rotate_view"), "SS"),
    **dict.fromkeys(("beat_block_hammer_rotate_view", "place_container_plate_rotate_view",
                     "place_empty_cup_rotate_view", "place_fan_rotate_view", "place_mouse_pad_rotate_view",
                     "place_object_basket_fan_double", "place_object_scale_rotate_view",
                     "place_object_stand_rotate_view", "place_shoe_rotate_view", "put_block_on_upper_easy",
                     "move_pillbottle_pad_rotate_view", "move_stapler_pad_rotate_view",
                     "stack_blocks_two_rotate_view", "place_a2b_left_rotate_view", "stamp_seal_rotate_view",
                     "place_a2b_right_rotate_view"), "SL"),
    **dict.fromkeys(("blocks_ranking_rgb_fan_double", "blocks_ranking_rgb_rotate_view",
                     "blocks_ranking_size_fan_double", "blocks_ranking_size_rotate_view", "put_block_on_upper_hard",
                     "place_cans_plasticbox_rotate_view"), "ML"),
    **dict.fromkeys(("check_block_color", "check_cola_color", "check_cola_date", "rank_backside_rgb_blocks",
                     "match_backside_two_blocks"), "IA"),
    **dict.fromkeys(("count_color_kinds_press_button", "count_random_object_press_button",
                     "count_target_press_button"), "MD"),
}
CATEGORY_NAMES = {"SS": "single-object search", "SL": "single-object loop", "ML": "multi-object loop",
                  "IA": "interactive information acquisition", "MD": "multi-object decision"}
#: the environment's step limit per task (one step = one take_action)
STEP_LIMITS = {
    "beat_block_hammer_rotate_view": 185, "blocks_ranking_rgb_fan_double": 480, "blocks_ranking_rgb_rotate_view": 351,
    "blocks_ranking_size_fan_double": 463, "blocks_ranking_size_rotate_view": 303, "check_block_color": 296,
    "check_cola_color": 270, "check_cola_date": 280, "click_bell_rotate_view": 137,
    "count_color_kinds_press_button": 150, "count_random_object_press_button": 152, "count_target_press_button": 152,
    "match_backside_two_blocks": 488, "move_pillbottle_pad_rotate_view": 183, "move_stapler_pad_rotate_view": 204,
    "place_a2b_left_rotate_view": 192, "place_a2b_right_rotate_view": 198, "place_cans_plasticbox_rotate_view": 350,
    "place_container_plate_rotate_view": 205, "place_empty_cup_rotate_view": 199, "place_fan_rotate_view": 179,
    "place_mouse_pad_rotate_view": 186, "place_object_basket_fan_double": 299, "place_object_scale_rotate_view": 204,
    "place_object_stand_rotate_view": 207, "place_shoe_rotate_view": 170, "press_stapler_rotate_view": 143,
    "put_block_on_upper_easy": 307, "put_block_on_upper_hard": 323, "rank_backside_rgb_blocks": 697,
    "shake_bottle_horizontally_rotate_view": 298, "shake_bottle_rotate_view": 249, "stack_blocks_two_rotate_view": 223,
    "stamp_seal_rotate_view": 188, "turn_switch_rotate_view": 143,
}
#: the tasks of the CoAct demo (docs/activearena/s1-robot.md says why): mostly IA, where the answer is on a
#: side no camera sees until something is turned or looked around, plus one search task and one loop task
DEMO_TASKS = ("check_cola_date", "rank_backside_rgb_blocks", "check_cola_color", "click_bell_rotate_view",
              "place_empty_cup_rotate_view")
#: the baseline's tasks: the demo's and one of each category it leaves out (ordering several blocks, counting
#: before pressing a button), so every category has a task
BASELINE_TASKS = DEMO_TASKS + ("blocks_ranking_rgb_rotate_view", "count_target_press_button")

#: the settings: ActiveArena's ID evaluation (demonstration-domain scenes) and OOD (randomized)
CONFIGS = ("info_gathering_demo", "info_gathering_randomized")
DEFAULT_CONFIG = "info_gathering_demo"
#: seeds per task in a seed list, the first TEST_SEEDS of them evaluated
LIST_SEEDS = 100
TEST_SEEDS = 50
SEED_PARTS = ("test", "dev")
#: replies of the model per episode, and the wall-clock budget of an episode (s), as for RoboTwin
REPLIES = 40
EPISODE_S = 7200.0

# -- the robot ----------------------------------------------------------------------------------------
ARMS = ("left", "right")
ARM_JOINTS = {arm: tuple(f"astribot_arm_{arm}_joint_{i}" for i in range(1, 8)) for arm in ARMS}
#: the link after each arm's last joint: its wrist (joints 5-7 turn about one point, this link's origin)
ARM_TIPS = {arm: f"astribot_arm_{arm}_link_7" for arm in ARMS}
GRIPPER_JOINTS = {arm: f"astribot_gripper_{arm}_joint_L1" for arm in ARMS}
HEAD_JOINTS = ("astribot_head_joint_1", "astribot_head_joint_2")  # yaw, pitch
TORSO_JOINTS = ("astribot_torso_joint_4",)  # yaw (joints 1-3 of the torso are fixed in this URDF)

# -- the action ---------------------------------------------------------------------------------------
ACTION_DIM = 19
LEFT_ARM = slice(0, 7)
LEFT_GRIP = 7
RIGHT_ARM = slice(8, 15)
RIGHT_GRIP = 15
HEAD_YAW, HEAD_PITCH, TORSO = 16, 17, 18
#: ActiveArena's policy action (18 numbers, absolute), for the record
POLICY_LAYOUT = ("left_arm_1..7", "left_gripper", "right_arm_1..7", "right_gripper", "torso_yaw", "head_pitch")

# -- cameras --------------------------------------------------------------------------------------------
#: our camera name -> ActiveArena's: the head camera rides on the head (astribot_head_link_2), the wrist
#: cameras on the gripper bases (only with the task config's collect_wrist_camera on)
CAMERAS = {"head": "camera_head", "left_wrist": "left_camera", "right_wrist": "right_camera"}
#: the robot's parts in a picture's part numbers (0 where the robot is not, else the place here plus one)
ROBOT_PARTS = ("left arm", "right arm", "left fingers", "right fingers", "head", "body")


def tasks() -> list[str]:
    return sorted(TASKS)


def check_task(task: str) -> str:
    if task not in TASKS:
        raise ValueError(f"{task!r} is not an ActiveArena benchmark task (one of: {', '.join(tasks())})")
    return task


def category(task: str) -> str:
    return TASKS[check_task(task)]


def step_limit(task: str) -> int:
    return STEP_LIMITS[check_task(task)]


def pack_action(*, left, left_grip, right, right_grip, head, torso) -> list[float]:
    """The 19 absolute targets of one step (see the module's notes)."""
    left, right, head = [float(v) for v in left], [float(v) for v in right], [float(v) for v in head]
    if len(left) != 7 or len(right) != 7 or len(head) != 2:
        raise ValueError("an S1 action has 7 joints per arm and 2 head joints (yaw, pitch)")
    return left + [float(left_grip)] + right + [float(right_grip)] + head + [float(torso)]


def unpack_action(action) -> dict:
    a = [float(v) for v in action]
    if len(a) != ACTION_DIM:
        raise ValueError(f"an S1 action is {ACTION_DIM} numbers, not {len(a)}")
    return {"left": a[LEFT_ARM], "left_grip": a[LEFT_GRIP], "right": a[RIGHT_ARM], "right_grip": a[RIGHT_GRIP],
            "head": (a[HEAD_YAW], a[HEAD_PITCH]), "torso": a[TORSO]}


def env_action(action, *, head_now, torso_now) -> list[float]:
    """The environment's ``take_action`` input for a wire action: the head and torso targets as changes from
    where those joints are now (measured)."""
    a = unpack_action(action)
    return ([*a["left"], a["left_grip"], *a["right"], a["right_grip"],
             a["head"][0] - float(head_now[0]), a["head"][1] - float(head_now[1]), a["torso"] - float(torso_now)])


# -- arm part numbers -------------------------------------------------------------------------------------
def part_of(link: str) -> int:
    """The part number (see ROBOT_PARTS) of one of the S1's links."""
    for arm in ARMS:
        if link.startswith(f"astribot_gripper_{arm}_Link") or link.startswith(f"astribot_gripper_{arm}_link"):
            return ROBOT_PARTS.index(f"{arm} fingers") + 1
        if link.startswith((f"astribot_arm_{arm}_", f"astribot_gripper_{arm}_")) or link == f"{arm}_camera":
            return ROBOT_PARTS.index(f"{arm} arm") + 1
    if link.startswith("astribot_head") or link == "camera_head":
        return ROBOT_PARTS.index("head") + 1
    return ROBOT_PARTS.index("body") + 1


# -- seeds ------------------------------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _entries(root: str, config: str, task: str) -> tuple:
    path = Path(root) / "eval_seed_lists" / config / f"{task}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("entries") if isinstance(payload, dict) else payload
    if raw is None:
        raw = payload.get("seeds", [])
    return tuple((int(e["seed"]), dict(e.get("info") or {})) if isinstance(e, dict) else (int(e), {}) for e in raw)


def seeds(root, task: str, part: str, config: str = DEFAULT_CONFIG) -> list[int]:
    """A task's evaluation seeds ('test': the first TEST_SEEDS of its list) or development seeds ('dev': the
    rest); ``root``: the ActiveArena checkout."""
    if part not in SEED_PARTS:
        raise ValueError(f"{part!r} is not one of {', '.join(SEED_PARTS)}")
    found = [s for s, _ in _entries(str(root), config, task)]
    return found[:TEST_SEEDS] if part == "test" else found[TEST_SEEDS:]


def seed_info(root, task: str, seed: int, config: str = DEFAULT_CONFIG) -> dict:
    """The episode facts the seed list keeps for a seed (what its instruction is made from)."""
    for s, info in _entries(str(root), config, task):
        if s == int(seed):
            return dict(info)
    raise ValueError(f"seed {seed} is not in {task}'s seed list of {config} (dev seeds: the list's entries "
                     f"{TEST_SEEDS + 1}-{LIST_SEEDS})")


def seed_part(root, task: str, seed: int, config: str = DEFAULT_CONFIG) -> str:
    return "test" if int(seed) in seeds(root, task, "test", config) else "dev"
