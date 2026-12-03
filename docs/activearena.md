# ActiveArena's Astribot S1: robot, action, cameras, tasks, policy interface

Reference for driving ActiveArena (<https://github.com/leeibo/ActiveArena>, MIT, commit `1bf2c77`) from
HexaShell and CoAct. ActiveArena vendors a RoboTwin snapshot (`RoboTwin_Astribot@53e5fc8`) with
SAPIEN 3.0.0b1, mplib 0.2.1, torch 2.4.1 and cuRobo `d64c4b0`. File references are to the ActiveArena
checkout (`envs/_base_task.py:6414` = line 6414) or to the S1 asset folder
`assets/embodiments/astribot_descriptions_texture/` (`config.yml`, `astribot_whole_body_maniskill_merged.urdf`,
from ActiveArena-Assets `819632d`). Measured numbers are marked *(measured)* with the run they come from.

## 1. The robot

The S1 is one articulation (`config.yml`: `dual_arm: true`, `robot_pose: [0, -0.45, -0.15]`, turned 90
degrees about z): its root stands at (0, -0.45, -0.15) and it faces world +y. World frame as in
RoboTwin and HexaShell: x to the robot's right, y away from it, z up.

| part | joints (URDF names) | range (rad, URDF) | start (`config.yml`) |
|---|---|---|---|
| torso | `astribot_torso_joint_4` (yaw about the vertical; joints 1-3 are `fixed` in this URDF) | -1.2 .. 1.2 | `torso_homestate: [0.0]` |
| head | `astribot_head_joint_1` (yaw, coaxial with the torso's), `astribot_head_joint_2` (pitch) | -1.57 .. 1.57, -1.22 .. 1.22 | `head_homestate: [0.0, 1.0]` |
| left arm | `astribot_arm_left_joint_1` .. `_7` | 1: ±3.1, 2: -1.53 .. 0.46, 3: ±3.1, 4: -0.06 .. 2.61, 5: ±2.56, 6: ±0.76, 7: ±1.0 | `[-0.4, -0.7, -1.0, 1.4, -0.9, 0, 0]` |
| right arm | `astribot_arm_right_joint_1` .. `_7` | same as the left | `[0.4, -0.7, 1.0, 1.4, 0.9, 0, 0]` |
| grippers | four-bar fingers, per side 3 joints: `astribot_gripper_<arm>_joint_L1`, `L2`, `L11` and `R1`, `R2`, `R11`, each driven to the same target (±1); only the fingertip links `Link_L11`, `Link_R11` collide | L1: -1 .. 0 | open (1.0) |

Seven arm joints: 1-2 the shoulder, 3 the upper arm's turn, 4 the elbow, 5 the forearm's turn, 6-7 a
two-axis wrist; the axes of 5, 6 and 7 meet at one point, the origin of `astribot_arm_<arm>_link_7`.
`move_group`/`ee_joints` are link_7/joint_7. The gripper base hangs 4.5 cm beyond that point along the
link's -y (the pointing direction); the fingers close along the link's x. ActiveArena's TCP is
`gripper_bias` = 0.21 m from the wrist point along the pointing direction (`envs/robot/robot.py:1677-1764`);
its `endpose` observation is the "ee" pose, `gripper_bias - 0.12` = 0.09 m out.

Gripper command (`robot.py:1866-1922`): 0 closed .. 1 open, clipped to [0, 1]. The driven joint goes to
`scale[0] + cmd * (scale[1] - scale[0])` with `gripper_scale: [-1, 0]` (so -1 rad closed, 0 open); each
mimic joint follows `active * coeff + offset`. Opening is limited to +0.1 per physics step, closing is not.
`get_<arm>_gripper_val` returns the last command; the fingers' own opening is the driven joint's qpos.

The fingers, measured (`scripts/activearena/gripper_probe.py`; drive stiffness 4000, damping 200, force
limit 120 on each of the six joints; pads and the task objects friction 0.3; the cola can 0.1 kg, 5.8 cm
across, 9.7 cm tall). Without load the pads stay parallel, 0.19-0.233 m beyond the wrist point, and the gap
follows the command, not in proportion: 10.0 cm at 1, 8.0 at 0.76, 6.2 at 0.56, 4.0 at 0.365, 1.9 at 0.17,
0 at 0 (`coact_aa.gripper.CALIBRATION`); the fingertips swing out from 0.215 m (open) to 0.233 m (closed).
On an object the six joints part ways: L1 stops on it while the fingertip joints run on to the target, so
the pads tilt into a wedge and L1 no longer tells the gap - closed with command 0 on the can, L1 read 0.35
(4 cm on the table above) with the pads 6.3 cm apart, and on the lift the wedge pressed the can out (it fell
over). With the target 0.2-0.35 above that command (ActiveArena's expert closes on the can with
`gripper_pos=0.2`) the pads stay parallel and the can comes up.

The geometry, from the URDF at the start pose *(computed with `coact_aa.rig.S1Model`, see §7)*:
| what | world position (m) |
|---|---|
| root | (0, -0.45, -0.15), facing +y |
| top of the torso (`astribot_torso_end_effector`) | (0, -0.45, 1.085) |
| shoulders (`astribot_arm_<arm>_link_1`) | (-0.15 left / +0.15 right, -0.45, 1.139): 0.40 m above the table top |
| wrist points at the start (`link_7`) | (∓0.359, -0.081, 0.982) |
| grasp points at the start (0.21 m beyond the wrist) | (∓0.308, 0.118, 0.939): pitch 12°, yaw ∓14°, roll ±13.5° |
| head camera at the start (`camera_head`, head joints 0 and 1.0 rad) | (0, -0.238, 1.266), looking straight ahead, 57° below level (its pitch is the head pitch joint's angle) |
| table top | z = 0.74 (less `random_table_height`, 0 in `info_gathering_demo`) |

## 2. The action and stepping

`TASK_ENV.take_action(action, action_type='qpos')` (`envs/_base_task.py:6414-6732`) takes **16 + up to 3**
numbers: left arm 7, left gripper, right arm 7, right gripper, then
- 1 extra: a torso delta;
- 2 extra: head yaw delta, head pitch delta;
- 3 extra: head yaw delta, head pitch delta, torso delta.

So the environment's full action is **19-dimensional**: the arms and grippers are absolute targets
(radians, clipped to the URDF's limits), the head and torso entries are **changes** (radians) from where
those joints are now (measured qpos, `_get_head_joint_state_now`, `_get_torso_joint_state_now`).

The "18-dimensional action" of ActiveArena's README and policies (`policy/starvla_astribot/deploy_policy.py:50-51,
228-247`) is `[left arm 7, left gripper, right arm 7, right gripper, torso yaw, head pitch]` with the torso
and head pitch **absolute**; the policy adapter turns it into the 19 above with head yaw delta 0. The
policies therefore never turn the head's yaw (it is coaxial with the torso's); the environment can.

On HexaShell's wire (`coact_aa`, `act`): **19 absolute targets**, `[left 7, left grip, right 7, right grip,
head yaw, head pitch, torso yaw]` (`coact_aa/protocol.py`); the server makes the deltas.

One `take_action` (`envs/_base_task.py:6483-6723`) is one step (`take_action_cnt += 1`):
- each arm: a path from its measured joints to the target - mplib's TOPP if `need_plan` (default) and the
  planner exists, else a straight joint line of at least 20 physics steps at about 1 rad/s;
- the grippers: interpolated over the arm's path;
- head and torso: a trapezoidal profile (head 1.2 rad/s, 2.5 rad/s², `robot.py:211-212`; at least 2
  physics steps, a zero change holds 2);
- the loop runs one `scene.step()` (1/250 s) per iteration until the longest of the four is done, and
  checks `check_failure()` and `check_success()` after **every physics step**: either ends the action at
  once (`eval_success = True`, or `mark_eval_failure(...)` sets `eval_failed`).
- `take_action` does nothing once `take_action_cnt >= step_lim` or `eval_done` (`eval_success or eval_failed`).

The simulation does not move between calls: the episode is paused while a policy (or HexaShell) thinks.

## 3. Cameras

| ActiveArena name | where | size, fovy | on by default (`info_gathering_demo.yml`) |
|---|---|---|---|
| `camera_head` | URDF link `camera_head` on `astribot_head_link_2`: moves with the head and the torso | 512 x 384, 60° (`head_camera_type: Large`) | yes |
| `left_camera`, `right_camera` | URDF links on the gripper bases (`left_camera_joint`, `right_camera_joint`) | 320 x 240, 37° (`wrist_camera_type: D435`) | **no**: `collect_wrist_camera: false`; set it true to have them |
| `head_camera` | static (`config.yml` `static_camera_list`), at (0, 0.8, 0.9) looking back at the robot (-y) | as the head type | only with `collect_head_camera` |
| `world_camera1` | static, (0.4, -0.4, 1.6) | 640 x 480, 50° | yes (`data_type.world_camera1`) |

`get_obs()` (`envs/_base_task.py:1779-1858`): `observation[<cam>] = {intrinsic_cv, extrinsic_cv,
cam2world_gl, rgb}`, `joint_action = {left_arm, left_gripper, right_arm, right_gripper, head, torso, vector}`
(drive **targets**, not measured), `endpose`, plus privileged annotation keys (subtask, focus object,
visibility masks; `_base_task.py:5393-5435`) that a fair policy must not read. Cameras are free SAPIEN
cameras re-posed from their links in `_update_render()`; rendering is ray traced (32 spp, OIDN).

HexaShell (`coact_aa`) names them `head` (camera_head), `left_wrist`, `right_wrist` and turns the wrist
cameras on; depth comes from SAPIEN's `Position` picture, the robot's pixels from `Segmentation`.

## 4. Tasks

35 benchmark tasks (`task_config/eval_seed_task_whitelist.yml`, categories from `docs/task_categories.md`),
step limits from `task_config/_eval_step_limit.yml` (read only in `eval_mode`; 1000 for a task missing
there):

| category | task | steps |
|---|---|---|
| SS (single-object search) | `click_bell_rotate_view` (demo) | 137 |
| SS (single-object search) | `press_stapler_rotate_view` | 143 |
| SS (single-object search) | `shake_bottle_horizontally_rotate_view` | 298 |
| SS (single-object search) | `shake_bottle_rotate_view` | 249 |
| SS (single-object search) | `turn_switch_rotate_view` | 143 |
| SL (single-object loop) | `beat_block_hammer_rotate_view` | 185 |
| SL (single-object loop) | `place_container_plate_rotate_view` | 205 |
| SL (single-object loop) | `place_empty_cup_rotate_view` (demo) | 199 |
| SL (single-object loop) | `place_fan_rotate_view` | 179 |
| SL (single-object loop) | `place_mouse_pad_rotate_view` | 186 |
| SL (single-object loop) | `place_object_basket_fan_double` | 299 |
| SL (single-object loop) | `place_object_scale_rotate_view` | 204 |
| SL (single-object loop) | `place_object_stand_rotate_view` | 207 |
| SL (single-object loop) | `place_shoe_rotate_view` | 170 |
| SL (single-object loop) | `put_block_on_upper_easy` | 307 |
| SL (single-object loop) | `move_pillbottle_pad_rotate_view` | 183 |
| SL (single-object loop) | `move_stapler_pad_rotate_view` | 204 |
| SL (single-object loop) | `stack_blocks_two_rotate_view` | 223 |
| SL (single-object loop) | `place_a2b_left_rotate_view` | 192 |
| SL (single-object loop) | `stamp_seal_rotate_view` | 188 |
| SL (single-object loop) | `place_a2b_right_rotate_view` | 198 |
| ML (multi-object loop) | `blocks_ranking_rgb_fan_double` | 480 |
| ML (multi-object loop) | `blocks_ranking_rgb_rotate_view` | 351 |
| ML (multi-object loop) | `blocks_ranking_size_fan_double` | 463 |
| ML (multi-object loop) | `blocks_ranking_size_rotate_view` | 303 |
| ML (multi-object loop) | `put_block_on_upper_hard` | 323 |
| ML (multi-object loop) | `place_cans_plasticbox_rotate_view` | 350 |
| IA (interactive information acquisition) | `check_block_color` | 296 |
| IA (interactive information acquisition) | `check_cola_color` (demo) | 270 |
| IA (interactive information acquisition) | `check_cola_date` (demo) | 280 |
| IA (interactive information acquisition) | `rank_backside_rgb_blocks` (demo) | 697 |
| IA (interactive information acquisition) | `match_backside_two_blocks` | 488 |
| MD (multi-object decision) | `count_color_kinds_press_button` | 150 |
| MD (multi-object decision) | `count_random_object_press_button` | 152 |
| MD (multi-object decision) | `count_target_press_button` | 152 |

Settings: `info_gathering_demo` (ID: demonstration-domain scenes) and `info_gathering_randomized` (OOD:
backgrounds, lighting, table height, a broader distractor pool). Tables are fans around the robot
(`fan_*`: radius 0.3-0.9 m, 180°, centred on +y; `*_fan_double` tasks add an upper layer), so objects
may be far to the sides, out of the head camera's start view.

Seeds: `eval_seed_lists/<setting>/<task>.json` holds 100 ordered seeds the expert solves (from 100000),
each with the facts its instruction is made from (`entries: [{seed, info: {"{A}": ...}}]`); the protocol
evaluates the **first 50**. `coact_aa` uses the other 50 as development seeds (`protocol.seeds(root, task,
'dev')`), whose instructions are made from the 'seen' templates.

Success is each task's `check_success()` (most also require both grippers open); some tasks have a
`check_failure()` that ends the episode as failed (e.g. `count_*_press_button`: any wrong button pressed,
`wrong_button_pressed`). Examples:
- `check_cola_date` (IA, 280 steps): a can with a production date on its back; "Today is {E}, and the
  shelf life is {D}. Sort the can by reading its backside production date." Expired (production + shelf
  life before today) goes on the red pad (polar r 0.42, θ +0.4 from the robot), valid on the blue one
  (θ -0.4). Success: the can's centre within the target pad (± half its size + 1 cm) and both grippers
  open; reading the label is not checked (`envs/check_cola_date.py:489-503`).
- `check_cola_color` (IA, 270): as above with a coloured back label and pads of matching colours.
- `rank_backside_rgb_blocks` (IA, 697): three grey blocks with coloured backs, to be placed on three pads
  in red, green, blue order (θ +0.18, 0, -0.18); success: every block centred on its colour's pad (± 4.5 cm)
  and both grippers open (`envs/rank_backside_rgb_blocks.py:293-311`).
- `count_target_press_button` (MD, 152): count 1-3 green blocks and press the button of that number
  (buttons 1/2/3 left to right at θ 0.58 / 0 / -0.58); a button counts as pressed when its joint is below
  -0.005; any other button pressed fails the episode (`envs/_info_task_helpers.py:131-192`).
- `search_object`, `search_object_place_pad` are in `envs/` but not in the benchmark (no seed list, no
  step limit; `search_object`'s success needs facts only the scripted expert sets).

## 5. The policy interface and the evaluation loop

A policy is a module under `policy/<name>/` exporting (`README.md`, `script/eval_policy.py`):

| function | called |
|---|---|
| `get_model(usr_args)` | once: load the model or connect to its server |
| `reset_model(model)` | before every episode |
| `eval(TASK_ENV, model, observation)` | repeatedly: predict and execute through `TASK_ENV.take_action(...)` |

`script/eval_policy.py --config policy/<name>/deploy_policy.yml [--overrides ...]`: loads
`task_config/<setting>.yml`, adds the embodiment's config, builds `envs.<task>.<task>()`, and per episode
1. takes the next seed of the seed list (`use_eval_seed_list: true`) or, without a list, plays the scripted
   expert (`play_once`) to filter seeds;
2. `setup_demo(now_ep_num, seed, is_test=True, **args)` with `eval_mode=True` (`script/eval_policy.py:309,364`);
3. makes the instruction: `np.random.choice(generate_episode_descriptions(task, [info], test_num)[0][instruction_type])`
   (`instruction_type: unseen` for the benchmark) and `set_instruction(...)`;
4. `reset_model(model)`; then `while take_action_cnt < step_lim and not eval_done: observation =
   TASK_ENV.get_obs(); eval(TASK_ENV, model, observation)`, stopping at `eval_success`;
5. writes an mp4 of `camera_head` per episode (10 fps) and `_result.txt` (the success rate) under
   `eval_result/<task>/<policy>/<setting>/<ckpt_setting>/<timestamp>/`.

`TASK_ENV.get_instruction()` gives the instruction; `TASK_ENV.get_obs()` the observation of §4. Side
effects to know: global `np.random`/`torch` seeds per episode, `[DebugTiming]` prints unless
`ACTIVEARENA_DEBUG_TIMING=0`, every `take_action` appends to `script/calibration/live_frame_records.jsonl`,
the render self-test unless `ACTIVEARENA_SKIP_RENDER_TEST` is set, and a missing `eval_mode` leaves
`step_lim` None (take_action then raises). cuRobo must import (`envs/robot/robot.py:19`) although
qpos actions use only mplib's TOPP.

