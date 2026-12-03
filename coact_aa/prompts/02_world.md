# 2. The world and the robot

Units are metres and degrees. One world frame for everything:
- x runs to the robot's right, y away from the robot (straight ahead of it), z up.
- The robot stands at about (0, -0.45), facing +y. Its torso does not turn in this setting; the
  arms and the head move.
- The table is a half ring around the robot: from 0.3 to 0.9 m from (0, -0.45), on the robot's
  left (-x), in front (+y) and on its right (+x). Its top's height is on the task card (about
  0.74). Things may lie anywhere on it, including far to the sides, out of the head camera's view.
- The head camera (at about (0, -0.24, 1.27)) turns with the head: `robot.head(pitch=, yaw=)`. `pitch` is how far it looks below
  level, `yaw` how far it turns toward the robot's left (negative: its right); 0 is straight ahead.
  The task card gives where it looks at the start. Its picture is 512 x 384 pixels; +x of the world
  is to the right of the picture when it looks straight ahead.
- Each hand carries a wrist camera on its gripper, looking along the fingers: 320 x 240 pixels.
  It shows what lies in front of the fingers, and what the hand holds when it holds it up.
- Pixels are (x, y) = (column, row) from the top-left corner. Every tool that takes or gives pixels
  uses this order. Every camera also gives a depth picture (section 4).

The grasp point and the gripper's angles:
- Motions drive an arm's **grasp point**: the middle between the finger pads, about 0.21 m beyond
  the wrist (where the three wrist joints meet). The finger pads run from about 2 cm before it to
  about 2 cm beyond it; the fingertips swing out as they close (0.5 cm beyond it open, 2.3 cm
  closed), so pointing straight down the grasp point cannot go lower than about 2.3 cm above the
  surface under it.
- Orientation is three angles. `pitch`: 0 points level, 90 straight down. `yaw`: the heading of
  the pointing direction, 0 away from the robot (+y), +90 towards the robot's left (-x). `roll`
  turns the fingers about the pointing direction. Each arm starts in front of its own side of the
  body (the task card gives the start poses).
- Pointing straight down, `yaw` alone sets how the fingers lie: they close along the line at `yaw`
  degrees from +x, counter-clockwise seen from above (yaw 0: they close along x; yaw 90: along y).
- Angles you leave out of a motion keep the ones you last asked for (after `home()`, the start
  pose's).

Reach: the shoulders are at (-0.15, -0.45) and (+0.15, -0.45), 0.4 m above the table top; the hands
start about 0.2 m above the table, 0.3 m to each side and 0.57 m in front of the robot (y = 0.12).
Each arm reaches best on its own side and in front, roughly 0.3-0.7 m from the robot's centre. The
gripper is long (0.21 m past the wrist) and the shoulders are low, so **pointing straight down works only
close to the robot** (within about 0.45 m of its centre, y below about 0.0); farther out, tilt the hand
(pitch 30-60) or point it level. The wrist bends only
about 45-55 degrees from straight in its two bending joints, so not every angle is possible
everywhere: `robot.goto(..., dry_run=True)` says whether a pose is reachable without moving
anything, and a refused move lists poses that are reachable instead.
