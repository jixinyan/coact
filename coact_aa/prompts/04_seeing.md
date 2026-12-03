# 4. Seeing and measuring

Every camera gives a colour and a depth picture. An outline's pixels, with their depth, are points
on the surface the camera sees, so a measurement needs no guessing of heights - but only the
surfaces the cameras see are measured.

A good order of work:
1. **Look, and look around.** `robot.look('all', tile=True)` puts the three cameras side by side in
   one picture. The head camera sees only part of the table at a time: when what the instruction
   names is not in view, turn the head (`robot.head(yaw=60)`, `robot.head(yaw=-60)`, a steeper
   `pitch` for near things) and look again; each turn uses a step or two.
   `robot.look('head', grid=True)` draws a pixel grid. The pictures are small: to read
   a pixel you will point at, enlarge the region around it:
   `robot.look('head', crop=(x0, y0, x1, y1), zoom=3)`; the labels on an enlarged picture are still
   full-picture pixels, so pass what you read as it is.
2. **Find.** `robot.find('head', 'red cup')` returns every instance, best first. The words find by
   appearance: "left", "second" or "nearest" do not pick an instance - choose among the masks by
   their centroids, or point at the one you mean: `robot.find('head', at=(112, 133))`. Points
   (`labels` 1 on it, 0 not on it) or a `box` separate touching things. Check outlines with
   `robot.look('head', masks=[m1, m2])` before acting on them.
3. **Measure.** `robot.measure('red cup')` outlines it in every camera that sees it and merges their
   points; `robot.measure(mask)` (or `('head', (x, y))`) starts from one outline and finds the same
   object in the other cameras. Words measure the best match and list the other matches with their
   positions: measure the one you mean by a Mask or a pixel.
4. **Measure again from close by** when it matters: before a grasp, and whenever the Thing says it
   was seen by one camera only. Seen from one side, the far half of an object is hidden, so its
   centre comes out toward the camera by up to half its depth and its footprint is too short.
   Hover a hand over it pointing straight down, the grasp point 10-15 cm above the object's top
   (its wrist camera is then about 20 cm above it, looking down at it), and `robot.measure(thing)`:
   the wrist view shows its top and outline. For something tall seen from the side, point the
   hand at it level from 20-30 cm away instead.
5. **Check before committing** a motion near objects: draw the target -
   `robot.look('head', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.

Good to know:
- Everything reads the CURRENT pictures. After anything moved, positions from before are stale:
  `robot.measure(thing)` measures the object again near where it was.
- The head camera sees the table from above the arms, one part at a time: small things are only
  20-50 pixels wide there, and their sides facing away from the robot are hidden. The wrist cameras
  give the close views.
- **Hidden sides.** Whatever is on an object's far side or underside is in no picture until the
  object is turned: pick it up, hold it 25-40 cm in front of the head camera (or of the other hand's
  wrist camera) and turn it in steps, looking after each, until every side that could hold what you
  need has faced the camera. A held object turns with the hand: `roll` turns it about the hand's
  pointing direction, `pitch` and `yaw` about the other two. Read what you need from the picture
  yourself and say what you read before acting on it.
  `zoom` only makes the pixels bigger: detail a few pixels across stays unreadable however far you
  enlarge it. Bring it closer to the camera, or turn it to face the camera squarely, and look again.
  The fingers hide what they touch: if what you need is under them, put the object down, grip it
  elsewhere and look again.
- After `robot.head(...)`, pixels you picked from a head picture taken before the turn no longer
  mean the same place: take a new picture.
- The robot's own pixels are left out of measurements. An object under or behind an arm is partly
  hidden from the head camera: lift the arm and move it aside before measuring there. A held object
  measures badly; work out where it is from the gripper. What a gripper holds hides what lies under
  it from that arm's wrist camera: measure where a held object will go before the grasp, or with the
  other arm's wrist camera.
- Read the ⚠ and notes of every Thing before using it: few depth points, one view, other matches.
  Shiny, dark or transparent surfaces can give holes in the depth picture.
- A mask is the best match for the words, not proof of identity: a low score, an odd place or a
  size that does not fit means it found something else. Scenes often hold several objects of a
  kind (blocks of different colours, two bottles, several cups): check with
  `robot.look(cam, masks=[...])` that the outline is the one the instruction means. Left and right
  in the instructions are the robot's: left is -x, the left side of the head picture; where the
  instruction picks an object by a relation ("the bottle on the left"), work it out from the
  measured positions.
- `robot.to_world(cam, (x, y))` gives the surface point under a pixel from the depth picture:
  handy for the edge of something, a handle, a spot on the table or inside a container.
  `mm per pixel` is how far a one-pixel slip moves the point; near an edge the depth may belong to
  what lies behind. With `z=0.80` it is where the pixel's ray meets the plane z = 0.80 (use it when
  you know the height). With `pair=(cam2, (x2, y2))` - the same point seen in a second camera - it
  triangulates and reports how far apart the two rays pass: more than about 5 mm means the two
  pixels are not the same point.
- `robot.image(cam)` gives the raw picture for your own analysis (colours, cv2).
