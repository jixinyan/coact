# Sharing this robot

- The head camera is the Perception agent's: only it calls `robot.head()`. The Manipulator asks it (`say`)
  to look somewhere, or looks with its own wrist camera.
- The world moves only when the robot moves, but two agents move it. While you think, your partner's motions
  run, so what you saw may have changed: `robot.look` and `robot.measure` show the world as it is now, and
  `robot.state()` gives the arms as they are now.
- The step budget is shared: every step either agent takes counts against it. A step in which both agents
  move counts once, so moving at the same time as your partner costs nothing extra.
- Times on the Board (`t` of a fact or a message, `newer_than`) are seconds since the episode started.
