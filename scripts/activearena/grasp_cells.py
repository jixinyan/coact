# Scripted HexaShell cells (python -m coact_aa.run ... --set script=scripts/activearena/grasp_cells.py): the
# model's grasp of the can in the first model episode (check_cola_date, seed 100050) - from above at the
# measured centre, close, lift 12 cm - to check that the hand holds it and the reading tells its width.
# %%
print(robot.task)
c = robot.measure('can')
print(c)
# %%
print(robot.goto('right', (c.center[0], c.center[1], 0.93), pitch=90, yaw=90, roll=0, grip='open', path='swing'))
print(robot.goto('right', (c.center[0], c.center[1], c.center[2]), pitch=90, yaw=90))
print(robot.gripper('right', 'close'))
# %%
print(robot.goto('right', (c.center[0], c.center[1], c.center[2] + 0.12), pitch=90, yaw=90))
print(robot.state())
robot.look('all', tile=True)
# %%
print(robot.measure('can'))
