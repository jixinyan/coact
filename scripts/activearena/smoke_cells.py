# Cells of a scripted ActiveArena episode (HexaShell's --set script=...: no model is asked), to check the whole
# path - the server, the S1 host, the cell worker's robot with head(), perception - without an API key:
#   python -m coact_aa.run --task check_cola_date --seed 100050 --set script=scripts/activearena/smoke_cells.py
# %%
print(robot)
print(robot.task)
print(robot.state())
robot.look('all', tile=True)
# %%
h = robot.head(yaw=50)
print(h)
robot.look('head')
h = robot.head(pitch=40, yaw=-50)
print(h)
robot.look('head')
print(robot.head(pitch=57, yaw=0))
# %%
s = robot.state()
for arm in ('left', 'right'):
    a = getattr(s, arm)
    print(arm, a.at, a.angles)
    x, y, z = a.at
    print(robot.goto(arm, (x, y, z - 0.05), dry_run=True))
m = robot.goto('right', by=(0.0, 0.0, -0.05))
print(m)
print(robot.gripper('right', 'close'))
print(robot.gripper('right', 'open'))
# %%
try:
    t = robot.measure('can')
    print(t)
except Exception as exc:
    print('measure:', type(exc).__name__, exc)
print(robot.home())
print(robot.state())
