# CoAct v2 scripted check "yield", the manipulator: a motion toward the perception agent's idle, empty arm, which
# goes home by itself; the motion goes on once it is out of the way. Idle: still and empty for 20 s, hence the wait.
# %%
print(wait_shared("ready", timeout=40))
wait_inbox(timeout=25, kinds="alert")
right = robot.state().arms["right"].at
print(robot.goto("left", (right[0] - 0.08, right[1], right[2]), pitch=90))
share("done", {})
