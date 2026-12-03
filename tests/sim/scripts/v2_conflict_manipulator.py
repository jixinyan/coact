# CoAct v2 scripted check "conflict", the manipulator: a motion toward the perception agent's arm while that agent
# is in a robot call is refused (its arm is not moved for it).
# %%
print(wait_shared("ready", timeout=40))
right = robot.state().arms["right"].at
try:
    print(robot.goto("left", (right[0] - 0.08, right[1], right[2]), pitch=90))
    print("NOT REFUSED")
except Exception as exc:
    print("refused as expected:", exc)
share("done", {})
