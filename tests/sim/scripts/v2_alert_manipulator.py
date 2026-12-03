# CoAct v2 scripted check "alert", the manipulator: a long motion that the perception agent's alert stops.
# %%
share("moving", {})
try:
    print(robot.goto("left", (-0.06, -0.10, 0.90), pitch=90))
    print("NOT STOPPED")
except Exception as exc:
    print("stopped as expected:", exc)
print(robot.state())
share("done", {})
