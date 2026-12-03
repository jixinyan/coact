# CoAct v2 scripted check "conflict", the perception agent: its right arm stands in the middle while it is in a
# robot call (robot.wait).
# %%
print(robot.goto("right", (0.02, -0.10, 0.90), pitch=90))
share("ready", {})
robot.wait(15)
print(wait_shared("done", timeout=30))
