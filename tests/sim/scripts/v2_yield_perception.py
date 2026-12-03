# CoAct v2 scripted check "yield", the perception agent: its right arm stands in the middle, idle (it waits for news,
# not in a robot call).
# %%
print(robot.goto("right", (0.02, -0.10, 0.90), pitch=90))
share("ready", {})
print(wait_shared("done", timeout=90))
