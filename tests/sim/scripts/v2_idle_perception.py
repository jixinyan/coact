# CoAct v2 scripted check "idle", the perception agent: it gives its right arm away, then claims the manipulator's
# left arm, which has stood still and empty since the start, while the manipulator moves the right one; the server
# then takes its commands to the left arm.
# %%
print(give("right", "manipulator"))
share("given", {})
print(wait_shared("moving", timeout=40))
got = None
for _ in range(30):
    out = claim("left")
    if out.get("ok"):
        got = out
        break
    wait_inbox(timeout=2, kinds="alert")
print("claimed:", got)
share("claimed", {"ok": bool(got)})
before = robot.state().arms["left"].at
print(robot.goto("left", by=(0.0, 0.05, 0.0)))
after = robot.state().arms["left"].at
share("left_moved", {"dy": float(after[1] - before[1])})
print(wait_shared("done", timeout=60))
