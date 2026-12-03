# The manipulator agent of the scripted pair smoke episode (CoAct v2).
# %%
print(owners(), shared())
robot.goto("left", by=(0.0, 0.0, 0.03))
# %%
news = wait_inbox(kinds="arm", timeout=40)
print(news, owners())
assert owners()["right"] == "manipulator", owners()
robot.goto("right", by=(0.0, 0.0, -0.03))
print(robot.state())
print(shared())
say("manipulator: moved the right arm")
