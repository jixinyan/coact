# The manipulator agent of the scripted CoAct pair smoke episode on ActiveArena's S1.
# %%
print(owners(), shared())
try:
    robot.head(pitch=10)
    print("HEAD NOT REFUSED")
except Exception as exc:
    print("head refused:", exc)
robot.goto("left", by=(0.0, 0.0, 0.03))
# %%
news = wait_inbox(kinds="arm", timeout=90)
print(news, owners())
assert owners()["right"] == "manipulator", owners()
robot.goto("right", by=(0.0, 0.0, -0.03))
print(robot.state())
print(shared())
say("manipulator: moved the right arm")
