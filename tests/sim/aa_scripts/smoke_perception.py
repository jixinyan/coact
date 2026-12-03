# The perception agent of the scripted CoAct pair smoke episode on ActiveArena's S1.
# %%
print(owners())
print(robot.head(pitch=40, yaw=15))
say("perception here: head turned, looking")
print(share("probe", {"xyz": [0.0, 0.10, 0.80], "err_m": 0.02, "note": "smoke"}))
robot.goto("right", by=(0.0, 0.0, 0.03))
robot.look("right_wrist")
print(give("right", "manipulator"))
print(owners())
# %%
print(wait_inbox(kinds="message", timeout=90))
