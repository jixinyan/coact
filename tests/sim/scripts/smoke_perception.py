# The perception agent of the scripted pair smoke episode (CoAct v2).
# %%
print(owners())
say("perception here: looking with the right wrist camera")
print(share("probe", {"xyz": [0.0, 0.05, 0.80], "err_m": 0.02, "note": "smoke"}))
try:
    print(robot.measure("bin"))
except Exception as exc:                 # the measurement is a bonus here; the share is the check
    print("measure:", exc)
robot.goto("right", by=(0.0, 0.0, 0.03))
robot.look("right_wrist")
print(give("right", "manipulator"))
print(owners())
# %%
print(wait_inbox(kinds="message", timeout=40))
