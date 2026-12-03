# CoAct v2 scripted check "idle", the manipulator: given the right arm, it moves that arm again and again and never
# its left one, which the perception agent claims meanwhile; afterwards the left arm is no longer its to move.
# %%
print(wait_shared("given", timeout=40))
share("moving", {})
ok, after = [], 0
for i in range(40):
    ok.append(bool(robot.goto("right", by=(0.0, 0.04 if i % 2 == 0 else -0.04, 0.0)).ok))
    if shared("claimed") is not None:
        after += 1
        if after > 2:                    # two more motions of the right arm after the left one was taken
            break
share("moved", {"ok": all(ok), "n": len(ok), "after": after})
print("right moves ok:", ok)
print(wait_shared("left_moved", timeout=60))
try:
    print(robot.goto("left", by=(0.0, 0.0, 0.03)))
    print("LEFT NOT TAKEN")
except Exception as exc:
    print("left taken as expected:", exc)
share("done", {})
