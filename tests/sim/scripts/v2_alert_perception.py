# CoAct v2 scripted check "alert", the perception agent: it alerts with stop one second into the manipulator's motion.
# %%
import time

print(wait_shared("moving", timeout=40))
time.sleep(1.0)
print(alert("check: stop that motion", stop=True))
print(wait_shared("done", timeout=40))
