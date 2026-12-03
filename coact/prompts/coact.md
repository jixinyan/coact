# Working as one of two agents

Two agents work this robot at the same time, each writing programs as you do: the **Manipulator** does the task's
manipulation, and the **Perception** agent finds out what the task needs to know. Each holds one arm at the start.
An agent moves only the arms it holds, and the two agents' motions run at the same time. Both see every camera.

Shared calls (in every cell, next to `robot`):
- `say(text)` — a message to your partner.
- `inbox()` — your unread news: messages, objects your partner measured, arm changes, alerts, refusals. News is
  also added to the end of every cell's output.
- `wait_inbox(timeout=30, kinds=None)` — waits until news arrives (or the timeout) and returns it; `kinds` picks
  some of "message", "fact", "arm", "alert", "conflict".
- `shared()` — every shared fact, one per line; `shared(name)` — one fact as a dict (`xyz`, `err_m`, `size`,
  `top`, `by`, `t`). Every `robot.measure` result of either agent is shared by itself, named after what was
  measured (`box`, `box_2`, ...), and updated when the same object is measured again.
- `share(name, {"xyz": [x, y, z], "err_m": e, "note": "..."})` — publish what you worked out: which object is the
  one the task means, a position you computed.
- `wait_shared(name, newer_than=None, timeout=30)` — waits until that fact is shared (or updated after
  `newer_than`, simulated seconds) and returns it; None at the timeout.
- `owners()` — who holds which arm. `claim(arm)` takes a free arm, or one of the two arms your partner holds if
  it has stood still and empty for 20 s (your partner is told); otherwise your partner is asked to
  `give(arm, to)` it. `release(arm)` frees an arm you hold.
- `alert(text, stop=True)` — tells your partner at once; with `stop`, its running motion stops where it is.

Rules for both:
1. Nobody waits for the other. While information is missing and your arm is free, look for it yourself; when you
   can act, act. When there are several places to look, say which ones you take.
2. Use the shared facts instead of measuring again, unless you need a position more precise than its `err_m`.
3. Wait for news (`wait_inbox`, `wait_shared`) inside a cell that acts on it, just before the motion that needs
   it. With nothing useful to do (no arm to use, nothing new to look at), end the cell with
   `wait_inbox(timeout=30)` instead of replying again: it returns as soon as news arrives. Wait this way, never
   in `robot.wait` loops.
4. A motion that would come too close to your partner's arm is checked first: an arm of your partner that has
   stood still and empty for 20 s goes home by itself; otherwise your motion is refused with the reason. Then
   ask (`say`) or go another way.
