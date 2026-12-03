# CoAct

Two coding agents share one two-armed robot. The **Manipulation agent** does the task's manipulation; the
**Perception agent** finds out what the task needs to know. Each starts with one arm, and the arms change hands as
the task needs them: whoever has a free arm and lacks information looks for it. Both write programs against the
robot (each is a [HexaShell](https://github.com/HexaFuture/HexaShell) agent), and both see every camera.

Project page, with real episodes in 3D: <https://jixinyan.github.io/coact-page/>

## How the two agents work together

- **One board.** Messages (`say`, `inbox`, `wait_inbox`), shared facts (`share`, `shared`, `wait_shared`; every
  measurement either agent makes is shared by itself), and alerts that stop the partner's motion
  (`coact/board.py`).
- **Arm ownership.** An agent moves only the arms it holds. It can `claim` a free arm, or one its partner has left
  still and empty for 20 s; otherwise it asks, and the partner `give`s it (`coact/session.py`).
- **A motion check.** A motion that would come too close to the partner's arm is refused before it starts, with the
  reason (`coact/geometry.py`); a partner's idle arm moves home out of the way by itself.
- **Waiting for news, not polling.** An agent with nothing useful to do waits on the board and wakes when news
  arrives.
- **Generic prompts.** The role prompts (`coact/prompts/`) state the shared calls and rules and each role's duties;
  they name no task, object or answer.

## Results

| benchmark | CoAct | note |
|---|---|---|
| [DAPM-Bench](https://github.com/jixinyan/dapm-bench) (33 episodes, every area) | 26 solved | 22 informed by a picture an agent asked for, 0 by a guess, 4 where the check does not apply |
| [ActiveArena](https://github.com/leeibo/ActiveArena) (35 tasks, Astribot S1) | 72.4 % average | the best published policy, ActiveArena-OFT, reports 63.0 %; ours are 3 seeds per task against 50, a zero-shot agent against policies trained on each task |

## Install

CoAct runs on DAPM-Bench, a submodule here, which brings HexaShell with it. Clone both (not HexaShell's own
submodules, which RoboTwin does not need) and set up the benchmark's environments:

```bash
git clone https://github.com/jixinyan/coact.git
cd coact
git submodule update --init third_party/dapm-bench
git -C third_party/dapm-bench submodule update --init third_party/hexashell
BASE_PY=/path/to/python3.11 bash third_party/dapm-bench/scripts/setup.sh
source scripts/env.sh
$HEXASHELL_PY -m pytest -q
```

The agents need an OpenAI-compatible model endpoint (`--set api_base=URL --set api_key_file=FILE
--set model=MODEL`) and HexaShell's SAM3 service for segmentation (see HexaShell's README).

## Run

```bash
source scripts/env.sh

# CoAct beside the single-agent baseline on every DAPM-Bench task (the benchmark's evaluator)
$HEXASHELL_PY -m coact.bench --tasks demo --tiers easy hard --seeds-per 3 --methods coact hexashell \
    --gpus 0 --parallel 3 --out results/dapm --set api_base=URL --set api_key_file=FILE --set model=MODEL

# one episode on a running episode server
$HEXASHELL_PY -m coact.run_pair --task which_cup_full --seed 3 --sim-socket /tmp/sim.sock --out results/one

# scripted pairs on the simulator, no model calls (the board, hand-overs, refusals, alerts)
HEXA_EGL_DEVICE=0 bash tests/sim/run_pair_v2.sh
```

ActiveArena: `scripts/activearena/setup.sh` installs its simulator, `scripts/activearena/env.sh` loads it, and
`scripts/activearena/batch.py --method coact` runs a batch ([docs/activearena.md](docs/activearena.md) describes
the robot, its actions, cameras, tasks and the policy interface).

## Layout

| path | what |
|---|---|
| `coact/board.py`, `coact/events.py` | the shared board: messages, facts, arms, alerts |
| `coact/session.py` | one agent on the benchmark's harness: its board calls, the arms it holds, the motion check |
| `coact/geometry.py` | the arms' clearance check |
| `coact/run_pair.py`, `coact/bench.py` | one episode of the pair; the pair on the benchmark's evaluator |
| `coact/prompts/` | the shared rules and the two roles |
| `coact_aa/` | the same pair on ActiveArena's Astribot S1 |
| `experiments/` | an episode's timeline and keyframe videos |
| `third_party/dapm-bench` | DAPM-Bench, a submodule (with HexaShell inside it) |

## License

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
