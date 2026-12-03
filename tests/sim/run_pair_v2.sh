#!/usr/bin/env bash
# CoAct v2's scripted pair scenarios on the real simulator, one after another (no model calls). The script
# gateway runs the text before the first "# %%" as a cell of its own, hence one turn more than cells. Run:
#   bash tests/sim/run_pair_v2.sh            (or SCENARIOS="alert" to pick)
set -euo pipefail
cd "$COACT_ROOT"
TASK=${TASK:-find_in_bins}
TIER=${TIER:-easy}
SCENARIOS=${SCENARIOS:-"yield conflict alert idle"}
SEED=$($ROBOTWIN_PY -c "import json, dapm_bench; print(json.load(open(dapm_bench.__path__[0] + '/seeds/$TASK.json'))['$TIER']['dev'][0])")
export HEXA_EGL_DEVICE=${HEXA_EGL_DEVICE:-1}
ROOT=$(mktemp -d /tmp/coact_v2.XXXXXX)
for S in $SCENARIOS; do
  OUT="$ROOT/$S"
  mkdir -p "$OUT"
  SOCK="$OUT/sim.sock"
  $ROBOTWIN_PY -m dapm_bench.sim.server --socket "$SOCK" --mode realtime --rtf 1.0 --tier "$TIER" \
    --out "$OUT/server" > "$OUT/server.log" 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null || true' EXIT
  $HEXASHELL_PY -m coact.run_pair --task "$TASK" --seed "$SEED" --sim-socket "$SOCK" --out "$OUT/pair" \
    --set script="$COACT_ROOT/tests/sim/scripts/v2_${S}_{role}.py" --set max_turns=3 > "$OUT/run_pair.log" 2>&1
  wait $SERVER || true
  trap - EXIT
  $HEXASHELL_PY - "$OUT" "$S" <<'PY'
import json, sys
from pathlib import Path

out, scenario = Path(sys.argv[1]), sys.argv[2]
pair = json.loads((out / "pair" / "pair.json").read_text())
news = pair["board"]["events"]
cells = {role: [json.loads(l) for l in next((out / "pair" / role).glob("*/cells.jsonl")).read_text().splitlines()]
         for role in ("manipulator", "perception")}
errors = {role: [c["error"] for c in cs if c["error"] and not str(c["error"]).startswith("EpisodeOver")]
          for role, cs in cells.items()}               # a cell the episode's end cut off is not a failure
assert not any(errors.values()), f"{scenario}: cell errors {errors}"
said = "\n".join(str(c.get("output") or "") for c in cells["manipulator"])
went_home = [e for e in news if e["kind"] == "arm" and e["to"] == "perception" and "went home by itself" in e["text"]]
conflicts = [e for e in news if e["kind"] == "conflict" and e["to"] == "perception"]
if scenario == "yield":
    assert went_home and not conflicts, (went_home, conflicts)
    assert "refused" not in said, said
elif scenario == "conflict":
    assert conflicts and not went_home, (conflicts, went_home)
    assert "refused as expected" in said and "NOT REFUSED" not in said, said
elif scenario == "alert":
    alerts = [e for e in news if e["kind"] == "alert" and e["to"] == "manipulator" and e["sender"] == "perception"]
    assert alerts and alerts[0]["data"]["stopped"] == ["left"], alerts
    assert "stopped as expected" in said and "NOT STOPPED" not in said, said
elif scenario == "idle":
    took = [a for a in pair["board"]["arms"] if a.get("why") == "idle"]
    assert took and (took[0]["arm"], took[0]["from"], took[0]["to"]) == ("left", "manipulator", "perception"), \
        pair["board"]["arms"]
    facts = pair["board"]["facts"]
    assert facts["moving"]["t"] <= took[0]["t"] <= facts["moved"]["t"], (facts, took)   # while it moved the other
    assert facts["moved"]["ok"] is True and facts["moved"]["after"] >= 1, facts["moved"]  # its arm ran on after
    assert abs(facts["left_moved"]["dy"]) > 0.03, facts["left_moved"]   # the server took the new holder's commands
    assert "left taken as expected" in said and "LEFT NOT TAKEN" not in said, said
print(f"{scenario}: OK | news {len(news)} | agents "
      f"{ {r: (a['end'], a['turns']) for r, a in pair['agents'].items()} }")
PY
done
echo "ALL V2 SCENARIOS PASSED $ROOT"
