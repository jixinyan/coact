#!/usr/bin/env bash
# One scripted CoAct episode end to end (no model calls). Run:
#   bash tests/sim/run_pair_smoke.sh
set -euo pipefail
cd "$COACT_ROOT"
TASK=${TASK:-find_in_bins}
TIER=${TIER:-easy}
SEED=$($ROBOTWIN_PY -c "import json, dapm_bench; print(json.load(open(dapm_bench.__path__[0] + '/seeds/$TASK.json'))['$TIER']['dev'][0])")
OUT=$(mktemp -d /tmp/coact_pair.XXXXXX)
SOCK="$OUT/sim.sock"
export HEXA_EGL_DEVICE=${HEXA_EGL_DEVICE:-1}
$ROBOTWIN_PY -m dapm_bench.sim.server --socket "$SOCK" --mode realtime --rtf 1.0 --tier "$TIER" \
  --out "$OUT/server" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
$HEXASHELL_PY -m coact.run_pair --task "$TASK" --seed "$SEED" --sim-socket "$SOCK" --out "$OUT/pair" \
  --set script="$COACT_ROOT/tests/sim/scripts/smoke_{role}.py" --set max_turns=4
wait $SERVER || true
$HEXASHELL_PY - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
pair = json.loads((out / "pair" / "pair.json").read_text())
events = [json.loads(l) for l in (out / "server" / "events.jsonl").read_text().splitlines()]
claims = {e["conn"] for e in events if e["op"] == "claim"}
assert len(claims) >= 2, f"claims from connections {claims}"
assert all(a["turns"] >= 1 for a in pair["agents"].values()), pair["agents"]
assert any(c["right"] == "manipulator" for c in pair["owner_changes"]), pair["owner_changes"]
texts = [e["text"] for e in pair["board"]["events"] if e["kind"] == "message"]
assert "probe" in pair["board"]["facts"], pair["board"]["facts"]
assert any("moved the right arm" in t for t in texts), texts
print("facts", list(pair["board"]["facts"]))
cells = [json.loads(l) for l in next((out / "pair" / "manipulator").glob("*/cells.jsonl")).read_text().splitlines()]
assert all(c["error"] is None for c in cells), [c["error"] for c in cells]
print("claims from connections", sorted(claims), "| messages", len(texts), "| agents", pair["agents"])
PY
echo "PAIR_SMOKE_OK $OUT"
