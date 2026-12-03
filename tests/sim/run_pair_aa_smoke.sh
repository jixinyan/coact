#!/usr/bin/env bash
# One scripted CoAct episode on ActiveArena's S1 end to end (no model calls), from the repository root:
#   source scripts/env.sh && source scripts/activearena/env.sh && HEXASHELL_EGL_DEVICE=3 bash tests/sim/run_pair_aa_smoke.sh
set -euo pipefail
TASK=${TASK:-check_cola_color}
SEED=${SEED:-100000}
OUT=$(mktemp -d /tmp/coact_aa_pair.XXXXXX)
$HEXASHELL_PY -m coact_aa.run_pair --task "$TASK" --seed "$SEED" --out "$OUT" \
  --set script="$PWD/tests/sim/aa_scripts/smoke_{role}.py" --set max_turns=4 | tail -1
$HEXASHELL_PY - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
pair = json.loads((out / "pair.json").read_text())
events = [json.loads(l) for l in (out / "server" / "events.jsonl").read_text().splitlines()]
claims = [e for e in events if e["op"] == "claim"]
assert len({e["conn"] for e in claims}) == 2, claims
assert any("head" in e["parts"] for e in claims), claims
assert any(c.get("right") == "manipulator" for c in pair["owner_changes"]), pair["owner_changes"]
assert "probe" in pair["board"]["facts"], pair["board"]["facts"]
texts = [e["text"] for e in pair["board"]["events"] if e["kind"] == "message"]
assert any("moved the right arm" in t for t in texts), texts
for role in ("manipulator", "perception"):
    cells = [json.loads(l) for l in next((out / role).glob("*/cells.jsonl")).read_text().splitlines()]
    assert all(c["error"] is None for c in cells), (role, [c["error"] for c in cells])
    if role == "manipulator":
        assert "head refused" in "".join(str(c.get("output")) for c in cells), cells
print("server", pair["server"])
PY
echo "AA_PAIR_SMOKE_OK $OUT"
