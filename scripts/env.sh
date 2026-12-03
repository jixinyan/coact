# The run-time environment: DAPM-Bench's (third_party/dapm-bench/scripts/env.sh), with this checkout first on the
# Python path. Source it from anywhere.
COACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export COACT_ROOT
# shellcheck disable=SC1091
source "$COACT_ROOT/third_party/dapm-bench/scripts/env.sh"
export COACT_WS="${COACT_WS:-$DAPM_WS}"
export PYTHONPATH="$COACT_ROOT:$PYTHONPATH"
