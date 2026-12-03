# Run-time environment of the ActiveArena simulator; source it after scripts/env.sh
# (source scripts/activearena/env.sh && ...). Everything ActiveArena needs lives
# outside the checkout:
#   $AA_VENV   conda env (Python 3.10, torch 2.4.1+cu121, sapien 3.0.0b1, mplib 0.2.1, cuRobo d64c4b0)
#   $AA_DATA   data dir: the ActiveArena checkout ($AA_ROOT, pinned to $AA_COMMIT) with its assets/,
#              envs/curobo source, and logs
COACT_WS="${COACT_WS:-$HOME/workspace}"
export AA_VENV="${AA_VENV:-$COACT_WS/venvs/coact-activearena}"
export AA_DATA="${AA_DATA:-$COACT_WS/data/coact-activearena}"
export AA_ROOT="${AA_ROOT:-$AA_DATA/ActiveArena}"
export AA_COMMIT="1bf2c77b8d3ab978fc5b4599a69d017f593edbe8"
export AA_PY="$AA_VENV/bin/python"
# ActiveArena's own launcher variables (docs/UPSTREAM_SNAPSHOTS.md)
export ACTIVEARENA_ROOT="$AA_ROOT" ACTIVEARENA_PYTHON="$AA_PY"
export ACTIVEARENA_CUROBO_SRC="$AA_ROOT/envs/curobo/src" ACTIVEARENA_CUDA_HOME="$AA_VENV"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$AA_DATA/torch_extensions}"
# SAPIEN renders through Vulkan; the NVIDIA ICD is under /etc or /usr/share
for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json; do
  [ -f "$icd" ] && { export VK_ICD_FILENAMES="$icd"; break; }
done
# the RoboTwin asset variables of scripts/env.sh point at the other benchmark's assets: drop them
unset ROBOTWIN_ASSETS_ROOT ROBOTWIN_ASSETS_PATH ASSETS_PATH
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
