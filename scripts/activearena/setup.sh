#!/usr/bin/env bash
# One-time, idempotent setup of the ActiveArena simulator, following ActiveArena's README
# (conda env from environment.yml, script/_install.sh, script/_download_assets.sh,
# script/download_activearena_assets.py), with its env and data OUTSIDE every checkout:
#   bash scripts/activearena/setup.sh [STAGE ...]
# Stages (no argument = all, in this order):
#   clone    ActiveArena @ $AA_COMMIT into $AA_ROOT
#   conda    $AA_VENV: python 3.10, pip, ffmpeg, vulkan-tools (environment.yml) plus a CUDA 12.1 build
#            toolchain (nvcc + headers, gcc/g++ 12) to compile PyTorch3D and cuRobo against torch 2.4.1+cu121
#            (for machines with only CUDA 12.8/13 and gcc 13, which CUDA 12.1 rejects)
#   install  ActiveArena's script/_install.sh (requirements, PyTorch3D, the sapien/mplib patches, cuRobo)
#   assets   the RoboTwin 2.0 base archives @ 981c92a (ActiveArena's assets/_download.py is not in its git
#            tree, so the same snapshot_download is written here), ActiveArena's own button/Astribot assets and
#            the RMBench button/number-card objects its counting tasks press (script/download_rmbench_info_assets.py)
#   check    imports, and ActiveArena's script/test_render.py (SAPIEN renders) on $AA_GPU
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
CONDA="${CONDA:-$HOME/miniforge3/bin/conda}"
AA_GPU="${AA_GPU:-7}"
LOGS="$AA_DATA/logs"; mkdir -p "$LOGS"
log() { printf '[aa-setup %s] %s\n' "$(date +%T)" "$*"; }

activate() {  # the conda env's activation scripts set CC/CXX and nvcc's host compiler
  set +u
  # shellcheck disable=SC1091
  source "$(dirname "$CONDA")/activate" "$AA_VENV"
  set -u
  export CUDA_HOME="$AA_VENV" CUDA_INC_PATH="$AA_VENV/targets/x86_64-linux/include"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}" MAX_JOBS="${MAX_JOBS:-16}" FORCE_CUDA=1
}

stage_clone() {
  if [ -d "$AA_ROOT/.git" ]; then
    log "checkout present: $AA_ROOT @ $(git -C "$AA_ROOT" rev-parse --short HEAD)"
  else
    mkdir -p "$AA_DATA"
    git clone -q https://github.com/leeibo/ActiveArena.git "$AA_ROOT"
  fi
  git -C "$AA_ROOT" checkout -q --detach "$AA_COMMIT"
}

stage_conda() {
  if [ -x "$AA_PY" ] && [ -x "$AA_VENV/bin/nvcc" ]; then log "conda env present: $AA_VENV"; return; fi
  "$CONDA" create -y -q -p "$AA_VENV" -c conda-forge --override-channels \
    python=3.10 pip ffmpeg vulkan-tools \
    cuda-version=12.1 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvtx-dev cuda-profiler-api \
    libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev \
    gcc_linux-64=12 gxx_linux-64=12
  log "conda env $AA_VENV: $("$AA_PY" -V), $("$AA_VENV/bin/nvcc" --version | tail -1)"
}

stage_install() {
  if "$AA_PY" -c "import torch, sapien, mplib, curobo, pytorch3d" 2>/dev/null; then
    log "packages present"; return
  fi
  activate
  python -m pip install -q ninja  # parallel builds of PyTorch3D's and cuRobo's extensions
  ( cd "$AA_ROOT" && bash script/_install.sh ) 2>&1 | tee "$LOGS/install.log"
}

stage_assets() {
  activate
  cd "$AA_ROOT/assets" 2>/dev/null || { mkdir -p "$AA_ROOT/assets"; cd "$AA_ROOT/assets"; }
  if [ ! -d embodiments ] || [ ! -d objects ] || [ ! -d background_texture ]; then
    cat > _download.py <<'EOF'
# the RoboTwin 2.0 base assets at the revision of ActiveArena's docs/UPSTREAM_SNAPSHOTS.md
from huggingface_hub import snapshot_download

snapshot_download(repo_id="TianxingChen/RoboTwin2.0", repo_type="dataset",
                  revision="981c92aa34d8f94d4cff47e0d5bc2f7d4e0af042",
                  allow_patterns=["background_texture.zip", "embodiments.zip", "objects.zip"],
                  local_dir=".", resume_download=True)
EOF
    ( cd "$AA_ROOT" && bash script/_download_assets.sh < /dev/null ) 2>&1 | tee "$LOGS/assets.log"
  else
    log "base assets present"
  fi
  ( cd "$AA_ROOT" && python script/download_activearena_assets.py ) 2>&1 | tee -a "$LOGS/assets.log"
  ( cd "$AA_ROOT" && python script/download_rmbench_info_assets.py ) 2>&1 | tee -a "$LOGS/assets.log"
}

stage_check() {
  activate
  cd "$AA_ROOT"
  python -c "import torch, sapien, mplib, curobo, yaml, h5py; print('ActiveArena imports OK', torch.__version__, torch.cuda.is_available())"
  CUDA_VISIBLE_DEVICES="$AA_GPU" python script/test_render.py
}

STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=(clone conda install assets check)
for s in "${STAGES[@]}"; do log "stage $s"; "stage_$s"; done
log done
