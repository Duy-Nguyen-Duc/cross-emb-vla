#!/bin/bash
# Conda env for the GR00T N1.5 baseline: NVIDIA Isaac-GR00T at the n1.5-release tag (installed editable from
# GR00T_ROOT), flash-attn, and the nvidia/GR00T-N1.5-3B weights in the Hugging Face cache. The benchmarks still run in
# the main env and talk to baselines/gr00t/server.py, which runs here.
#   bash scripts/setup_gr00t_env.sh
# Variables: GR00T_ENV (gr00t), GR00T_ROOT (../Isaac-GR00T), GR00T_COMMIT, SKIP_WEIGHTS
set -eu -o pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
GR00T_ENV=${GR00T_ENV:-gr00t}
GR00T_ROOT=${GR00T_ROOT:-$ROOT/../Isaac-GR00T}
GR00T_COMMIT=${GR00T_COMMIT:-4af2b622892f7dcb5aae5a3fb70bcb02dc217b96}    # tag n1.5-release
log() { echo "[$(date -u '+%F %T')] setup $*"; }

command -v conda > /dev/null || { echo "conda not found: install Miniconda first"; exit 1; }
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^$GR00T_ENV\s" || { log "creating env $GR00T_ENV"; conda create -y -n "$GR00T_ENV" python=3.10; }
conda activate "$GR00T_ENV"
export PYTHONNOUSERSITE=1

log "Isaac-GR00T at $GR00T_ROOT ($GR00T_COMMIT)"
[ -d "$GR00T_ROOT/.git" ] || git clone https://github.com/NVIDIA/Isaac-GR00T.git "$GR00T_ROOT"
git -C "$GR00T_ROOT" fetch -q --tags || true
git -C "$GR00T_ROOT" checkout -q "$GR00T_COMMIT"
python -m pip install --quiet --upgrade setuptools
python -m pip install --quiet -e "$GR00T_ROOT[base]"
# [base] also pulls the GUI build of OpenCV, which needs libGL; keep only the headless build
if python -m pip show opencv-python > /dev/null 2>&1; then
  python -m pip uninstall --quiet -y opencv-python
  python -m pip install --quiet --force-reinstall --no-deps "opencv-python-headless==4.11.0.86"
fi
python -c "import flash_attn" 2> /dev/null || python -m pip install --quiet --no-build-isolation "flash-attn==2.7.1.post4"

if [ "${SKIP_WEIGHTS:-0}" != 1 ]; then
  log "nvidia/GR00T-N1.5-3B weights"
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('nvidia/GR00T-N1.5-3B'))"
fi

log "import test"
PYTHONPATH="$ROOT:$GR00T_ROOT" python - <<'PY'
import torch
try:
    import pyarrow.parquet
except ImportError as e:
    raise SystemExit(f"pyarrow does not load ({e}); a system libarrow on LD_LIBRARY_PATH is the usual cause: remove "
                     "that directory from LD_LIBRARY_PATH")
from gr00t.experiment.data_config import load_data_config
cfg = load_data_config("baselines.gr00t.data_config:SimDataConfig")
print("gr00t ok, torch", torch.__version__, "cuda", torch.cuda.is_available(), "data config", type(cfg).__name__)
PY
log "done: conda activate $GR00T_ENV; export GR00T_ROOT=$GR00T_ROOT"
