#!/bin/bash

#SBATCH --job-name=ArchTune
#SBATCH --output=ArchTuneOutput-%j.out
#SBATCH --error=ArchTuneError-%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

echo "Container is being loaded..."

log_section () {
  echo
  echo "==================== $1 ===================="
}

try_cmd () {
  local title="$1"
  shift
  log_section "$title"
  if command -v "${1}" >/dev/null 2>&1; then
    "$@" || true
  else
    echo "Command not found: $1"
  fi
}

cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

echo "MPL is , $MPLCONFIGDIR"
echo "IPY is , $IPYTHONDIR"

log_section "JOB META"
echo "DATE: $(date)"
echo "HOSTNAME: $(hostname)"
echo "PWD: $(pwd)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}"
echo "SLURM_JOB_NAME: ${SLURM_JOB_NAME:-N/A}"
echo "SLURM_NODELIST: ${SLURM_NODELIST:-N/A}"
echo "SLURM_GPUS: ${SLURM_GPUS:-N/A}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-N/A}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-N/A}"

try_cmd "OS" uname -a
try_cmd "CPU (LSCPU)" lscpu
try_cmd "MEMORY" free -h
try_cmd "GPU LIST" nvidia-smi -L
try_cmd "GPU DETAILS" nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu --format=csv

log_section "PYTHON / PACKAGE INFO"
python3 --version
python3 -m pip --version
python3 - <<'PY'
import sys
import platform
print("sys.executable:", sys.executable)
print("platform:", platform.platform())
for pkg in ["tensorflow", "numpy", "pandas", "matplotlib", "skimage"]:
    try:
        m = __import__(pkg if pkg != "skimage" else "skimage")
        print(f"{pkg}:", getattr(m, "__version__", "unknown"))
    except Exception as e:
        print(f"{pkg}: NOT AVAILABLE ({e})")
PY

# Optional overrides:
# export EPOCHS=200
# export SEEDS="42,43,44,45,46"
# export OUTDIR="comparison/arch_tune"
# export INVERSE_LAMBDAS="0.02,0.03,0.04,0.05,0.06"
# export TRANSFORMER_GRID="32,4,64,2,32;32,4,64,3,16;64,4,128,3,16"
# export LDATA_EARLY_EXIT=off
# export LDATA_TARGET_MODE=relative
# export LDATA_TARGET_VALUE=0.9
# export LDATA_TARGET_EPS=1e-6
# export LDATA_TARGET_K=3
# export RESET_PROGRESS=on
# export SKIP_EXISTING=on

log_section "RUN EXPERIMENT"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
OUTDIR="${OUTDIR:-comparison/arch_tune}"
INVERSE_LAMBDAS="${INVERSE_LAMBDAS:-0.02,0.03,0.04,0.05,0.06}"
TRANSFORMER_GRID="${TRANSFORMER_GRID:-32,4,64,2,32;32,4,64,3,16;64,4,128,3,16}"
LDATA_EARLY_EXIT="${LDATA_EARLY_EXIT:-off}"
LDATA_TARGET_MODE="${LDATA_TARGET_MODE:-relative}"
LDATA_TARGET_VALUE="${LDATA_TARGET_VALUE:-0.9}"
LDATA_TARGET_EPS="${LDATA_TARGET_EPS:-1e-6}"
LDATA_TARGET_K="${LDATA_TARGET_K:-3}"
RESET_PROGRESS="${RESET_PROGRESS:-on}"
SKIP_EXISTING="${SKIP_EXISTING:-on}"

PYTHON_BIN=python CONDA_ENV="" \
INVERSE_LAMBDAS="$INVERSE_LAMBDAS" \
TRANSFORMER_GRID="$TRANSFORMER_GRID" \
LDATA_EARLY_EXIT="$LDATA_EARLY_EXIT" \
LDATA_TARGET_MODE="$LDATA_TARGET_MODE" \
LDATA_TARGET_VALUE="$LDATA_TARGET_VALUE" \
LDATA_TARGET_EPS="$LDATA_TARGET_EPS" \
LDATA_TARGET_K="$LDATA_TARGET_K" \
RESET_PROGRESS="$RESET_PROGRESS" \
SKIP_EXISTING="$SKIP_EXISTING" \
bash ./run_arch_tune.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$OUTDIR"
