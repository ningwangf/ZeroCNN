#!/bin/bash

#SBATCH --job-name=ArchCmp
#SBATCH --output=ArchCmpOutput-%j.out
#SBATCH --error=ArchCmpError-%j.err
#SBATCH --time=16:00:00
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
# export SEEDS="42,43,44,45,46,47,48,49,50,51"
# export OUTDIR="comparison/arch_compare_latest"
# export LAMBDA_INV=0.1
# export LAMBDA_INV_LIST="0.01,0.03,0.1"
# export T_EMBED=32
# export T_HEADS=4
# export T_FF=64
# export T_DEPTH=2
# export T_PATCH=32
# export LDATA_EARLY_EXIT=off
# export LDATA_TARGET_MODE=relative
# export LDATA_TARGET_VALUE=0.9
# export LDATA_TARGET_EPS=1e-6
# export LDATA_TARGET_K=3
# export RESET_PROGRESS=on

log_section "RUN EXPERIMENT"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46,47,48,49,50,51}"
OUTDIR="${OUTDIR:-comparison/arch_compare_latest}"
LAMBDA_INV="${LAMBDA_INV:-0.1}"
LAMBDA_INV_LIST="${LAMBDA_INV_LIST:-0.01,0.03,0.1}"
T_EMBED="${T_EMBED:-32}"
T_HEADS="${T_HEADS:-4}"
T_FF="${T_FF:-64}"
T_DEPTH="${T_DEPTH:-2}"
T_PATCH="${T_PATCH:-32}"
LDATA_EARLY_EXIT="${LDATA_EARLY_EXIT:-off}"
LDATA_TARGET_MODE="${LDATA_TARGET_MODE:-relative}"
LDATA_TARGET_VALUE="${LDATA_TARGET_VALUE:-0.9}"
LDATA_TARGET_EPS="${LDATA_TARGET_EPS:-1e-6}"
LDATA_TARGET_K="${LDATA_TARGET_K:-3}"
RESET_PROGRESS="${RESET_PROGRESS:-on}"

PYTHON_BIN=python CONDA_ENV="" \
LAMBDA_INV="$LAMBDA_INV" \
LAMBDA_INV_LIST="$LAMBDA_INV_LIST" \
T_EMBED="$T_EMBED" \
T_HEADS="$T_HEADS" \
T_FF="$T_FF" \
T_DEPTH="$T_DEPTH" \
T_PATCH="$T_PATCH" \
LDATA_EARLY_EXIT="$LDATA_EARLY_EXIT" \
LDATA_TARGET_MODE="$LDATA_TARGET_MODE" \
LDATA_TARGET_VALUE="$LDATA_TARGET_VALUE" \
LDATA_TARGET_EPS="$LDATA_TARGET_EPS" \
LDATA_TARGET_K="$LDATA_TARGET_K" \
RESET_PROGRESS="$RESET_PROGRESS" \
bash ./run_arch_compare.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$OUTDIR"
