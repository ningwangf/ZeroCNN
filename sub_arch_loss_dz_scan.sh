#!/bin/bash

#SBATCH --job-name=ArchLossDz
#SBATCH --output=ArchLossDzOutput-%j.out
#SBATCH --error=ArchLossDzError-%j.err
#SBATCH --time=36:00:00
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
# export OUTDIR="comparison/arch_loss_dz_scan"
# export DZ_SCALES="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3"
# export PLANES="single,dual"
# export ARCHITECTURES="BN,IN,TE"
# export LOSSES="Dt,Nm,Tv,Hy"
# export HYBRID_ALPHA=0.5
# export TV_WEIGHT=1e-4
# export LAMBDA_INV=0.03
# export EARLY_EXIT=on
# export TARGET_MODE=bn_data_median
# export TARGET_VALUE=0.9
# export TARGET_EPS=1e-6
# export TARGET_K=3
# export SELECTION_ALIGNMENT=off
# export BOOTSTRAP_SAMPLES=2000

log_section "RUN EXPERIMENT"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
OUTDIR="${OUTDIR:-comparison/arch_loss_dz_scan}"
DZ_SCALES="${DZ_SCALES:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
PLANES="${PLANES:-single,dual}"
ARCHITECTURES="${ARCHITECTURES:-BN,IN,TE}"
LOSSES="${LOSSES:-Dt,Nm,Tv,Hy}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"
LAMBDA_INV="${LAMBDA_INV:-0.03}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TARGET_MODE="${TARGET_MODE:-bn_data_median}"
TARGET_VALUE="${TARGET_VALUE:-0.9}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"
SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"

PYTHON_BIN=python CONDA_ENV="" \
DZ_SCALES="$DZ_SCALES" \
PLANES="$PLANES" \
ARCHITECTURES="$ARCHITECTURES" \
LOSSES="$LOSSES" \
TV_WEIGHT="$TV_WEIGHT" \
HYBRID_ALPHA="$HYBRID_ALPHA" \
LAMBDA_INV="$LAMBDA_INV" \
EARLY_EXIT="$EARLY_EXIT" \
TARGET_MODE="$TARGET_MODE" \
TARGET_VALUE="$TARGET_VALUE" \
TARGET_EPS="$TARGET_EPS" \
TARGET_K="$TARGET_K" \
SELECTION_ALIGNMENT="$SELECTION_ALIGNMENT" \
BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
bash ./run_arch_loss_dz_scan.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$OUTDIR"
