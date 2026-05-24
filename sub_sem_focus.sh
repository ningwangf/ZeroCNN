#!/bin/bash

#SBATCH --job-name=SemFocus
#SBATCH --output=SemFocusOutput-%j.out
#SBATCH --error=SemFocusError-%j.err
#SBATCH --time=12:00:00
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
# export FOCUS_MODE=both            # top | align | both
# export EPOCHS=200
# export SEEDS="42,43,44,45,46,47,48,49,50,51"
# export TOP_DZ_SCALES="0.9,1.0,1.1"
# export ALIGN_DZ_SCALES="1.0"
# export TOP_OUTDIR="comparison/semantic_top_focus"
# export ALIGN_OUTDIR="comparison/semantic_alignment_focus"
# export CASES="D-norm,D-hybrid,S-base,S-norm,S-hybrid,D-base"
# export BOOTSTRAP_SAMPLES=5000

FOCUS_MODE="${FOCUS_MODE:-both}"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46,47,48,49,50,51}"
TOP_DZ_SCALES="${TOP_DZ_SCALES:-0.9,1.0,1.1}"
ALIGN_DZ_SCALES="${ALIGN_DZ_SCALES:-1.0}"
TOP_OUTDIR="${TOP_OUTDIR:-comparison/semantic_top_focus}"
ALIGN_OUTDIR="${ALIGN_OUTDIR:-comparison/semantic_alignment_focus}"
CASES="${CASES:-D-norm,D-hybrid,S-base,S-norm,S-hybrid,D-base}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-5000}"

log_section "RUN FOCUSED EXPERIMENTS"
echo "FOCUS_MODE: $FOCUS_MODE"
echo "EPOCHS: $EPOCHS"
echo "SEEDS: $SEEDS"
echo "CASES: $CASES"
echo "BOOTSTRAP_SAMPLES: $BOOTSTRAP_SAMPLES"

if [[ "$FOCUS_MODE" == "top" || "$FOCUS_MODE" == "both" ]]; then
  log_section "TOP METHODS FOCUS RUN"
  PYTHON_BIN=python CONDA_ENV="" \
  CASES="$CASES" \
  BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
  SELECTION_ALIGNMENT=off \
  bash ./run_semantic_top_methods_focus.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$TOP_DZ_SCALES" "$TOP_OUTDIR"
fi

if [[ "$FOCUS_MODE" == "align" || "$FOCUS_MODE" == "both" ]]; then
  log_section "SELECTION-ALIGNMENT FOCUS RUN"
  PYTHON_BIN=python CONDA_ENV="" \
  CASES="$CASES" \
  BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
  SELECTION_ALIGNMENT=on \
  bash ./run_semantic_selection_alignment_focus.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$ALIGN_DZ_SCALES" "$ALIGN_OUTDIR"
fi

log_section "DONE"
echo "Top focus outdir: $TOP_OUTDIR"
echo "Alignment outdir: $ALIGN_OUTDIR"
