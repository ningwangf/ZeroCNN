#!/bin/bash

#SBATCH --job-name=SemDz
#SBATCH --output=SemDzOutput-%j.out
#SBATCH --error=SemDzError-%j.err
#SBATCH --time=8:00:00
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
if [[ -f /etc/os-release ]]; then
  log_section "OS RELEASE"
  cat /etc/os-release
fi

try_cmd "CPU (LSCPU)" lscpu
if [[ -f /proc/cpuinfo ]]; then
  log_section "CPU INFO (TOP)"
  grep -m 3 "model name" /proc/cpuinfo || true
fi

try_cmd "MEMORY" free -h
if [[ -f /proc/meminfo ]]; then
  log_section "MEMORY INFO (TOP)"
  head -n 8 /proc/meminfo
fi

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

# Optional tiny patch: sanitize old absolute notebook data paths -> local relative paths.
python3 - <<'PY'
import json, re
nb_path = "Zero CNN.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)
patterns = [
    r"/mnt/lab/People/Ning/ZeroCNN/",
    r"/mnt/lab/People/Ning/ZeroCNN/",
    r"/mnt/lab/People/Ning/ZeroCNN/",
    r"/mnt/lab/People/Ning/ZeroCNN/",
]
changed = False
for cell in nb.get("cells", []):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", []))
    new_src = src
    for p in patterns:
        new_src = re.sub(p, "./", new_src)
    if new_src != src:
        cell["source"] = [new_src]
        changed = True
if changed:
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f)
    print("Notebook path sanitized.")
else:
    print("Notebook path already clean.")
PY

# sanity check
python3 - <<'PY'
import tensorflow as tf
print("TF:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))
print("Built with CUDA:", tf.test.is_built_with_cuda())
try:
    print("Build info:", tf.sysconfig.get_build_info())
except Exception as e:
    print("Build info unavailable:", e)
PY

# Optional overrides (example):
# export EPOCHS=200
# export SEEDS="42,43,44,45,46"
# export DZ_SCALES="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3"
# export OUTDIR="comparison/semantic_dz_scan"
# export TV_WEIGHT=1e-4
# export LAC_ALPHA=0.5
# export CASES=all
# export BOOTSTRAP_SAMPLES=2000
# export SELECTION_ALIGNMENT=off

log_section "RUN EXPERIMENT"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
DZ_SCALES="${DZ_SCALES:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
OUTDIR="${OUTDIR:-comparison/semantic_dz_scan}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
LAC_ALPHA="${LAC_ALPHA:-0.5}"
CASES="${CASES:-all}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"
SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"

# Use container Python directly (no conda needed).
PYTHON_BIN=python CONDA_ENV="" \
EPOCHS="$EPOCHS" \
SEEDS="$SEEDS" \
DZ_SCALES="$DZ_SCALES" \
OUTDIR="$OUTDIR" \
TV_WEIGHT="$TV_WEIGHT" \
LAC_ALPHA="$LAC_ALPHA" \
CASES="$CASES" \
BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
SELECTION_ALIGNMENT="$SELECTION_ALIGNMENT" \
bash ./run_semantic_dz_scan.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$DZ_SCALES" "$OUTDIR"
