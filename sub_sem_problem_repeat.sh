#!/bin/bash

#SBATCH --job-name=SemProbRep
#SBATCH --output=SemProbRepOutput-%j.out
#SBATCH --error=SemProbRepError-%j.err
#SBATCH --time=6:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

echo "Container is being loaded..."
cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

echo "DATE: $(date)"
echo "HOSTNAME: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST: ${SLURM_NODELIST:-N/A}"
echo "SLURM_GPUS: ${SLURM_GPUS:-N/A}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi -L || true

# Optional overrides:
# export EPOCHS=200
# export REPEATS=5
# export OUTROOT="comparison/semantic_problem_repeats"
# export CATASTROPHIC_THRESHOLD=1.0

EPOCHS="${EPOCHS:-200}"
REPEATS="${REPEATS:-5}"
OUTROOT="${OUTROOT:-comparison/semantic_problem_repeats}"
CATASTROPHIC_THRESHOLD="${CATASTROPHIC_THRESHOLD:-1.0}"

python tools/dz_scan_cases/repeat_problem_points.py \
  --script "./run_case10_dz_scan.sh" \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --repeats "$REPEATS" \
  --outroot "$OUTROOT" \
  --catastrophic-threshold "$CATASTROPHIC_THRESHOLD"
