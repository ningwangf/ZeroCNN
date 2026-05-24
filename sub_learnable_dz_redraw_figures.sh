#!/bin/bash
#SBATCH --job-name=LrnDzFig
#SBATCH --output=LrnDzFig-%j.out
#SBATCH --error=LrnDzFig-%j.err
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

ROOT="/mnt/lab/People/Ning/ZeroCNN"
cd "$ROOT"

echo "PWD: $(pwd)"
echo "HOST: $(hostname)"
echo "DATE: $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

python3 -m pip install --user -q matplotlib pandas

# Safe default: ignore inherited OUTDIR unless explicitly requested.
if [[ "${USE_OUTDIR_ENV:-0}" == "1" && -n "${OUTDIR:-}" ]]; then
  export OUTDIR
else
  unset OUTDIR || true
fi
export MODE="${MODE:-non_gs}"
export BASE_CASE="${BASE_CASE:-S-BN-Dt}"
export BEST_CASE="${BEST_CASE:-S-IN-Hy}"
export COPY_TO_PAPER="${COPY_TO_PAPER:-on}"

bash run_learnable_dz_redraw_figures.sh

echo "Done: redraw script finished."
