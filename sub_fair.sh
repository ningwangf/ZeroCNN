#!/bin/bash

#SBATCH --job-name=FairDz
#SBATCH --output=FairDzOutput-%j.out
#SBATCH --error=FairDzError-%j.err
#SBATCH --time=8:00:00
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

echo "MPL is , $MPLCONFIGDIR"
echo "IPY is , $IPYTHONDIR"
echo "DATE: $(date)"
echo "HOSTNAME: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST: ${SLURM_NODELIST:-N/A}"
echo "SLURM_GPUS: ${SLURM_GPUS:-N/A}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi -L || true

# Optional overrides:
# export EPOCHS=200
# export SEEDS="42,43,44,45,46"
# export DZ_SCALES="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3"
# export OUTDIR="comparison/semantic_dz_scan_fair"
# export EARLY_EXIT=on
# export TARGET_MODE=baseline_median   # absolute | relative | baseline_median
# export TARGET_VALUE=0.90             # used by absolute/relative
# export TARGET_EPS=1e-6
# export TARGET_K=3

EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
DZ_SCALES="${DZ_SCALES:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
OUTDIR="${OUTDIR:-comparison/semantic_dz_scan_fair}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TARGET_MODE="${TARGET_MODE:-baseline_median}"
TARGET_VALUE="${TARGET_VALUE:-0.90}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"

PYTHON_BIN=python CONDA_ENV="" \
EPOCHS="$EPOCHS" \
SEEDS="$SEEDS" \
DZ_SCALES="$DZ_SCALES" \
OUTDIR="$OUTDIR" \
EARLY_EXIT="$EARLY_EXIT" \
TARGET_MODE="$TARGET_MODE" \
TARGET_VALUE="$TARGET_VALUE" \
TARGET_EPS="$TARGET_EPS" \
TARGET_K="$TARGET_K" \
bash ./run_case10_fair_ldata.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$DZ_SCALES" "$OUTDIR"
