#!/bin/bash

#SBATCH --job-name=ArchLossDzGS
#SBATCH --output=ArchLossDzGSOutput-%j.out
#SBATCH --error=ArchLossDzGSError-%j.err
#SBATCH --time=36:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

echo "DATE: $(date)"
echo "HOSTNAME: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}"
echo "SLURM_JOB_NAME: ${SLURM_JOB_NAME:-N/A}"
echo "SLURM_NODELIST: ${SLURM_NODELIST:-N/A}"
echo "SLURM_GPUS: ${SLURM_GPUS:-N/A}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi -L || true

EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
OUTDIR="${OUTDIR:-comparison/arch_loss_dz_scan_gs}"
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
GS_STEPS="${GS_STEPS:-10}"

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
GS_STEPS="$GS_STEPS" \
bash ./run_arch_loss_dz_scan_gs.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS" "$OUTDIR"
