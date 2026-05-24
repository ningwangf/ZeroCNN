#!/bin/bash
#SBATCH --job-name=LrnDz24GS
#SBATCH --output=LrnDz24GS-%j.out
#SBATCH --error=LrnDz24GS-%j.err
#SBATCH --time=24:00:00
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

python3 -c "import tensorflow as tf; print('TF:', tf.__version__)"
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

NOTEBOOK="${NOTEBOOK:-Zero CNN.ipynb}"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
TOTAL_SHARDS="${TOTAL_SHARDS:-8}"
SHARD_ID="${SHARD_ID:-0}"
OUTROOT="${OUTROOT:-comparison/learnable_dz_24cases_gs_parallel}"
OUTDIR="${OUTROOT}/shard_${SHARD_ID}"

mkdir -p "$OUTDIR"

export SHARD_ID TOTAL_SHARDS OUTDIR
bash run_learnable_dz_24cases_gs.sh "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$OUTDIR"

echo "Done: ${OUTDIR}"
