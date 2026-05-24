#!/bin/bash
#SBATCH --job-name=LrnDzMrg
#SBATCH --output=LrnDzMrg-%j.out
#SBATCH --error=LrnDzMrg-%j.err
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

ROOT="/mnt/lab/People/Ning/ZeroCNN"
cd "$ROOT"

INDIR="${INDIR:-comparison/learnable_dz_24cases_parallel}"
OUTDIR="${OUTDIR:-comparison/learnable_dz_24cases}"
EXPECTED_SHARDS="${EXPECTED_SHARDS:-7}"
STRICT_SHARDS="${STRICT_SHARDS:-1}"

python3 -m pip install --user --no-cache-dir pandas
python3 tools/arch_compare/merge_learnable_dz_24cases.py \
  --indir "$INDIR" \
  --outdir "$OUTDIR" \
  --expected-shards "$EXPECTED_SHARDS" \
  --strict-shards "$STRICT_SHARDS"

echo "Done: ${OUTDIR}"
