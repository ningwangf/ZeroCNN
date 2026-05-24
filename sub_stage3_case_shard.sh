#!/bin/bash
#SBATCH --job-name=St3Shard
#SBATCH --output=St3ShardOutput-%j.out
#SBATCH --error=St3ShardError-%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

# Accept positional args first (safe for comma-separated values), then fall back to env vars.
NOTEBOOK="${1:-${NOTEBOOK:-Zero CNN.ipynb}}"
EPOCHS="${2:-${EPOCHS:-200}}"
SEEDS="${3:-${SEEDS:-42,43,44,45,46,47,48,49,50,51}}"
PLANE="${4:-${PLANE:-}}"
ARCH="${5:-${ARCH:-}}"
LOSS="${6:-${LOSS:-}}"
DZ_SCALES="${7:-${DZ_SCALES:-}}"
OUTDIR="${8:-${OUTDIR:-}}"

if [[ -z "$PLANE" || -z "$ARCH" || -z "$LOSS" || -z "$DZ_SCALES" || -z "$OUTDIR" ]]; then
  echo "ERROR: required args missing."
  echo "Usage: sbatch ./sub_stage3_case_shard.sh <notebook> <epochs> <seeds_csv> <plane> <arch> <loss> <dz_scales_csv> <outdir>"
  exit 2
fi

cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

bash ./run_stage3_case_shard.sh "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$PLANE" "$ARCH" "$LOSS" "$DZ_SCALES" "$OUTDIR"
