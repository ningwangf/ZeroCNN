#!/bin/bash
#SBATCH --job-name=SelAlignFig
#SBATCH --output=SelAlignFig-%j.out
#SBATCH --error=SelAlignFig-%j.err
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

bash run_selection_alignment_scatter.sh

echo "Done: comparison/learnable_dz_selection_alignment_scatter.png"

