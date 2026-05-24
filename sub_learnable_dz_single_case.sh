#!/bin/bash
#SBATCH --job-name=LrnDz1
#SBATCH --output=LrnDz1-%j.out
#SBATCH --error=LrnDz1-%j.err
#SBATCH --time=12:00:00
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

bash run_learnable_dz_single_case.sh

echo "Done: comparison/learnable_dz_single_case"

