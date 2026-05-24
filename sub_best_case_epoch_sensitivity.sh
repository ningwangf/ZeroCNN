#!/bin/bash
#SBATCH --job-name=BestEpSens
#SBATCH --output=BestEpSens-%j.out
#SBATCH --error=BestEpSens-%j.err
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

bash run_best_case_epoch_sensitivity.sh

echo "Done: comparison/best_case_epoch_sensitivity"

