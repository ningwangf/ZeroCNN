#!/bin/bash
#SBATCH --job-name=LrnDzRpt
#SBATCH --output=LrnDzRpt-%j.out
#SBATCH --error=LrnDzRpt-%j.err
#SBATCH --time=01:00:00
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

# Ensure plotting libs exist in the container user environment.
python3 -m pip install --user -q matplotlib pandas

bash run_learnable_dz_report.sh

echo "Done: comparison/learnable_dz_single_case/learnable_dz_experiment_report.pdf"

