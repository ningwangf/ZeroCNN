#!/bin/bash
#SBATCH --job-name=DzOnly
#SBATCH --output=DzOnly-%j.out
#SBATCH --error=DzOnly-%j.err
#SBATCH --time=06:00:00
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

bash run_dz_only_calibration.sh

echo "Done: comparison/dz_only_calibration"

