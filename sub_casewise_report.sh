#!/bin/bash
#SBATCH --job-name=CasewiseRpt
#SBATCH --output=CasewiseRpt-%j.out
#SBATCH --error=CasewiseRpt-%j.err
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

# Optional: if your cluster requires a container wrapper, set CONTAINER_PREFIX
# when submitting, e.g.:
# sbatch --export=ALL,CONTAINER_PREFIX='apptainer exec --nv /path/to/tf.sif' sub_casewise_report.sh
python3 -c "import tensorflow as tf; print('TF:', tf.__version__)"
bash run_casewise_dz_phase_report.sh

echo "Done: comparison/casewise_dz_phase_report/casewise_dz_phase_report.pdf"
