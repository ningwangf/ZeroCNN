#!/bin/bash
#SBATCH --job-name=CaseRptSmk
#SBATCH --output=CaseRptSmk-%j.out
#SBATCH --error=CaseRptSmk-%j.err
#SBATCH --time=04:00:00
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

# Smoke run on 2 representative cases only
export CASES="${CASES:-S-IN-Nm,D-IN-Nm}"
python3 -c "import tensorflow as tf; print('TF:', tf.__version__)"
bash run_casewise_dz_phase_report.sh

echo "Smoke done: comparison/casewise_dz_phase_report/casewise_dz_phase_report.pdf"
