#!/bin/bash
#SBATCH --job-name=V2Stage3
#SBATCH --output=V2Stage3Output-%j.out
#SBATCH --error=V2Stage3Error-%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab
set -euo pipefail
cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image
export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46,47,48,49,50,51}"
bash ./run_arch_loss_dz_scan_v2_alignment.sh "Zero CNN.ipynb" "$EPOCHS" "$SEEDS"
