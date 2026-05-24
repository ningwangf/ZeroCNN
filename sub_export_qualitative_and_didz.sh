#!/bin/bash

#SBATCH --job-name=QualDidz
#SBATCH --output=QualDidzOutput-%j.out
#SBATCH --error=QualDidzError-%j.err
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

python tools/arch_compare/export_qualitative_and_didz.py \
  --notebook "Zero CNN.ipynb" \
  --all-runs "comparison/arch_loss_dz_scan/all_runs.csv" \
  --best-case-id "S-IN-Nm" \
  --best-dz-scale 0.8 \
  --baseline-case-id "S-BN-Dt" \
  --baseline-dz-scale 1.0 \
  --tie-dz-scale 1.0 \
  --didz-ref-dz-scale 1.0 \
  --epochs 200 \
  --outdir "comparison/qualitative_didz" \
  --copy-to-paper

echo "==> Done."
echo "outdir: comparison/qualitative_didz"
echo "paper figs: paper/fig/qual_* and paper/fig/didz_*"
