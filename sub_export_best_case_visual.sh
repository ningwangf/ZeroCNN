#!/bin/bash

#SBATCH --job-name=BestCaseVis
#SBATCH --output=BestCaseVisOutput-%j.out
#SBATCH --error=BestCaseVisError-%j.err
#SBATCH --time=02:00:00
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

python tools/arch_compare/export_case_visuals.py \
  --notebook "Zero CNN.ipynb" \
  --all-runs "comparison/arch_loss_dz_scan/all_runs.csv" \
  --baseline-case-id "S-BN-Dt" \
  --baseline-dz-scale 1.0 \
  --case-id "S-IN-Nm" \
  --dz-scale 0.8 \
  --epochs 200 \
  --outdir "comparison/case_visuals" \
  --outname "s_in_nm_dz08_comparison.png" \
  --copy-to-paper

echo "==> Done."
echo "comparison: comparison/case_visuals/s_in_nm_dz08_comparison.png"
echo "paper fig:   paper/fig/s_in_nm_case_visual_comparison.png"
