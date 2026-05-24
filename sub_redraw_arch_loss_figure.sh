#!/bin/bash

#SBATCH --job-name=RedrawFig1
#SBATCH --output=RedrawFig1Output-%j.out
#SBATCH --error=RedrawFig1Error-%j.err
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

cd /mnt/lab/People/Ning/ZeroCNN

# Ensure plotting dependencies are present in container user space.
python3 -m pip install --user --no-cache-dir matplotlib pandas

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

SUMMARY_CSV="${SUMMARY_CSV:-comparison/arch_loss_dz_scan/summary_by_case_dz.csv}"
OUT_PNG="${OUT_PNG:-comparison/arch_loss_dz_scan/arch_loss_dz_curves.png}"

python tools/arch_compare/redraw_arch_loss_figure.py \
  --summary "$SUMMARY_CSV" \
  --out "$OUT_PNG" \
  --copy-to-paper

echo "==> Done. Figure: $OUT_PNG"
echo "==> Paper figure: paper/fig/arch_loss_dz_curves.png"
