#!/usr/bin/env bash
set -euo pipefail

EPOCHS="${1:-80}"
SEEDS="${2:-42,43,44}"
DZ_SCALES="${3:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
VARIANT="${4:-original}"

cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

mkdir -p comparison/scanP

python tools/scan_single_polarity_loss_selected.py \
  --mode plus \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --variant "$VARIANT" \
  --outdir "comparison/scanP"

printf "\nDone. Outputs:\n"
printf '%s\n' "- comparison/scanP/scanP_per_run_metrics.csv"
printf '%s\n' "- comparison/scanP/scanP_metrics_summary.csv"
printf '%s\n' "- comparison/scanP/scanP_best_dz.csv"
printf '%s\n' "- comparison/scanP/scanP_comparison_figure.png"
printf '%s\n' "- comparison/scanP/scanP_comparison_report.md"
