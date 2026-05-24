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

mkdir -p comparison/scan2

python tools/scan2_loss_selected_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --variant "$VARIANT" \
  --outdir "comparison/scan2"

printf "\nDone. Outputs:\n"
printf '%s\n' "- comparison/scan2/scan2_per_run_metrics.csv"
printf '%s\n' "- comparison/scan2/scan2_metrics_summary.csv"
printf '%s\n' "- comparison/scan2/scan2_best_by_method.csv"
printf '%s\n' "- comparison/scan2/scan2_comparison_figure.png"
printf '%s\n' "- comparison/scan2/scan2_comparison_report.md"
