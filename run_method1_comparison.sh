#!/usr/bin/env zsh
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

EPOCHS="${1:-40}"
SEEDS="${2:-42,43,44}"
OUTDIR="comparison/method1"

python tools/method1_validation_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --outdir "$OUTDIR"

echo
echo "Done. Outputs:"
echo "  $OUTDIR/method1_metrics_comparison.csv"
echo "  $OUTDIR/method1_per_seed_metrics.csv"
echo "  $OUTDIR/method1_comparison_figure.png"
echo "  $OUTDIR/method1_comparison_report.md"
