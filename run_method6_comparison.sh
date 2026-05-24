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

EPOCHS="${1:-80}"
SEEDS="${2:-42,43,44}"
MIN_SELECT_EPOCH="${3:-20}"
DZ_SCALES="${4:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
OUTDIR="comparison"

python tools/methods2to7_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --methods "6" \
  --min-select-epoch "$MIN_SELECT_EPOCH" \
  --dz-scales "$DZ_SCALES" \
  --outdir "$OUTDIR"

echo
echo "Done. Method6 outputs:"
echo "  $OUTDIR/method6/method6_metrics_comparison.csv"
echo "  $OUTDIR/method6/method6_per_seed_metrics.csv"
echo "  $OUTDIR/method6/method6_comparison_figure.png"
echo "  $OUTDIR/method6/method6_comparison_report.md"
