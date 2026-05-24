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
METHODS="${3:-2,3,4,5,6,7}"
MIN_SELECT_EPOCH="${4:-20}"
DZ_SCALES="${5:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
OUTDIR="comparison"

python tools/methods2to7_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --methods "$METHODS" \
  --min-select-epoch "$MIN_SELECT_EPOCH" \
  --dz-scales "$DZ_SCALES" \
  --outdir "$OUTDIR"

echo
echo "Done. Master outputs:"
echo "  $OUTDIR/methods2to5_all_metrics_summary.csv"
echo "  $OUTDIR/methods2to5_master_report.md"
echo "Per-method outputs under:"
echo "  $OUTDIR/method2"
echo "  $OUTDIR/method3"
echo "  $OUTDIR/method4"
echo "  $OUTDIR/method5"
echo "  $OUTDIR/method6"
echo "  $OUTDIR/method7"
