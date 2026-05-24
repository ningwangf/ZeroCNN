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
W_DATA="${5:-1.0}"
W_TV="${6:-1e-4}"
W_DUAL="${7:-0.5}"
W_NORM="${8:-0.2}"
OUTDIR="comparison/method_v2"

python tools/method_v2_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --min-select-epoch "$MIN_SELECT_EPOCH" \
  --dz-scales "$DZ_SCALES" \
  --w-data "$W_DATA" \
  --w-tv "$W_TV" \
  --w-dual "$W_DUAL" \
  --w-norm "$W_NORM" \
  --outdir "$OUTDIR"

echo
echo "Done. Outputs:"
echo "  $OUTDIR/method_v2_metrics_comparison.csv"
echo "  $OUTDIR/method_v2_per_seed_metrics.csv"
echo "  $OUTDIR/method_v2_candidate_metrics.csv"
echo "  $OUTDIR/method_v2_comparison_figure.png"
echo "  $OUTDIR/method_v2_comparison_report.md"
