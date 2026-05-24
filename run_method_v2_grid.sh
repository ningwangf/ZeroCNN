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
MIN_SELECT_EPOCH="${3:-10}"
DZ_SCALES="${4:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
W_DATA_LIST="${5:-1.0}"
W_TV_LIST="${6:-3e-5,1e-4,3e-4}"
W_DUAL_LIST="${7:-0.2,0.5,1.0}"
W_NORM_LIST="${8:-0.0,0.1,0.2,0.4}"
TOP_K="${9:-10}"
BASE_OUTDIR="comparison/method_v2_grid"

python tools/method_v2_grid_search.py \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --min-select-epoch "$MIN_SELECT_EPOCH" \
  --dz-scales "$DZ_SCALES" \
  --w-data-list "$W_DATA_LIST" \
  --w-tv-list "$W_TV_LIST" \
  --w-dual-list "$W_DUAL_LIST" \
  --w-norm-list "$W_NORM_LIST" \
  --top-k "$TOP_K" \
  --base-outdir "$BASE_OUTDIR" \
  --python "python"

echo
echo "Done. Grid outputs:"
echo "  $BASE_OUTDIR/v2_grid_summary.csv"
echo "  $BASE_OUTDIR/v2_grid_top_configs.csv"
echo "  $BASE_OUTDIR/v2_grid_report.md"
