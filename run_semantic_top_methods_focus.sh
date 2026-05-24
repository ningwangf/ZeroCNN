#!/usr/bin/env bash
set -euo pipefail

# Focused rerun for top candidates near dz=1.0 with more seeds.
NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46,47,48,49,50,51}"
DZ_SCALES="${4:-0.9,1.0,1.1}"
OUTDIR="${5:-comparison/semantic_top_focus}"

export CASES="${CASES:-D-norm,D-hybrid,S-base,S-norm,S-hybrid,D-base}"
export BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-5000}"
export SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"

echo "==> Running semantic top-method focus"
echo " cases:      $CASES"
echo " seeds:      $SEEDS"
echo " dz_scales:  $DZ_SCALES"
echo " outdir:     $OUTDIR"

bash ./run_case10_dz_scan.sh "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$DZ_SCALES" "$OUTDIR"

echo "==> Generating paper tables for focus run"
python tools/dz_scan_cases/generate_paper_tables.py --indir "$OUTDIR" --outdir "$OUTDIR/paper_tables"
