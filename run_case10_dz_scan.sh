#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46}"
DZ_SCALES="${4:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
OUTDIR="${5:-comparison/semantic_dz_scan}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
LAC_ALPHA="${LAC_ALPHA:-0.5}"
CASES="${CASES:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV="${CONDA_ENV:-}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"
SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"

echo "==> Running semantic dz scan (S/D x base/tv/norm/hybrid)"
echo " notebook:   $NOTEBOOK"
echo " epochs:     $EPOCHS"
echo " seeds:      $SEEDS"
echo " dz_scales:  $DZ_SCALES"
echo " outdir:     $OUTDIR"
echo " tv_weight:  $TV_WEIGHT"
echo " lac_alpha:  $LAC_ALPHA"
echo " cases:      $CASES"
echo " bootstrap:  $BOOTSTRAP_SAMPLES"
echo " alignment:  $SELECTION_ALIGNMENT"
if [[ -n "$CONDA_ENV" ]]; then
  echo " python:     conda run -n $CONDA_ENV python"
  PY_CMD=(conda run -n "$CONDA_ENV" python)
else
  echo " python:     $PYTHON_BIN"
  PY_CMD=("$PYTHON_BIN")
fi

"${PY_CMD[@]}" tools/dz_scan_cases/run_case10_dz_scan.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --tv-weight "$TV_WEIGHT" \
  --lac-alpha "$LAC_ALPHA" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --selection-alignment "$SELECTION_ALIGNMENT" \
  --cases "$CASES" \
  --outdir "$OUTDIR"

echo "==> Done"
