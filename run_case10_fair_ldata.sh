#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46}"
DZ_SCALES="${4:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
OUTDIR="${5:-comparison/semantic_dz_scan_fair}"

TV_WEIGHT="${TV_WEIGHT:-1e-4}"
LAC_ALPHA="${LAC_ALPHA:-0.5}"
CASES="${CASES:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV="${CONDA_ENV:-}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"

EARLY_EXIT="${EARLY_EXIT:-on}"
TARGET_MODE="${TARGET_MODE:-baseline_median}"
TARGET_VALUE="${TARGET_VALUE:-0.90}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"

echo "==> Running fair shared-L_data dz scan"
echo " notebook:      $NOTEBOOK"
echo " epochs:        $EPOCHS"
echo " seeds:         $SEEDS"
echo " dz_scales:     $DZ_SCALES"
echo " outdir:        $OUTDIR"
echo " tv_weight:     $TV_WEIGHT"
echo " lac_alpha:     $LAC_ALPHA"
echo " cases:         $CASES"
echo " early_exit:    $EARLY_EXIT"
echo " target_mode:   $TARGET_MODE"
echo " target_value:  $TARGET_VALUE"
echo " target_eps:    $TARGET_EPS"
echo " target_k:      $TARGET_K"
echo " bootstrap:     $BOOTSTRAP_SAMPLES"

if [[ -n "$CONDA_ENV" ]]; then
  echo " python:        conda run -n $CONDA_ENV python"
  PY_CMD=(conda run -n "$CONDA_ENV" python)
else
  echo " python:        $PYTHON_BIN"
  PY_CMD=("$PYTHON_BIN")
fi

"${PY_CMD[@]}" tools/dz_scan_cases/run_case10_fair_ldata.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --tv-weight "$TV_WEIGHT" \
  --lac-alpha "$LAC_ALPHA" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --cases "$CASES" \
  --early-exit "$EARLY_EXIT" \
  --target-mode "$TARGET_MODE" \
  --target-value "$TARGET_VALUE" \
  --target-eps "$TARGET_EPS" \
  --target-k "$TARGET_K" \
  --outdir "$OUTDIR"

echo "==> Done"
