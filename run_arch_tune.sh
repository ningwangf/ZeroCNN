#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46}"
OUTDIR="${4:-comparison/arch_tune}"

INVERSE_LAMBDAS="${INVERSE_LAMBDAS:-0.02,0.03,0.04,0.05,0.06}"
TRANSFORMER_GRID="${TRANSFORMER_GRID:-32,4,64,2,32;32,4,64,3,16;64,4,128,3,16}"
LDATA_EARLY_EXIT="${LDATA_EARLY_EXIT:-off}"
LDATA_TARGET_MODE="${LDATA_TARGET_MODE:-relative}"
LDATA_TARGET_VALUE="${LDATA_TARGET_VALUE:-0.9}"
LDATA_TARGET_EPS="${LDATA_TARGET_EPS:-1e-6}"
LDATA_TARGET_K="${LDATA_TARGET_K:-3}"
RESET_PROGRESS="${RESET_PROGRESS:-on}"
SKIP_EXISTING="${SKIP_EXISTING:-on}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV="${CONDA_ENV:-}"

echo "==> Running architecture tuning grid"
echo " notebook:         $NOTEBOOK"
echo " epochs:           $EPOCHS"
echo " seeds:            $SEEDS"
echo " outdir:           $OUTDIR"
echo " inverse_lambdas:  $INVERSE_LAMBDAS"
echo " transformer_grid: $TRANSFORMER_GRID"
echo " l_data stop:      $LDATA_EARLY_EXIT mode=$LDATA_TARGET_MODE value=$LDATA_TARGET_VALUE eps=$LDATA_TARGET_EPS k=$LDATA_TARGET_K"
echo " reset_progress:   $RESET_PROGRESS"
echo " skip_existing:    $SKIP_EXISTING"

if [[ -n "$CONDA_ENV" ]]; then
  echo " python:           conda run -n $CONDA_ENV python"
  PY_CMD=(conda run -n "$CONDA_ENV" python)
else
  echo " python:           $PYTHON_BIN"
  PY_CMD=("$PYTHON_BIN")
fi

"${PY_CMD[@]}" tools/arch_compare/arch_tune_grid.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --outdir "$OUTDIR" \
  --inverse-lambdas "$INVERSE_LAMBDAS" \
  --transformer-grid "$TRANSFORMER_GRID" \
  --ldata-early-exit "$LDATA_EARLY_EXIT" \
  --ldata-target-mode "$LDATA_TARGET_MODE" \
  --ldata-target-value "$LDATA_TARGET_VALUE" \
  --ldata-target-eps "$LDATA_TARGET_EPS" \
  --ldata-target-k "$LDATA_TARGET_K" \
  --reset-progress "$RESET_PROGRESS" \
  --skip-existing "$SKIP_EXISTING" \
  --python-bin "$PYTHON_BIN"

echo "==> Done"
