#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46}"
OUTDIR="${4:-comparison/arch_compare}"

LAMBDA_INV="${LAMBDA_INV:-0.1}"
LAMBDA_INV_LIST="${LAMBDA_INV_LIST:-}"
T_EMBED="${T_EMBED:-32}"
T_HEADS="${T_HEADS:-4}"
T_FF="${T_FF:-64}"
T_DEPTH="${T_DEPTH:-2}"
T_PATCH="${T_PATCH:-32}"
LDATA_EARLY_EXIT="${LDATA_EARLY_EXIT:-off}"
LDATA_TARGET_MODE="${LDATA_TARGET_MODE:-relative}"
LDATA_TARGET_VALUE="${LDATA_TARGET_VALUE:-0.9}"
LDATA_TARGET_EPS="${LDATA_TARGET_EPS:-1e-6}"
LDATA_TARGET_K="${LDATA_TARGET_K:-3}"
RESET_PROGRESS="${RESET_PROGRESS:-off}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV="${CONDA_ENV:-}"

echo "==> Running architecture comparison (baseline / inverse-consistency / transformer+unet)"
echo " notebook:    $NOTEBOOK"
echo " epochs:      $EPOCHS"
echo " seeds:       $SEEDS"
echo " outdir:      $OUTDIR"
echo " lambda_inv:  $LAMBDA_INV"
echo " lambda_list: ${LAMBDA_INV_LIST:-<none>}"
echo " transformer: embed=$T_EMBED heads=$T_HEADS ff=$T_FF depth=$T_DEPTH patch=$T_PATCH"
echo " l_data stop: $LDATA_EARLY_EXIT mode=$LDATA_TARGET_MODE value=$LDATA_TARGET_VALUE eps=$LDATA_TARGET_EPS k=$LDATA_TARGET_K"
echo " reset_progress: $RESET_PROGRESS"

if [[ -n "$CONDA_ENV" ]]; then
  echo " python:      conda run -n $CONDA_ENV python"
  PY_CMD=(conda run -n "$CONDA_ENV" python)
else
  echo " python:      $PYTHON_BIN"
  PY_CMD=("$PYTHON_BIN")
fi

"${PY_CMD[@]}" tools/arch_compare/compare_three_models.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --lambda-inv "$LAMBDA_INV" \
  --lambda-inv-list "$LAMBDA_INV_LIST" \
  --t-embed "$T_EMBED" \
  --t-heads "$T_HEADS" \
  --t-ff "$T_FF" \
  --t-depth "$T_DEPTH" \
  --t-patch "$T_PATCH" \
  --ldata-early-exit "$LDATA_EARLY_EXIT" \
  --ldata-target-mode "$LDATA_TARGET_MODE" \
  --ldata-target-value "$LDATA_TARGET_VALUE" \
  --ldata-target-eps "$LDATA_TARGET_EPS" \
  --ldata-target-k "$LDATA_TARGET_K" \
  --reset-progress "$RESET_PROGRESS" \
  --outdir "$OUTDIR"

echo "==> Done"
