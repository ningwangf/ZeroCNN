#!/usr/bin/env bash
set -euo pipefail

# Targeted confirmation reruns for known problematic points:
# 1) D-base, dz=1.0, seed=42 (from semantic_top_focus)
# 2) D-norm, dz=1.0, seed=50 (from semantic_alignment_focus)

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
OUTROOT="${3:-comparison/semantic_problem_confirm}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV="${CONDA_ENV:-}"

mkdir -p "$OUTROOT"

echo "==> Problem-point rerun set"
echo " notebook: $NOTEBOOK"
echo " epochs:   $EPOCHS"
echo " outroot:  $OUTROOT"

echo
echo "==> [1/2] Confirm D-base @ dz=1.0, seed=42 (alignment=off)"
PYTHON_BIN="$PYTHON_BIN" CONDA_ENV="$CONDA_ENV" \
CASES="D-base" SELECTION_ALIGNMENT=off \
bash ./run_case10_dz_scan.sh "$NOTEBOOK" "$EPOCHS" "42" "1.0" "$OUTROOT/dbase_dz1_seed42"

echo
echo "==> [2/2] Confirm D-norm @ dz=1.0, seed=50 (alignment=on)"
PYTHON_BIN="$PYTHON_BIN" CONDA_ENV="$CONDA_ENV" \
CASES="D-norm" SELECTION_ALIGNMENT=on \
bash ./run_case10_dz_scan.sh "$NOTEBOOK" "$EPOCHS" "50" "1.0" "$OUTROOT/dnorm_dz1_seed50_align"

echo
echo "==> Done. Outputs:"
echo " - $OUTROOT/dbase_dz1_seed42"
echo " - $OUTROOT/dnorm_dz1_seed50_align"
