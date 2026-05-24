#!/usr/bin/env bash
set -euo pipefail

# V2 Stage-3: selection-alignment diagnostic for top candidate cases.
NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46,47,48,49,50,51}"
OUTROOT="${4:-comparison/arch_loss_dz_scan_v2/stage3_alignment}"

DZ_SCALES="${DZ_SCALES:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
TARGET_MODE="${TARGET_MODE:-bn_data_median}"
TARGET_VALUE="${TARGET_VALUE:-0.9}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"
LAMBDA_INV="${LAMBDA_INV:-0.03}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-5000}"

# Explicit case list for alignment diagnostic.
# Format: plane arch loss tag
CASES=(
  "single IN Nm S_IN_Nm"
  "single IN Hy S_IN_Hy"
  "dual IN Nm D_IN_Nm"
  "dual BN Hy D_BN_Hy"
)

for entry in "${CASES[@]}"; do
  read -r plane arch loss tag <<< "$entry"
  outdir="$OUTROOT/$tag"
  echo "==> alignment case: plane=$plane arch=$arch loss=$loss outdir=$outdir"

  PYTHON_BIN=python CONDA_ENV="" \
  DZ_SCALES="$DZ_SCALES" \
  PLANES="$plane" \
  ARCHITECTURES="$arch" \
  LOSSES="$loss" \
  TV_WEIGHT="$TV_WEIGHT" \
  HYBRID_ALPHA="$HYBRID_ALPHA" \
  LAMBDA_INV="$LAMBDA_INV" \
  EARLY_EXIT="$EARLY_EXIT" \
  TARGET_MODE="$TARGET_MODE" \
  TARGET_VALUE="$TARGET_VALUE" \
  TARGET_EPS="$TARGET_EPS" \
  TARGET_K="$TARGET_K" \
  SELECTION_ALIGNMENT=on \
  BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
  bash ./run_arch_loss_dz_scan.sh "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$outdir"
done
