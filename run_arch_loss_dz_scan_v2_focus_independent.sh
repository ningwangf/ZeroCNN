#!/usr/bin/env bash
set -euo pipefail

# Independent Stage-2 focused rerun.
# Default OUTDIR includes a timestamp to avoid overwriting previous results.

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46,47,48,49,50,51}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
OUTDIR="${4:-comparison/arch_loss_dz_scan_v2/stage2_focus_${RUN_TAG}}"

DZ_SCALES="${DZ_SCALES:-0.8,0.9,1.0,1.1,1.2}"
PLANES="${PLANES:-single,dual}"
ARCHITECTURES="${ARCHITECTURES:-BN,IN}"
LOSSES="${LOSSES:-Dt,Nm,Hy}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"
LAMBDA_INV="${LAMBDA_INV:-0.03}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TARGET_MODE="${TARGET_MODE:-bn_data_median}"
TARGET_VALUE="${TARGET_VALUE:-0.9}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"
SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-5000}"

T_EMBED="${T_EMBED:-32}"
T_HEADS="${T_HEADS:-4}"
T_FF="${T_FF:-64}"
T_DEPTH="${T_DEPTH:-2}"
T_PATCH="${T_PATCH:-32}"
T_DROPOUT="${T_DROPOUT:-0.0}"

echo "==> V2 Stage-2 independent focused rerun"
echo " notebook:      $NOTEBOOK"
echo " epochs:        $EPOCHS"
echo " seeds:         $SEEDS"
echo " outdir:        $OUTDIR"
echo " dz_scales:     $DZ_SCALES"
echo " planes:        $PLANES"
echo " architectures: $ARCHITECTURES"
echo " losses:        $LOSSES"

PYTHON_BIN=python CONDA_ENV="" \
DZ_SCALES="$DZ_SCALES" \
PLANES="$PLANES" \
ARCHITECTURES="$ARCHITECTURES" \
LOSSES="$LOSSES" \
TV_WEIGHT="$TV_WEIGHT" \
HYBRID_ALPHA="$HYBRID_ALPHA" \
LAMBDA_INV="$LAMBDA_INV" \
EARLY_EXIT="$EARLY_EXIT" \
TARGET_MODE="$TARGET_MODE" \
TARGET_VALUE="$TARGET_VALUE" \
TARGET_EPS="$TARGET_EPS" \
TARGET_K="$TARGET_K" \
SELECTION_ALIGNMENT="$SELECTION_ALIGNMENT" \
BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
T_EMBED="$T_EMBED" \
T_HEADS="$T_HEADS" \
T_FF="$T_FF" \
T_DEPTH="$T_DEPTH" \
T_PATCH="$T_PATCH" \
T_DROPOUT="$T_DROPOUT" \
bash ./run_arch_loss_dz_scan.sh "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$OUTDIR"

echo "==> done: $OUTDIR"
