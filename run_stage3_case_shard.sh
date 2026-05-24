#!/usr/bin/env bash
set -euo pipefail

# Run one Stage-3 shard for a single case (plane/arch/loss) on a subset of dz scales.
# Usage:
#   bash run_stage3_case_shard.sh <notebook> <epochs> <seeds> <plane> <arch> <loss> <dz_scales> <outdir>

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46,47,48,49,50,51}"
PLANE="${4:?plane required: single|dual}"
ARCH="${5:?arch required: BN|IN|TE}"
LOSS="${6:?loss required: Dt|Nm|Tv|Hy}"
DZ_SCALES="${7:?dz scales required, e.g. 0.6,0.7}"
OUTDIR="${8:?outdir required}"

TARGET_MODE="${TARGET_MODE:-bn_data_median}"
TARGET_VALUE="${TARGET_VALUE:-0.9}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"
LAMBDA_INV="${LAMBDA_INV:-0.03}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-5000}"

T_EMBED="${T_EMBED:-32}"
T_HEADS="${T_HEADS:-4}"
T_FF="${T_FF:-64}"
T_DEPTH="${T_DEPTH:-2}"
T_PATCH="${T_PATCH:-32}"
T_DROPOUT="${T_DROPOUT:-0.0}"

echo "==> Stage3 shard"
echo " notebook:   $NOTEBOOK"
echo " epochs:     $EPOCHS"
echo " seeds:      $SEEDS"
echo " case:       plane=$PLANE arch=$ARCH loss=$LOSS"
echo " dz_scales:  $DZ_SCALES"
echo " outdir:     $OUTDIR"

PYTHON_BIN=python CONDA_ENV="" \
DZ_SCALES="$DZ_SCALES" \
PLANES="$PLANE" \
ARCHITECTURES="$ARCH" \
LOSSES="$LOSS" \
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
T_EMBED="$T_EMBED" \
T_HEADS="$T_HEADS" \
T_FF="$T_FF" \
T_DEPTH="$T_DEPTH" \
T_PATCH="$T_PATCH" \
T_DROPOUT="$T_DROPOUT" \
bash ./run_arch_loss_dz_scan.sh "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$OUTDIR"
