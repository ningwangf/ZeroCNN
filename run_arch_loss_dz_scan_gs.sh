#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
SEEDS="${3:-42,43,44,45,46}"
OUTDIR="${4:-comparison/arch_loss_dz_scan_gs}"

DZ_SCALES="${DZ_SCALES:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
PLANES="${PLANES:-single,dual}"
ARCHITECTURES="${ARCHITECTURES:-BN,IN,TE}"
LOSSES="${LOSSES:-Dt,Nm,Tv,Hy}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"
LAMBDA_INV="${LAMBDA_INV:-0.03}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TARGET_MODE="${TARGET_MODE:-bn_data_median}"
TARGET_VALUE="${TARGET_VALUE:-0.9}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"
SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"
GS_STEPS="${GS_STEPS:-10}"

T_EMBED="${T_EMBED:-32}"
T_HEADS="${T_HEADS:-4}"
T_FF="${T_FF:-64}"
T_DEPTH="${T_DEPTH:-2}"
T_PATCH="${T_PATCH:-32}"
T_DROPOUT="${T_DROPOUT:-0.0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV="${CONDA_ENV:-}"

echo "==> Running GS-enhanced architecture-loss-plane dz scan"
echo " notebook:          $NOTEBOOK"
echo " epochs:            $EPOCHS"
echo " seeds:             $SEEDS"
echo " outdir:            $OUTDIR"
echo " dz_scales:         $DZ_SCALES"
echo " planes:            $PLANES"
echo " architectures:     $ARCHITECTURES"
echo " losses:            $LOSSES"
echo " tv_weight:         $TV_WEIGHT"
echo " hybrid_alpha:      $HYBRID_ALPHA"
echo " lambda_inv (IN):   $LAMBDA_INV"
echo " early_exit:        $EARLY_EXIT"
echo " target_mode:       $TARGET_MODE"
echo " selection_alignment:$SELECTION_ALIGNMENT"
echo " gs_steps:          $GS_STEPS"
echo " transformer cfg:   embed=$T_EMBED heads=$T_HEADS ff=$T_FF depth=$T_DEPTH patch=$T_PATCH dropout=$T_DROPOUT"

if [[ -n "$CONDA_ENV" ]]; then
  echo " python:            conda run -n $CONDA_ENV python"
  PY_CMD=(conda run -n "$CONDA_ENV" python)
else
  echo " python:            $PYTHON_BIN"
  PY_CMD=("$PYTHON_BIN")
fi

"${PY_CMD[@]}" tools/arch_compare/run_arch_loss_dz_scan_gs.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --outdir "$OUTDIR" \
  --dz-scales "$DZ_SCALES" \
  --planes "$PLANES" \
  --architectures "$ARCHITECTURES" \
  --losses "$LOSSES" \
  --tv-weight "$TV_WEIGHT" \
  --hybrid-alpha "$HYBRID_ALPHA" \
  --lambda-inv "$LAMBDA_INV" \
  --early-exit "$EARLY_EXIT" \
  --target-mode "$TARGET_MODE" \
  --target-value "$TARGET_VALUE" \
  --target-eps "$TARGET_EPS" \
  --target-k "$TARGET_K" \
  --selection-alignment "$SELECTION_ALIGNMENT" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --gs-steps "$GS_STEPS" \
  --t-embed "$T_EMBED" \
  --t-heads "$T_HEADS" \
  --t-ff "$T_FF" \
  --t-depth "$T_DEPTH" \
  --t-patch "$T_PATCH" \
  --t-dropout "$T_DROPOUT"

echo "==> Done"
