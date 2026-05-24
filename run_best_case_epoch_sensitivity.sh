#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${NOTEBOOK:-Zero CNN.ipynb}"
BEST_CASE="${BEST_CASE:-S-IN-Hy}"
EPOCHS="${EPOCHS:-800}"
SEEDS="${SEEDS:-42,43,44,45,46}"
DZ_INIT_SCALES="${DZ_INIT_SCALES:-0.70,0.85,1.00,1.15,1.30}"
CHECKPOINT_EPOCHS="${CHECKPOINT_EPOCHS:-200,400,600,800}"
OUTDIR="${OUTDIR:-comparison/best_case_epoch_sensitivity}"

LAMBDA_INV="${LAMBDA_INV:-0.03}"
LAMBDA_DZ="${LAMBDA_DZ:-0.0}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"

DZ_PRIOR_MODE="${DZ_PRIOR_MODE:-none}"
DZ_PRIOR_CENTER="${DZ_PRIOR_CENTER:-1.0}"
DZ_OFFSET_RATIO="${DZ_OFFSET_RATIO:-0.3}"
DZ_UPDATE_METRIC="${DZ_UPDATE_METRIC:-ldata_norm}"
DZ_UPDATE_METHOD="${DZ_UPDATE_METHOD:-gradient}"
DZ_LR="${DZ_LR:-5e-2}"
DZ_GRAD_SCALE="${DZ_GRAD_SCALE:-200}"
DZ_GRAD_CLIP="${DZ_GRAD_CLIP:-20}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! "$PYTHON_BIN" -c "import tensorflow as tf" >/dev/null 2>&1; then
  echo "ERROR: TensorFlow is not available in this shell environment."
  echo "Use SLURM container runner: sbatch sub_best_case_epoch_sensitivity.sh"
  exit 1
fi

mkdir -p "$OUTDIR"

echo "==> Running best-case epoch sensitivity"
echo " notebook:          $NOTEBOOK"
echo " case:              $BEST_CASE"
echo " epochs:            $EPOCHS"
echo " seeds:             $SEEDS"
echo " dz_init_scales:    $DZ_INIT_SCALES"
echo " checkpoints:       $CHECKPOINT_EPOCHS"
echo " outdir:            $OUTDIR"
echo " joint early-exit:  off (forced)"

"$PYTHON_BIN" tools/arch_compare/run_learnable_dz_24cases.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --outdir "$OUTDIR" \
  --planes "single,dual" \
  --architectures "BN,IN,TE" \
  --losses "Dt,Nm,Tv,Hy" \
  --cases "$BEST_CASE" \
  --lambda-inv "$LAMBDA_INV" \
  --lambda-dz "$LAMBDA_DZ" \
  --tv-weight "$TV_WEIGHT" \
  --hybrid-alpha "$HYBRID_ALPHA" \
  --dz-prior-mode "$DZ_PRIOR_MODE" \
  --dz-prior-center "$DZ_PRIOR_CENTER" \
  --dz-offset-ratio "$DZ_OFFSET_RATIO" \
  --dz-init-scales "$DZ_INIT_SCALES" \
  --dz-update-method "$DZ_UPDATE_METHOD" \
  --dz-update-metric "$DZ_UPDATE_METRIC" \
  --dz-lr "$DZ_LR" \
  --dz-grad-scale "$DZ_GRAD_SCALE" \
  --dz-grad-clip "$DZ_GRAD_CLIP" \
  --save-history on \
  --joint-early-exit off \
  --gs-steps 0

"$PYTHON_BIN" tools/arch_compare/summarize_best_case_epoch_checkpoints.py \
  --all-runs "$OUTDIR/all_runs.csv" \
  --histories "$OUTDIR/histories" \
  --checkpoints "$CHECKPOINT_EPOCHS" \
  --outdir "$OUTDIR/checkpoints"

echo "==> Done"
echo " main:        $OUTDIR/all_runs.csv"
echo " checkpoints: $OUTDIR/checkpoints/checkpoint_sensitivity_overview.csv"

