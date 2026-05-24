#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
EPOCHS="${2:-200}"
DEFAULT_SEEDS="42,43,44,45,46"
SEEDS="${3:-$DEFAULT_SEEDS}"
ALLOW_SINGLE_SEED="${ALLOW_SINGLE_SEED:-0}"
OUTDIR="${4:-comparison/learnable_dz_24cases}"

PLANES="${PLANES:-single,dual}"
ARCHITECTURES="${ARCHITECTURES:-BN,IN,TE}"
LOSSES="${LOSSES:-Dt,Nm,Tv,Hy}"
CASES="${CASES:-all}"
SHARD_ID="${SHARD_ID:-0}"
TOTAL_SHARDS="${TOTAL_SHARDS:-1}"

LAMBDA_INV="${LAMBDA_INV:-0.03}"
LAMBDA_DZ="${LAMBDA_DZ:-0.0}"
TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"

DZ_PRIOR_MODE="${DZ_PRIOR_MODE:-none}"
DZ_PRIOR_CENTER="${DZ_PRIOR_CENTER:-1.0}"
DZ_PRIOR_ABS="${DZ_PRIOR_ABS:-}"
DZ_OFFSET_RATIO="${DZ_OFFSET_RATIO:-0.3}"
DZ_OFFSET_ABS_MAX="${DZ_OFFSET_ABS_MAX:-}"
DZ_MIN_ABS="${DZ_MIN_ABS:-}"
DZ_MAX_ABS="${DZ_MAX_ABS:-}"
DZ_INIT_SCALE="${DZ_INIT_SCALE:-1.0}"
DZ_INIT_SCALES="${DZ_INIT_SCALES:-}"
DZ_INIT_COUNT="${DZ_INIT_COUNT:-5}"
DZ_MIN_SCALE="${DZ_MIN_SCALE:-0.05}"
DZ_MAX_SCALE="${DZ_MAX_SCALE:-3.0}"
DZ_UPDATE_EVERY="${DZ_UPDATE_EVERY:-1}"
DZ_SEARCH_STEP="${DZ_SEARCH_STEP:-0.005}"
DZ_SEARCH_RADIUS="${DZ_SEARCH_RADIUS:-1}"
DZ_WARMUP_EPOCHS="${DZ_WARMUP_EPOCHS:-0}"
DZ_ACCEPT_MARGIN="${DZ_ACCEPT_MARGIN:-1e-6}"
DZ_ACCEPT_REL="${DZ_ACCEPT_REL:-1e-3}"
DZ_TIE_TOL="${DZ_TIE_TOL:-1e-6}"
DZ_UPDATE_METRIC="${DZ_UPDATE_METRIC:-ldata_norm}"
DZ_UPDATE_MIX_BETA="${DZ_UPDATE_MIX_BETA:-1.0}"
DZ_NORM_EMA_BETA="${DZ_NORM_EMA_BETA:-0.95}"
DZ_NORM_EPS="${DZ_NORM_EPS:-1e-8}"
DZ_UPDATE_METHOD="${DZ_UPDATE_METHOD:-gradient}"
DZ_LR="${DZ_LR:-5e-2}"
DZ_GRAD_SCALE="${DZ_GRAD_SCALE:-200}"
DZ_GRAD_CLIP="${DZ_GRAD_CLIP:-20}"
SAVE_HISTORY="${SAVE_HISTORY:-on}"
CONV_TARGET_SCALE="${CONV_TARGET_SCALE:-1.0}"
CONV_TOL="${CONV_TOL:-0.02}"
CONV_STABLE_K="${CONV_STABLE_K:-20}"
JOINT_EARLY_EXIT="${JOINT_EARLY_EXIT:-on}"
JOINT_EE_WARMUP_EPOCHS="${JOINT_EE_WARMUP_EPOCHS:-20}"
JOINT_EE_PATIENCE="${JOINT_EE_PATIENCE:-20}"
JOINT_EE_RMSE_ABS="${JOINT_EE_RMSE_ABS:-1e-6}"
JOINT_EE_RMSE_REL="${JOINT_EE_RMSE_REL:-1e-3}"
JOINT_EE_DZ_TOL="${JOINT_EE_DZ_TOL:-1e-4}"
JOINT_EE_ENABLE_RMSE_GATE="${JOINT_EE_ENABLE_RMSE_GATE:-on}"
JOINT_EE_RMSE_GATE_ABS="${JOINT_EE_RMSE_GATE_ABS:-0.2}"

T_EMBED="${T_EMBED:-32}"
T_HEADS="${T_HEADS:-4}"
T_FF="${T_FF:-64}"
T_DEPTH="${T_DEPTH:-2}"
T_PATCH="${T_PATCH:-32}"
T_DROPOUT="${T_DROPOUT:-0.0}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

seed_count=$(awk -F',' '{print NF}' <<< "$SEEDS")
if [[ "$ALLOW_SINGLE_SEED" != "1" && "$seed_count" -lt 2 ]]; then
  echo "WARNING: SEEDS='$SEEDS' is single-seed. Resetting to default multi-seed: $DEFAULT_SEEDS"
  SEEDS="$DEFAULT_SEEDS"
  seed_count=$(awk -F',' '{print NF}' <<< "$SEEDS")
fi

if ! "$PYTHON_BIN" -c "import tensorflow as tf" >/dev/null 2>&1; then
  echo "ERROR: TensorFlow is not available in this shell environment."
  echo "Run this via SLURM container instead, for example:"
  echo "  sbatch sub_learnable_dz_24cases_shard.sh"
  echo "or submit all shard jobs:"
  echo "  bash submit_learnable_dz_24cases_8jobs.sh"
  exit 1
fi

echo "==> Running learnable-dz benchmark (24 cases)"
echo " notebook:      $NOTEBOOK"
echo " epochs:        $EPOCHS"
echo " seeds:         $SEEDS"
echo " seed_count:    $seed_count (ALLOW_SINGLE_SEED=$ALLOW_SINGLE_SEED)"
echo " planes:        $PLANES"
echo " architectures: $ARCHITECTURES"
echo " losses:        $LOSSES"
echo " cases:         $CASES"
echo " shard:         $SHARD_ID/$TOTAL_SHARDS"
echo " outdir:        $OUTDIR"
echo " lambda_inv:    $LAMBDA_INV"
echo " lambda_dz:     $LAMBDA_DZ"
echo " dz_prior_mode: $DZ_PRIOR_MODE"
echo " dz_prior_ctr:  $DZ_PRIOR_CENTER"
echo " dz_offset_rt:  $DZ_OFFSET_RATIO"
echo " dz_offset_abs: ${DZ_OFFSET_ABS_MAX:-<auto from ratio>}"
echo " dz_min_abs:    ${DZ_MIN_ABS:-<auto>}"
echo " dz_max_abs:    ${DZ_MAX_ABS:-<auto>}"
echo " dz_init_scale: $DZ_INIT_SCALE"
echo " dz_init_scales:${DZ_INIT_SCALES:-<auto-equal-spacing>}"
echo " dz_init_count: $DZ_INIT_COUNT"
echo " dz_metric:     $DZ_UPDATE_METRIC (mix_beta=$DZ_UPDATE_MIX_BETA, ema_beta=$DZ_NORM_EMA_BETA, eps=$DZ_NORM_EPS)"
echo " dz_method:     $DZ_UPDATE_METHOD (dz_lr=$DZ_LR, grad_scale=$DZ_GRAD_SCALE, grad_clip=$DZ_GRAD_CLIP)"
echo " conv:          target=$CONV_TARGET_SCALE tol=$CONV_TOL stable_k=$CONV_STABLE_K"
echo " joint early-exit: $JOINT_EARLY_EXIT (warmup=$JOINT_EE_WARMUP_EPOCHS, patience=$JOINT_EE_PATIENCE, rmse_abs=$JOINT_EE_RMSE_ABS, rmse_rel=$JOINT_EE_RMSE_REL, dz_tol=$JOINT_EE_DZ_TOL, gate=$JOINT_EE_ENABLE_RMSE_GATE, gate_abs=$JOINT_EE_RMSE_GATE_ABS)"

args=(
  --notebook "$NOTEBOOK"
  --epochs "$EPOCHS"
  --seeds "$SEEDS"
  --outdir "$OUTDIR"
  --planes "$PLANES"
  --architectures "$ARCHITECTURES"
  --losses "$LOSSES"
  --cases "$CASES"
  --shard-id "$SHARD_ID"
  --total-shards "$TOTAL_SHARDS"
  --lambda-inv "$LAMBDA_INV"
  --lambda-dz "$LAMBDA_DZ"
  --tv-weight "$TV_WEIGHT"
  --hybrid-alpha "$HYBRID_ALPHA"
  --dz-prior-mode "$DZ_PRIOR_MODE"
  --dz-prior-center "$DZ_PRIOR_CENTER"
  --dz-offset-ratio "$DZ_OFFSET_RATIO"
  --dz-init-scale "$DZ_INIT_SCALE"
  --dz-init-count "$DZ_INIT_COUNT"
  --dz-min-scale "$DZ_MIN_SCALE"
  --dz-max-scale "$DZ_MAX_SCALE"
  --dz-update-every "$DZ_UPDATE_EVERY"
  --dz-search-step "$DZ_SEARCH_STEP"
  --dz-search-radius "$DZ_SEARCH_RADIUS"
  --dz-warmup-epochs "$DZ_WARMUP_EPOCHS"
  --dz-accept-margin "$DZ_ACCEPT_MARGIN"
  --dz-accept-rel "$DZ_ACCEPT_REL"
  --dz-tie-tol "$DZ_TIE_TOL"
  --dz-update-metric "$DZ_UPDATE_METRIC"
  --dz-update-mix-beta "$DZ_UPDATE_MIX_BETA"
  --dz-norm-ema-beta "$DZ_NORM_EMA_BETA"
  --dz-norm-eps "$DZ_NORM_EPS"
  --dz-update-method "$DZ_UPDATE_METHOD"
  --dz-lr "$DZ_LR"
  --dz-grad-scale "$DZ_GRAD_SCALE"
  --dz-grad-clip "$DZ_GRAD_CLIP"
  --save-history "$SAVE_HISTORY"
  --conv-target-scale "$CONV_TARGET_SCALE"
  --conv-tol "$CONV_TOL"
  --conv-stable-k "$CONV_STABLE_K"
  --joint-early-exit "$JOINT_EARLY_EXIT"
  --joint-ee-warmup-epochs "$JOINT_EE_WARMUP_EPOCHS"
  --joint-ee-patience "$JOINT_EE_PATIENCE"
  --joint-ee-rmse-abs "$JOINT_EE_RMSE_ABS"
  --joint-ee-rmse-rel "$JOINT_EE_RMSE_REL"
  --joint-ee-dz-tol "$JOINT_EE_DZ_TOL"
  --joint-ee-enable-rmse-gate "$JOINT_EE_ENABLE_RMSE_GATE"
  --joint-ee-rmse-gate-abs "$JOINT_EE_RMSE_GATE_ABS"
  --t-embed "$T_EMBED"
  --t-heads "$T_HEADS"
  --t-ff "$T_FF"
  --t-depth "$T_DEPTH"
  --t-patch "$T_PATCH"
  --t-dropout "$T_DROPOUT"
)

if [[ -n "$DZ_PRIOR_ABS" ]]; then
  args+=(--dz-prior-abs "$DZ_PRIOR_ABS")
fi
if [[ -n "$DZ_OFFSET_ABS_MAX" ]]; then
  args+=(--dz-offset-abs-max "$DZ_OFFSET_ABS_MAX")
fi
if [[ -n "$DZ_MIN_ABS" ]]; then
  args+=(--dz-min-abs "$DZ_MIN_ABS")
fi
if [[ -n "$DZ_MAX_ABS" ]]; then
  args+=(--dz-max-abs "$DZ_MAX_ABS")
fi
if [[ -n "$DZ_INIT_SCALES" ]]; then
  args+=(--dz-init-scales "$DZ_INIT_SCALES")
fi

"$PYTHON_BIN" tools/arch_compare/run_learnable_dz_24cases.py "${args[@]}"

echo "==> Done"
echo "Results: $OUTDIR"
