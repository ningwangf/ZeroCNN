#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK=${NOTEBOOK:-"Zero CNN.ipynb"}
EPOCHS=${EPOCHS:-200}
SEEDS=${SEEDS:-"42,43,44,45,46"}
OUTDIR=${OUTDIR:-"comparison/learnable_dz_single_case"}
LAMBDA_INV=${LAMBDA_INV:-0.03}
LAMBDA_DZ=${LAMBDA_DZ:-0.0}
DZ_PRIOR_MODE=${DZ_PRIOR_MODE:-none}
DZ_PRIOR_CENTER=${DZ_PRIOR_CENTER:-1.0}
DZ_PRIOR_ABS=${DZ_PRIOR_ABS:-}
DZ_OFFSET_RATIO=${DZ_OFFSET_RATIO:-0.3}
DZ_OFFSET_ABS_MAX=${DZ_OFFSET_ABS_MAX:-}
DZ_MIN_ABS=${DZ_MIN_ABS:-}
DZ_MAX_ABS=${DZ_MAX_ABS:-}
DZ_INIT_SCALE=${DZ_INIT_SCALE:-1.0}
DZ_INIT_SCALES=${DZ_INIT_SCALES:-0.70,0.85,1.00,1.15,1.30}
DZ_MIN_SCALE=${DZ_MIN_SCALE:-0.05}
DZ_MAX_SCALE=${DZ_MAX_SCALE:-3.0}
DZ_UPDATE_EVERY=${DZ_UPDATE_EVERY:-1}
DZ_SEARCH_STEP=${DZ_SEARCH_STEP:-0.005}
DZ_SEARCH_RADIUS=${DZ_SEARCH_RADIUS:-1}
DZ_WARMUP_EPOCHS=${DZ_WARMUP_EPOCHS:-0}
DZ_ACCEPT_MARGIN=${DZ_ACCEPT_MARGIN:-1e-6}
DZ_ACCEPT_REL=${DZ_ACCEPT_REL:-1e-3}
DZ_TIE_TOL=${DZ_TIE_TOL:-1e-6}
DZ_UPDATE_METRIC=${DZ_UPDATE_METRIC:-ldata_norm}
DZ_UPDATE_MIX_BETA=${DZ_UPDATE_MIX_BETA:-1.0}
DZ_NORM_EMA_BETA=${DZ_NORM_EMA_BETA:-0.95}
DZ_NORM_EPS=${DZ_NORM_EPS:-1e-8}
DZ_UPDATE_METHOD=${DZ_UPDATE_METHOD:-gradient}
DZ_LR=${DZ_LR:-5e-2}
DZ_GRAD_SCALE=${DZ_GRAD_SCALE:-200}
DZ_GRAD_CLIP=${DZ_GRAD_CLIP:-20}
CONV_TARGET_SCALE=${CONV_TARGET_SCALE:-1.0}
CONV_TOL=${CONV_TOL:-0.02}
CONV_STABLE_K=${CONV_STABLE_K:-20}
RUN_GT_SANITY=${RUN_GT_SANITY:-1}
GT_SANITY_ITERS=${GT_SANITY_ITERS:-200}
GT_SANITY_LR=${GT_SANITY_LR:-1e-2}
GT_SANITY_FD_EPS=${GT_SANITY_FD_EPS:-1e-3}
GT_SANITY_OBJECTIVE=${GT_SANITY_OBJECTIVE:-ldata_dual}

if [[ -n "${PYTHON_BIN:-}" ]]; then
  : "${PYTHON_BIN:?}"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN=python
else
  echo "ERROR: neither python3 nor python found in PATH."
  exit 1
fi

echo "==> Running learnable-dz single-case pilot (S-IN-Nm)"
echo " notebook:      $NOTEBOOK"
echo " epochs:        $EPOCHS"
echo " seeds:         $SEEDS"
echo " outdir:        $OUTDIR"
echo " lambda_inv:    $LAMBDA_INV"
echo " lambda_dz:     $LAMBDA_DZ"
echo " dz_prior_mode: $DZ_PRIOR_MODE"
echo " dz_prior_ctr:  $DZ_PRIOR_CENTER"
echo " dz_prior_abs:  ${DZ_PRIOR_ABS:-<from notebook dz>}"
echo " dz_offset_rt:  $DZ_OFFSET_RATIO"
echo " dz_offset_abs: ${DZ_OFFSET_ABS_MAX:-<auto from ratio>}"
echo " dz_min_abs:    ${DZ_MIN_ABS:-<auto>}"
echo " dz_max_abs:    ${DZ_MAX_ABS:-<auto>}"
echo " dz_init_scale: $DZ_INIT_SCALE"
echo " dz_init_scales:$DZ_INIT_SCALES"
echo " dz_range:      [$DZ_MIN_SCALE, $DZ_MAX_SCALE]"
echo " dz_update:     every $DZ_UPDATE_EVERY epochs, step $DZ_SEARCH_STEP, radius $DZ_SEARCH_RADIUS"
echo " dz_warmup:     $DZ_WARMUP_EPOCHS"
echo " dz_margin:     $DZ_ACCEPT_MARGIN"
echo " dz_accept_rel: $DZ_ACCEPT_REL"
echo " dz_tie_tol:    $DZ_TIE_TOL"
echo " dz_metric:     $DZ_UPDATE_METRIC (mix_beta=$DZ_UPDATE_MIX_BETA, ema_beta=$DZ_NORM_EMA_BETA, eps=$DZ_NORM_EPS)"
echo " dz_method:     $DZ_UPDATE_METHOD (dz_lr=$DZ_LR, grad_scale=$DZ_GRAD_SCALE, grad_clip=$DZ_GRAD_CLIP)"
echo " conv:          target=$CONV_TARGET_SCALE tol=$CONV_TOL stable_k=$CONV_STABLE_K"
echo " gt_sanity:     $RUN_GT_SANITY (iters=$GT_SANITY_ITERS lr=$GT_SANITY_LR fd_eps=$GT_SANITY_FD_EPS obj=$GT_SANITY_OBJECTIVE)"
echo " python:        $PYTHON_BIN"

cmd=(
  "$PYTHON_BIN" tools/arch_compare/run_learnable_dz_single_case.py
  --notebook "$NOTEBOOK"
  --epochs "$EPOCHS"
  --seeds "$SEEDS"
  --outdir "$OUTDIR"
  --lambda-inv "$LAMBDA_INV"
  --lambda-dz "$LAMBDA_DZ"
  --dz-prior-mode "$DZ_PRIOR_MODE"
  --dz-prior-center "$DZ_PRIOR_CENTER"
  --dz-offset-ratio "$DZ_OFFSET_RATIO"
  --dz-init-scale "$DZ_INIT_SCALE"
  --dz-init-scales "$DZ_INIT_SCALES"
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
  --conv-target-scale "$CONV_TARGET_SCALE"
  --conv-tol "$CONV_TOL"
  --conv-stable-k "$CONV_STABLE_K"
  --gt-sanity-iters "$GT_SANITY_ITERS"
  --gt-sanity-lr "$GT_SANITY_LR"
  --gt-sanity-fd-eps "$GT_SANITY_FD_EPS"
  --gt-sanity-objective "$GT_SANITY_OBJECTIVE"
)
if [[ -n "$DZ_PRIOR_ABS" ]]; then
  cmd+=(--dz-prior-abs "$DZ_PRIOR_ABS")
fi
if [[ -n "$DZ_OFFSET_ABS_MAX" ]]; then
  cmd+=(--dz-offset-abs-max "$DZ_OFFSET_ABS_MAX")
fi
if [[ -n "$DZ_MIN_ABS" ]]; then
  cmd+=(--dz-min-abs "$DZ_MIN_ABS")
fi
if [[ -n "$DZ_MAX_ABS" ]]; then
  cmd+=(--dz-max-abs "$DZ_MAX_ABS")
fi
if [[ "$RUN_GT_SANITY" == "1" || "${RUN_GT_SANITY,,}" == "true" || "${RUN_GT_SANITY,,}" == "yes" ]]; then
  cmd+=(--run-gt-sanity)
fi
"${cmd[@]}"

echo "==> Done"
echo "Results: $OUTDIR"
