#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${1:-Zero CNN.ipynb}"
OUTDIR="${2:-comparison/dz_only_calibration}"

PHASE_SOURCE="${PHASE_SOURCE:-both}"
OBJECTIVE="${OBJECTIVE:-ldata_dual}"
DZ_PRIOR_ABS="${DZ_PRIOR_ABS:-}"
DZ_INIT_SCALES="${DZ_INIT_SCALES:-0.3,0.7,1.0,1.3,1.7}"
DZ_MIN_SCALE="${DZ_MIN_SCALE:-0.2}"
DZ_MAX_SCALE="${DZ_MAX_SCALE:-1.8}"
ITERS="${ITERS:-200}"
LR_DZONLY="${LR_DZONLY:-1e-2}"
FD_EPS="${FD_EPS:-1e-3}"
TOL="${TOL:-1e-10}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Running dz-only calibration"
echo " notebook:     $NOTEBOOK"
echo " outdir:       $OUTDIR"
echo " phase_source: $PHASE_SOURCE"
echo " objective:    $OBJECTIVE"
echo " dz_prior_abs: ${DZ_PRIOR_ABS:-<from notebook dz>}"
echo " init_scales:  $DZ_INIT_SCALES"
echo " dz_range:     [$DZ_MIN_SCALE, $DZ_MAX_SCALE]"
echo " iters/lr:     $ITERS / $LR_DZONLY"

args=(
  --notebook "$NOTEBOOK"
  --outdir "$OUTDIR"
  --phase-source "$PHASE_SOURCE"
  --objective "$OBJECTIVE"
  --dz-init-scales "$DZ_INIT_SCALES"
  --dz-min-scale "$DZ_MIN_SCALE"
  --dz-max-scale "$DZ_MAX_SCALE"
  --iters "$ITERS"
  --lr "$LR_DZONLY"
  --fd-eps "$FD_EPS"
  --tol "$TOL"
)
if [[ -n "$DZ_PRIOR_ABS" ]]; then
  args+=(--dz-prior-abs "$DZ_PRIOR_ABS")
fi

"$PYTHON_BIN" tools/arch_compare/run_dz_only_calibration.py "${args[@]}"

echo "==> Done"
echo "Results: $OUTDIR"

