#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${NOTEBOOK:-Zero CNN.ipynb}"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
OUTDIR="${OUTDIR:-comparison/learnable_dz_baseline_fixed}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Running fixed-dz notebook baseline history (for Fig.2)"
echo " notebook: $NOTEBOOK"
echo " epochs:   $EPOCHS"
echo " seeds:    $SEEDS"
echo " outdir:   $OUTDIR"
echo " case:     S-BN-Dt"
echo " dz fixed: scale=1.0"

"$PYTHON_BIN" tools/arch_compare/run_learnable_dz_24cases.py \
  --notebook "$NOTEBOOK" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --outdir "$OUTDIR" \
  --planes "single" \
  --architectures "BN" \
  --losses "Dt" \
  --cases "S-BN-Dt" \
  --dz-init-scales "1.0" \
  --dz-min-scale "1.0" \
  --dz-max-scale "1.0" \
  --save-history "on"

echo "==> Done"
echo "Histories: $OUTDIR/histories"
