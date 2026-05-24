#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK=${NOTEBOOK:-"Zero CNN.ipynb"}
ALL_RUNS=${ALL_RUNS:-"comparison/arch_loss_dz_scan/all_runs.csv"}
EPOCHS=${EPOCHS:-200}
OUTDIR=${OUTDIR:-"comparison/casewise_dz_phase_report"}
OUTPDF=${OUTPDF:-"casewise_dz_phase_report.pdf"}
CASES=${CASES:-"all"}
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

echo "==> Building casewise dz phase report"
echo " notebook: $NOTEBOOK"
echo " all_runs: $ALL_RUNS"
echo " epochs:   $EPOCHS"
echo " cases:    $CASES"
echo " outdir:   $OUTDIR"
echo " outpdf:   $OUTPDF"
echo " python:   $PYTHON_BIN"

$PYTHON_BIN tools/arch_compare/build_casewise_dz_phase_report.py \
  --notebook "$NOTEBOOK" \
  --all-runs "$ALL_RUNS" \
  --epochs "$EPOCHS" \
  --outdir "$OUTDIR" \
  --outpdf "$OUTPDF" \
  --cases "$CASES"

echo "==> Done"
echo "Report: $OUTDIR/$OUTPDF"
