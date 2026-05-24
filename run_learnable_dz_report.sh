#!/usr/bin/env bash
set -euo pipefail

OUTDIR="${OUTDIR:-comparison/learnable_dz_single_case}"
OUTPDF="${OUTPDF:-$OUTDIR/learnable_dz_experiment_report.pdf}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Building learnable-dz PDF report"
echo " outdir:  $OUTDIR"
echo " outpdf:  $OUTPDF"
echo " python:  $PYTHON_BIN"

"$PYTHON_BIN" tools/arch_compare/build_learnable_dz_pdf_report.py \
  --outdir "$OUTDIR" \
  --outpdf "$OUTPDF"

echo "==> Done"
echo "PDF: $OUTPDF"

