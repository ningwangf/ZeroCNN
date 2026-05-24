#!/bin/bash
#SBATCH --job-name=CaseRptM
#SBATCH --output=CaseRptM-%j.out
#SBATCH --error=CaseRptM-%j.err
#SBATCH --time=01:00:00
#SBATCH --gpus=0
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

ROOT="/mnt/lab/People/Ning/ZeroCNN"
cd "$ROOT"

OUTDIR="${OUTDIR:-comparison/casewise_dz_phase_report_parallel}"
OUTPDF="${OUTPDF:-comparison/casewise_dz_phase_report_parallel/casewise_dz_phase_report.pdf}"

echo "PWD: $(pwd)"
echo "HOST: $(hostname)"
echo "DATE: $(date)"

python3 tools/arch_compare/merge_casewise_report_shards.py \
  --indir "$OUTDIR" \
  --pattern "casewise_dz_phase_report.part*.pdf" \
  --out "$OUTPDF"

echo "Merged report: $OUTPDF"

