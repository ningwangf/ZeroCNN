#!/usr/bin/env bash
set -euo pipefail

# Optional overrides:
#   TOTAL_SHARDS=8
#   ALL_RUNS=comparison/arch_loss_dz_scan/all_runs.csv
#   OUTDIR=comparison/casewise_dz_phase_report_parallel
#   OUTPDF=comparison/casewise_dz_phase_report_parallel/casewise_dz_phase_report.pdf

TOTAL_SHARDS="${TOTAL_SHARDS:-8}"
ALL_RUNS="${ALL_RUNS:-comparison/arch_loss_dz_scan/all_runs.csv}"
OUTDIR="${OUTDIR:-comparison/casewise_dz_phase_report_parallel}"
OUTPDF="${OUTPDF:-comparison/casewise_dz_phase_report_parallel/casewise_dz_phase_report.pdf}"

echo "Submitting array job (${TOTAL_SHARDS} shards)..."
ARRAY_SUBMIT=$(
  sbatch \
    --array="0-$((TOTAL_SHARDS-1))" \
    --export=ALL,TOTAL_SHARDS="$TOTAL_SHARDS",ALL_RUNS="$ALL_RUNS",OUTDIR="$OUTDIR" \
    sub_casewise_report_array.sh
)
echo "$ARRAY_SUBMIT"
ARRAY_JOB_ID=$(echo "$ARRAY_SUBMIT" | awk '{print $4}')

if [[ -z "$ARRAY_JOB_ID" ]]; then
  echo "ERROR: failed to parse array job id."
  exit 1
fi

echo "Submitting dependent merge job..."
MERGE_SUBMIT=$(
  sbatch \
    --dependency=afterok:"$ARRAY_JOB_ID" \
    --export=ALL,OUTDIR="$OUTDIR",OUTPDF="$OUTPDF" \
    sub_casewise_report_merge.sh
)
echo "$MERGE_SUBMIT"
MERGE_JOB_ID=$(echo "$MERGE_SUBMIT" | awk '{print $4}')

echo "Array job id: $ARRAY_JOB_ID"
echo "Merge job id: $MERGE_JOB_ID"
echo "Final output: $OUTPDF"

