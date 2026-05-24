#!/usr/bin/env bash
set -euo pipefail

# Submit 8 independent shard jobs (not SLURM array), then submit one merge job.

TOTAL_SHARDS="${TOTAL_SHARDS:-8}"
ALL_RUNS="${ALL_RUNS:-comparison/arch_loss_dz_scan/all_runs.csv}"
OUTDIR="${OUTDIR:-comparison/casewise_dz_phase_report_parallel}"
OUTPDF="${OUTPDF:-comparison/casewise_dz_phase_report_parallel/casewise_dz_phase_report.pdf}"

if [[ "$TOTAL_SHARDS" -ne 8 ]]; then
  echo "WARNING: this script is intended for 8 shards; current TOTAL_SHARDS=$TOTAL_SHARDS"
fi

mkdir -p "$OUTDIR"

job_ids=()
for sid in 0 1 2 3 4 5 6 7; do
  submit_out=$(
    sbatch \
      --export=ALL,TOTAL_SHARDS="$TOTAL_SHARDS",SHARD_ID="$sid",ALL_RUNS="$ALL_RUNS",OUTDIR="$OUTDIR" \
      sub_casewise_report_shard.sh
  )
  echo "$submit_out"
  jid=$(echo "$submit_out" | awk '{print $4}')
  if [[ -z "$jid" ]]; then
    echo "ERROR: failed to parse job id for shard $sid"
    exit 1
  fi
  job_ids+=("$jid")
done

deps=$(IFS=:; echo "${job_ids[*]}")
merge_out=$(
  sbatch \
    --dependency=afterok:"$deps" \
    --export=ALL,OUTDIR="$OUTDIR",OUTPDF="$OUTPDF" \
    sub_casewise_report_merge.sh
)
echo "$merge_out"
merge_id=$(echo "$merge_out" | awk '{print $4}')

echo
echo "Submitted 8 shard jobs:"
for i in "${!job_ids[@]}"; do
  echo "  shard $i -> ${job_ids[$i]}"
done
echo "Merge job: $merge_id"
echo "Final output: $OUTPDF"

