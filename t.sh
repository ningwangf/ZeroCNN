#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${NOTEBOOK:-Zero CNN.ipynb}"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
TOTAL_SHARDS="${TOTAL_SHARDS:-8}"
OUTROOT="${OUTROOT:-comparison/learnable_dz_24cases_gs_parallel}"
FINAL_OUTDIR="${FINAL_OUTDIR:-comparison/learnable_dz_24cases_gs}"
GS_STEPS="${GS_STEPS:-10}"

echo "Submit config:"
echo "  NOTEBOOK=$NOTEBOOK"
echo "  EPOCHS=$EPOCHS"
echo "  SEEDS=$SEEDS"
echo "  TOTAL_SHARDS=$TOTAL_SHARDS"
echo "  GS_STEPS=$GS_STEPS"
echo "  OUTROOT=$OUTROOT"
echo "  FINAL_OUTDIR=$FINAL_OUTDIR"

mkdir -p "$OUTROOT"


deps=$(IFS=:; echo "${job_ids[*]}")
merge_out=$(
  sbatch \
    --export=INDIR="$OUTROOT",OUTDIR="$FINAL_OUTDIR" \
    sub_learnable_dz_24cases_merge.sh
)
echo "$merge_out"
merge_id=$(echo "$merge_out" | awk '{print $4}')

echo
echo "Submitted shard jobs:"
for i in "${!job_ids[@]}"; do
  echo "  shard $i -> ${job_ids[$i]}"
done
echo "Merge job: $merge_id"
echo "Final output dir: $FINAL_OUTDIR"
