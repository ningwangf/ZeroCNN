#!/usr/bin/env bash
set -euo pipefail

# Submit unfinished Stage-3 cases in parallel by dz shards.
# Intended use after stopping the long sequential V2Stage3 job.
# Default target cases: D_IN_Nm and D_BN_Hy.

NOTEBOOK="${NOTEBOOK:-Zero CNN.ipynb}"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46,47,48,49,50,51}"
OUTROOT="${OUTROOT:-comparison/arch_loss_dz_scan_v2/stage3_alignment_parallel}"

# Split 8 dz values into 4 shards (2 each) to run in parallel.
DZ_SHARDS=(
  "0.6,0.7"
  "0.8,0.9"
  "1.0,1.1"
  "1.2,1.3"
)

# Remaining cases.
# format: tag plane arch loss
CASES=(
  "D_IN_Nm dual IN Nm"
  "D_BN_Hy dual BN Hy"
)

mkdir -p "$OUTROOT"

for case in "${CASES[@]}"; do
  read -r TAG PLANE ARCH LOSS <<< "$case"
  CASE_ROOT="$OUTROOT/$TAG"
  mkdir -p "$CASE_ROOT/shards"

  echo "==> Submitting shards for $TAG (plane=$PLANE arch=$ARCH loss=$LOSS)"
  idx=0
  for dz in "${DZ_SHARDS[@]}"; do
    idx=$((idx+1))
    shard_name="dz$(echo "$dz" | tr ',' '_')"
    outdir="$CASE_ROOT/shards/$shard_name"

    sbatch \
      --job-name="St3_${TAG}_$idx" \
      ./sub_stage3_case_shard.sh \
      "$NOTEBOOK" "$EPOCHS" "$SEEDS" "$PLANE" "$ARCH" "$LOSS" "$dz" "$outdir"
  done

  cat <<MSG
Submitted 4 shard jobs for $TAG.
After they finish, merge with:
  python tools/arch_compare_v2/merge_stage3_case_shards.py --indir "$CASE_ROOT"
MSG
  echo

done
