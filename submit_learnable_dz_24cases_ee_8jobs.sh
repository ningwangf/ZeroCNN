#!/usr/bin/env bash
set -euo pipefail

NOTEBOOK="${NOTEBOOK:-Zero CNN.ipynb}"
EPOCHS="${EPOCHS:-200}"
DEFAULT_SEEDS="42,43,44,45,46"
SEEDS="${SEEDS:-$DEFAULT_SEEDS}"
ALLOW_SINGLE_SEED="${ALLOW_SINGLE_SEED:-0}"
TOTAL_SHARDS="${TOTAL_SHARDS:-7}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
OUTROOT="${OUTROOT:-comparison/learnable_dz_24cases_ee_parallel_${RUN_TAG}}"
FINAL_OUTDIR="${FINAL_OUTDIR:-comparison/learnable_dz_24cases_ee_${RUN_TAG}}"
ALLOW_REUSE_OUTROOT="${ALLOW_REUSE_OUTROOT:-0}"
ALLOW_REUSE_OUTDIR="${ALLOW_REUSE_OUTDIR:-0}"

# Early-exit defaults: stop after 20 consecutive epochs without phase-RMSE and dz improvement.
JOINT_EARLY_EXIT="${JOINT_EARLY_EXIT:-on}"
JOINT_EE_WARMUP_EPOCHS="${JOINT_EE_WARMUP_EPOCHS:-100}"
JOINT_EE_PATIENCE="${JOINT_EE_PATIENCE:-20}"
JOINT_EE_RMSE_ABS="${JOINT_EE_RMSE_ABS:-1e-6}"
JOINT_EE_RMSE_REL="${JOINT_EE_RMSE_REL:-1e-3}"
JOINT_EE_DZ_TOL="${JOINT_EE_DZ_TOL:-1e-4}"
JOINT_EE_ENABLE_RMSE_GATE="${JOINT_EE_ENABLE_RMSE_GATE:-on}"
JOINT_EE_RMSE_GATE_ABS="${JOINT_EE_RMSE_GATE_ABS:-0.2}"

seed_count=$(awk -F',' '{print NF}' <<< "$SEEDS")
if [[ "$ALLOW_SINGLE_SEED" != "1" && "$seed_count" -lt 2 ]]; then
  echo "WARNING: SEEDS='$SEEDS' is single-seed. Resetting to default multi-seed: $DEFAULT_SEEDS"
  SEEDS="$DEFAULT_SEEDS"
  seed_count=$(awk -F',' '{print NF}' <<< "$SEEDS")
fi

echo "Submit config (EE):"
echo "  NOTEBOOK=$NOTEBOOK"
echo "  EPOCHS=$EPOCHS"
echo "  SEEDS=$SEEDS"
echo "  TOTAL_SHARDS=$TOTAL_SHARDS"
echo "  OUTROOT=$OUTROOT"
echo "  FINAL_OUTDIR=$FINAL_OUTDIR"
echo "  EE: warmup=$JOINT_EE_WARMUP_EPOCHS patience=$JOINT_EE_PATIENCE rmse_abs=$JOINT_EE_RMSE_ABS rmse_rel=$JOINT_EE_RMSE_REL dz_tol=$JOINT_EE_DZ_TOL gate=$JOINT_EE_ENABLE_RMSE_GATE gate_abs=$JOINT_EE_RMSE_GATE_ABS"

if [[ -d "$OUTROOT" ]] && compgen -G "$OUTROOT/shard_*" > /dev/null; then
  if [[ "$ALLOW_REUSE_OUTROOT" != "1" ]]; then
    echo "ERROR: OUTROOT already contains shard outputs: $OUTROOT"
    exit 1
  fi
fi

if [[ -d "$FINAL_OUTDIR" ]] && compgen -G "$FINAL_OUTDIR/*.csv" > /dev/null; then
  if [[ "$ALLOW_REUSE_OUTDIR" != "1" ]]; then
    echo "ERROR: FINAL_OUTDIR already contains CSV outputs: $FINAL_OUTDIR"
    exit 1
  fi
fi

mkdir -p "$OUTROOT"
mkdir -p comparison
printf "%s\n" "$OUTROOT" > comparison/.last_learnable_dz_non_gs_outroot
printf "%s\n" "$FINAL_OUTDIR" > comparison/.last_learnable_dz_non_gs_outdir

job_ids=()
for ((sid=0; sid<TOTAL_SHARDS; sid++)); do
  submit_out=$(
    sbatch \
      --export=ALL,NOTEBOOK="$NOTEBOOK",EPOCHS="$EPOCHS",SEEDS="$SEEDS",TOTAL_SHARDS="$TOTAL_SHARDS",SHARD_ID="$sid",OUTROOT="$OUTROOT",JOINT_EARLY_EXIT="$JOINT_EARLY_EXIT",JOINT_EE_WARMUP_EPOCHS="$JOINT_EE_WARMUP_EPOCHS",JOINT_EE_PATIENCE="$JOINT_EE_PATIENCE",JOINT_EE_RMSE_ABS="$JOINT_EE_RMSE_ABS",JOINT_EE_RMSE_REL="$JOINT_EE_RMSE_REL",JOINT_EE_DZ_TOL="$JOINT_EE_DZ_TOL",JOINT_EE_ENABLE_RMSE_GATE="$JOINT_EE_ENABLE_RMSE_GATE",JOINT_EE_RMSE_GATE_ABS="$JOINT_EE_RMSE_GATE_ABS" \
      sub_learnable_dz_24cases_shard.sh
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
    --export=INDIR="$OUTROOT",OUTDIR="$FINAL_OUTDIR",EXPECTED_SHARDS="$TOTAL_SHARDS",STRICT_SHARDS=1 \
    sub_learnable_dz_24cases_merge.sh
)
echo "$merge_out"
merge_id=$(echo "$merge_out" | awk '{print $4}')

echo
echo "Submitted EE shard jobs:"
for i in "${!job_ids[@]}"; do
  echo "  shard $i -> ${job_ids[$i]}"
done
echo "Merge job: $merge_id"
echo "Final output dir: $FINAL_OUTDIR"
