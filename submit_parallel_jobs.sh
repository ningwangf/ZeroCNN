#!/bin/bash
set -euo pipefail

# Submit many experiment commands as separate SLURM jobs with throttled parallelism.
#
# Usage:
#   bash submit_parallel_jobs.sh [task_file] [max_inflight]
# Example:
#   bash submit_parallel_jobs.sh tasks_parallel.txt 8
#
# Environment overrides (optional):
#   PARTITION=dgx TIME_LIMIT=08:00:00 GPUS=1 CPUS=8 MEM=64G JOB_PREFIX=PRBench LOG_DIR=slurm_parallel_logs

TASK_FILE="${1:-tasks_parallel.txt}"
MAX_INFLIGHT="${2:-8}"

PARTITION="${PARTITION:-dgx}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
JOB_PREFIX="${JOB_PREFIX:-PRBench}"
LOG_DIR="${LOG_DIR:-slurm_parallel_logs}"
WORKDIR="/Volumes/petruccellilab/People/Ning/ZeroCNN"

mkdir -p "$LOG_DIR"

if [[ ! -f "$TASK_FILE" ]]; then
  echo "[ERROR] Task file not found: $TASK_FILE"
  exit 1
fi

if ! [[ "$MAX_INFLIGHT" =~ ^[0-9]+$ ]] || [[ "$MAX_INFLIGHT" -lt 1 ]]; then
  echo "[ERROR] max_inflight must be a positive integer. Got: $MAX_INFLIGHT"
  exit 1
fi

submit_one() {
  local cmd="$1"
  local idx="$2"
  local jname="${JOB_PREFIX}_$(printf "%03d" "$idx")"

  sbatch \
    --partition="$PARTITION" \
    --job-name="$jname" \
    --time="$TIME_LIMIT" \
    --gpus="$GPUS" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --output="$LOG_DIR/${jname}-%j.out" \
    --error="$LOG_DIR/${jname}-%j.err" \
    --wrap="cd $WORKDIR && $cmd"
}

inflight_jobs() {
  squeue -u "$USER" -h -o "%j" | grep -c "^${JOB_PREFIX}_" || true
}

idx=0
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" ]] && continue
  [[ "$line" =~ ^[[:space:]]*# ]] && continue

  while true; do
    n="$(inflight_jobs)"
    if (( n < MAX_INFLIGHT )); then
      break
    fi
    sleep 15
  done

  idx=$((idx + 1))
  echo "[SUBMIT] #$idx: $line"
  submit_one "$line" "$idx"
  sleep 1
done < "$TASK_FILE"

echo "[DONE] Submitted $idx jobs from $TASK_FILE with max_inflight=$MAX_INFLIGHT"
