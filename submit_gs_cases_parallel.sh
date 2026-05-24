#!/usr/bin/env bash
set -euo pipefail

# Submit GS-enhanced runs as independent SLURM jobs (one case per job) so they run in parallel.
#
# Usage:
#   bash submit_gs_cases_parallel.sh [max_inflight]
#
# Optional env overrides:
#   EPOCHS=200
#   SEEDS="42,43,44,45,46"
#   DZ_SCALES="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3"
#   PLANES="single,dual"
#   ARCHITECTURES="BN,IN,TE"
#   LOSSES="Dt,Nm,Tv,Hy"
#   GS_STEPS=10
#   BASE_OUTDIR="comparison/arch_loss_dz_scan_gs_parallel"
#   PARTITION=dgx TIME_LIMIT=36:00:00 GPUS=1 CPUS=8 MEM=64G

MAX_INFLIGHT="${1:-8}"

EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-42,43,44,45,46}"
DZ_SCALES="${DZ_SCALES:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
PLANES="${PLANES:-single,dual}"
ARCHITECTURES="${ARCHITECTURES:-BN,IN,TE}"
LOSSES="${LOSSES:-Dt,Nm,Tv,Hy}"
GS_STEPS="${GS_STEPS:-10}"

TV_WEIGHT="${TV_WEIGHT:-1e-4}"
HYBRID_ALPHA="${HYBRID_ALPHA:-0.5}"
LAMBDA_INV="${LAMBDA_INV:-0.03}"
EARLY_EXIT="${EARLY_EXIT:-on}"
TARGET_MODE="${TARGET_MODE:-bn_data_median}"
TARGET_VALUE="${TARGET_VALUE:-0.9}"
TARGET_EPS="${TARGET_EPS:-1e-6}"
TARGET_K="${TARGET_K:-3}"
SELECTION_ALIGNMENT="${SELECTION_ALIGNMENT:-off}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-2000}"

PARTITION="${PARTITION:-dgx}"
TIME_LIMIT="${TIME_LIMIT:-36:00:00}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
JOB_PREFIX="${JOB_PREFIX:-GSCase}"
BASE_OUTDIR="${BASE_OUTDIR:-comparison/arch_loss_dz_scan_gs_parallel}"
LOG_DIR="${LOG_DIR:-slurm_gs_parallel_logs}"

mkdir -p "$LOG_DIR"

IFS=',' read -r -a PLANES_ARR <<< "$PLANES"
IFS=',' read -r -a ARCH_ARR <<< "$ARCHITECTURES"
IFS=',' read -r -a LOSS_ARR <<< "$LOSSES"

echo "[INFO] GS testing cases to submit:"
case_idx=0
for plane in "${PLANES_ARR[@]}"; do
  for arch in "${ARCH_ARR[@]}"; do
    for loss in "${LOSS_ARR[@]}"; do
      case_idx=$((case_idx + 1))
      echo "  ${case_idx}. ${plane}_${arch}_${loss}"
    done
  done
done
echo "[INFO] Total cases: $case_idx"
echo "[INFO] max_inflight: $MAX_INFLIGHT"

inflight_jobs() {
  squeue -u "$USER" -h -o "%j" | grep -c "^${JOB_PREFIX}_" || true
}

submit_case() {
  local plane="$1"
  local arch="$2"
  local loss="$3"
  local idx="$4"

  local case_id="${plane}_${arch}_${loss}"
  local jname="${JOB_PREFIX}_$(printf "%03d" "$idx")"
  local outdir="${BASE_OUTDIR}/${case_id}"
  local wrapped

  wrapped="cd /mnt/lab/People/Ning/ZeroCNN && python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image && export MPLCONFIGDIR=/mnt/lab/People/Ning/ZeroCNN/.matplotlib && export IPYTHONDIR=/mnt/lab/People/Ning/ZeroCNN/.ipython && mkdir -p /mnt/lab/People/Ning/ZeroCNN/.matplotlib /mnt/lab/People/Ning/ZeroCNN/.ipython && PYTHON_BIN=python CONDA_ENV= DZ_SCALES=\"$DZ_SCALES\" PLANES=\"$plane\" ARCHITECTURES=\"$arch\" LOSSES=\"$loss\" TV_WEIGHT=\"$TV_WEIGHT\" HYBRID_ALPHA=\"$HYBRID_ALPHA\" LAMBDA_INV=\"$LAMBDA_INV\" EARLY_EXIT=\"$EARLY_EXIT\" TARGET_MODE=\"$TARGET_MODE\" TARGET_VALUE=\"$TARGET_VALUE\" TARGET_EPS=\"$TARGET_EPS\" TARGET_K=\"$TARGET_K\" SELECTION_ALIGNMENT=\"$SELECTION_ALIGNMENT\" BOOTSTRAP_SAMPLES=\"$BOOTSTRAP_SAMPLES\" GS_STEPS=\"$GS_STEPS\" bash ./run_arch_loss_dz_scan_gs.sh \"Zero CNN.ipynb\" \"$EPOCHS\" \"$SEEDS\" \"$outdir\""

  sbatch \
    --partition="$PARTITION" \
    --job-name="$jname" \
    --time="$TIME_LIMIT" \
    --gpus="$GPUS" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3" \
    --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab \
    --output="$LOG_DIR/${jname}-%j.out" \
    --error="$LOG_DIR/${jname}-%j.err" \
    --wrap="$wrapped"
}

idx=0
for plane in "${PLANES_ARR[@]}"; do
  for arch in "${ARCH_ARR[@]}"; do
    for loss in "${LOSS_ARR[@]}"; do
      while true; do
        n="$(inflight_jobs)"
        if (( n < MAX_INFLIGHT )); then
          break
        fi
        sleep 15
      done

      idx=$((idx + 1))
      echo "[SUBMIT] #$idx plane=$plane arch=$arch loss=$loss"
      submit_case "$plane" "$arch" "$loss" "$idx"
      sleep 1
    done
  done
done

echo "[DONE] Submitted $idx GS case jobs in parallel (max inflight=$MAX_INFLIGHT)"
