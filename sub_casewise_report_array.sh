#!/bin/bash
#SBATCH --job-name=CaseRptP
#SBATCH --output=CaseRptP-%A_%a.out
#SBATCH --error=CaseRptP-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --array=0-7
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

ROOT="/mnt/lab/People/Ning/ZeroCNN"
cd "$ROOT"

echo "PWD: $(pwd)"
echo "HOST: $(hostname)"
echo "DATE: $(date)"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

python3 -c "import tensorflow as tf; print('TF:', tf.__version__)"

TOTAL_SHARDS="${TOTAL_SHARDS:-8}"
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"
ALL_RUNS="${ALL_RUNS:-comparison/arch_loss_dz_scan/all_runs.csv}"
OUTDIR="${OUTDIR:-comparison/casewise_dz_phase_report_parallel}"
OUTPDF="casewise_dz_phase_report.part${SHARD_ID}.pdf"

mkdir -p "$OUTDIR"

CASES=$(python3 - <<'PY'
import os
import pandas as pd

arch_alias = {"ICN": "IN", "TEnh": "TE", "BN": "BN", "IN": "IN", "TE": "TE"}
loss_alias = {"Data": "Dt", "Norm": "Nm", "TV": "Tv", "Hybrid": "Hy", "Dt": "Dt", "Nm": "Nm", "Tv": "Tv", "Hy": "Hy"}

def canon(cid: str) -> str:
    p = str(cid).split("-")
    if len(p) != 3:
        return str(cid)
    return f"{p[0]}-{arch_alias.get(p[1], p[1])}-{loss_alias.get(p[2], p[2])}"

all_runs = os.environ.get("ALL_RUNS", "comparison/arch_loss_dz_scan/all_runs.csv")
sid = int(os.environ.get("SHARD_ID", "0"))
tot = int(os.environ.get("TOTAL_SHARDS", "8"))

df = pd.read_csv(all_runs)
cases = sorted({canon(x) for x in df["case_id"].astype(str).tolist()})

chunks = [cases[i::tot] for i in range(tot)]
picked = chunks[sid] if sid < len(chunks) else []
print(",".join(picked))
PY
)

if [[ -z "$CASES" ]]; then
  echo "No cases assigned to shard $SHARD_ID"
  exit 0
fi

echo "Shard $SHARD_ID cases: $CASES"

export CASES
export ALL_RUNS
export OUTDIR
export OUTPDF

bash run_casewise_dz_phase_report.sh

echo "Shard done: $OUTDIR/$OUTPDF"

