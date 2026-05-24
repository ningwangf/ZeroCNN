#!/bin/bash

#SBATCH --job-name=QualDidzLrn
#SBATCH --output=QualDidzLrnOut-%j.out
#SBATCH --error=QualDidzLrnErr-%j.err
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --container-image="docker://nvcr.io#nvidia/tensorflow:24.09-tf2-py3"
#SBATCH --container-mounts=/network/rit/lab/petruccellilab:/mnt/lab

set -euo pipefail

cd /mnt/lab/People/Ning/ZeroCNN
python3 -m pip install --user --no-cache-dir matplotlib pandas scikit-image

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

# Prefer latest merged non-GS learnable-dz output from pointer file.
if [[ -f comparison/.last_learnable_dz_non_gs_outdir ]]; then
  OUTDIR="$(cat comparison/.last_learnable_dz_non_gs_outdir)"
else
  OUTDIR="comparison/learnable_dz_24cases"
fi
ALL_RUNS="${OUTDIR}/all_runs.csv"
RANKED="${OUTDIR}/summary_by_case_init_ranked.csv"

if [[ ! -f "$ALL_RUNS" ]]; then
  echo "ERROR: missing $ALL_RUNS"
  exit 1
fi
if [[ ! -f "$RANKED" ]]; then
  echo "ERROR: missing $RANKED"
  exit 1
fi

# Top row by phase_rmse_mean; skip duplicated/extra header rows.
BEST_ROW="$(awk -F, 'NR>1 && $1!="case_id" {print; exit}' "$RANKED")"
BEST_CASE_ID="$(echo "$BEST_ROW" | awk -F, '{print $1}')"
BEST_DZ_SCALE="$(echo "$BEST_ROW" | awk -F, '{print $5}')"

if [[ -z "${BEST_CASE_ID:-}" || -z "${BEST_DZ_SCALE:-}" ]]; then
  echo "ERROR: cannot parse best case from $RANKED"
  exit 1
fi

TAG="${TAG:-learnable_latest}"
BASELINE_CASE_ID="${BASELINE_CASE_ID:-S-BN-Dt}"
BASELINE_DZ_SCALE="${BASELINE_DZ_SCALE:-1.0}"
TIE_DZ_SCALE="${TIE_DZ_SCALE:-1.0}"
DIDZ_REF_DZ_SCALE="${DIDZ_REF_DZ_SCALE:-1.0}"
EPOCHS="${EPOCHS:-200}"
OUTQUAL="${OUTQUAL:-comparison/qualitative_didz}"

echo "Using OUTDIR=$OUTDIR"
echo "Using BEST_CASE_ID=$BEST_CASE_ID BEST_DZ_SCALE=$BEST_DZ_SCALE"
echo "TAG=$TAG"

python tools/arch_compare/export_qualitative_and_didz.py \
  --notebook "Zero CNN.ipynb" \
  --all-runs "$ALL_RUNS" \
  --best-case-id "$BEST_CASE_ID" \
  --best-dz-scale "$BEST_DZ_SCALE" \
  --baseline-case-id "$BASELINE_CASE_ID" \
  --baseline-dz-scale "$BASELINE_DZ_SCALE" \
  --tie-dz-scale "$TIE_DZ_SCALE" \
  --didz-ref-dz-scale "$DIDZ_REF_DZ_SCALE" \
  --epochs "$EPOCHS" \
  --outdir "$OUTQUAL" \
  --name-tag "$TAG" \
  --copy-to-paper

echo "==> Done."
echo "outdir: $OUTQUAL"
echo "paper fig: paper/fig/qual_notebook_baseline_vs_best_${TAG}.png"
