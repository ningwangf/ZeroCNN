#!/usr/bin/env bash
set -euo pipefail

NON_GS="${NON_GS:-comparison/learnable_dz_24cases_20260315_235111/all_runs.csv}"
GS="${GS:-comparison/learnable_dz_24cases_gs_20260316_065945/all_runs.csv}"
X_METRIC="${X_METRIC:-physics_rmse_full}"
Y_METRIC="${Y_METRIC:-phase_rmse_full}"
X_LABEL="${X_LABEL:-physics_rmse_full (intensity mismatch)}"
Y_LABEL="${Y_LABEL:-phase_rmse_full (phase error)}"
TITLE="${TITLE:-Final intensity-fit vs phase error}"
OUT="${OUT:-comparison/learnable_dz_physics_phase_scatter.png}"
COPY_TO_PAPER="${COPY_TO_PAPER:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Plot selection-alignment scatter"
echo " non-gs: $NON_GS"
echo " gs:     $GS"
echo " x/y:    $X_METRIC vs $Y_METRIC"
echo " out:    $OUT"
echo " copy:   $COPY_TO_PAPER"

args=(
  --non-gs "$NON_GS"
  --gs "$GS"
  --out "$OUT"
  --x-metric "$X_METRIC"
  --y-metric "$Y_METRIC"
  --x-label "$X_LABEL"
  --y-label "$Y_LABEL"
  --title "$TITLE"
)
if [[ "$COPY_TO_PAPER" == "1" || "${COPY_TO_PAPER,,}" == "true" || "${COPY_TO_PAPER,,}" == "yes" ]]; then
  args+=(--copy-to-paper --paper-fig "paper/fig/duallearn_physics_phase_scatter.png")
fi

"$PYTHON_BIN" tools/arch_compare/plot_selection_alignment_scatter.py "${args[@]}"

echo "==> Done"
