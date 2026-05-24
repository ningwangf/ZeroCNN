#!/usr/bin/env zsh
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
export MPLCONFIGDIR="$(pwd)/.matplotlib"
mkdir -p "$MPLCONFIGDIR"

EPOCHS="${1:-200}"
SEEDS="${2:-42,43,44}"

echo "Running method1..."
./run_method1_comparison.sh "$EPOCHS" "$SEEDS"

echo "Running methods2to5 (+ methods6/7)..."
./run_methods2to7_comparison.sh "$EPOCHS" "$SEEDS" "2,3,4,5,6,7"

echo "Running scanP..."
./run_scanP_comparison.sh "$EPOCHS" "$SEEDS"

echo "Running scanN..."
./run_scanN_comparison.sh "$EPOCHS" "$SEEDS"

echo "Running scan2..."
./run_scan2_comparison.sh "$EPOCHS" "$SEEDS"

echo "Generating final report..."
python tools/generate_final_analysis_report.py

echo ""
echo "Done."
echo "Final PDF:"
echo "comparison/final_report/Ning_Wang_Complete_Comparison_Report.pdf"
