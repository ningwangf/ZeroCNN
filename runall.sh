#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
ROOT_DIR="$(pwd)"

USE_VENV="${USE_VENV:-1}"
if [ "$USE_VENV" = "1" ]; then
  if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m pip install --user --no-cache-dir virtualenv
    export PATH="$HOME/.local/bin:$PATH"
    python3 -m virtualenv --system-site-packages .venv
  fi
  source .venv/bin/activate
else
  echo "USE_VENV=0 -> using container/system Python directly"
fi

export MPLCONFIGDIR="$(pwd)/.matplotlib"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$MPLCONFIGDIR" "$IPYTHONDIR"

EPOCHS="${1:-200}"
SEEDS="${2:-42,43,44}"
DZ_SCALES="${3:-0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3}"
METHODS="${4:-2,3,4,5,6,7}"
MIN_SELECT_EPOCH="${5:-20}"

echo "==> Running method1"
python tools/method1_validation_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --outdir "comparison/method1"

echo "==> Running methods2-7"
python tools/methods2to7_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --methods "$METHODS" \
  --min-select-epoch "$MIN_SELECT_EPOCH" \
  --dz-scales "$DZ_SCALES" \
  --outdir "comparison"

echo "==> Running scanP (+dz only)"
python tools/scan_single_polarity_loss_selected.py \
  --mode plus \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --outdir "comparison/scanP"

echo "==> Running scanN (-dz only)"
python tools/scan_single_polarity_loss_selected.py \
  --mode minus \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --outdir "comparison/scanN"

echo "==> Running scan2 (+dz/-dz joint)"
python tools/scan2_loss_selected_comparison.py \
  --notebook "Zero CNN.ipynb" \
  --epochs "$EPOCHS" \
  --seeds "$SEEDS" \
  --dz-scales "$DZ_SCALES" \
  --outdir "comparison/scan2"

echo "==> Rebuilding scan_compare_all tables"
python - <<PY
import os
import numpy as np
import pandas as pd

root = r"${ROOT_DIR}"
outdir = os.path.join(root, "comparison", "scan_compare_all")
os.makedirs(outdir, exist_ok=True)

scanp = pd.read_csv(os.path.join(root, "comparison", "scanP", "scanP_metrics_summary.csv"))
scann = pd.read_csv(os.path.join(root, "comparison", "scanN", "scanN_metrics_summary.csv"))
scan2 = pd.read_csv(os.path.join(root, "comparison", "scan2", "scan2_metrics_summary.csv"))

def prefer_original_variant(df):
    d = df.copy()
    if "variant" in d.columns:
        has_orig = (d["variant"] == "original").any()
        if has_orig:
            d = d[d["variant"] == "original"].copy()
    return d

scanp = prefer_original_variant(scanp)
scann = prefer_original_variant(scann)
scan2 = prefer_original_variant(scan2)

metric_cols = [
    "dz_scale",
    "phase_rmse_full_mean",
    "phase_rmse_full_std",
    "phase_ssim_full_mean",
    "physics_rmse_plus_full_mean",
    "physics_rmse_minus_full_mean",
    "best_train_loss_mean",
    "selected_epoch_mean",
]

def pick_nearest_scale(df, s=1.0):
    d = df.copy()
    i = (d["dz_scale"] - s).abs().idxmin()
    return d.loc[i]

def pick_best_rmse(df):
    return df.loc[df["phase_rmse_full_mean"].idxmin()]

rows = []

# baseline_default: scanP (plus mode) at dz_scale ~ 1.0
r = pick_nearest_scale(scanp, 1.0)
rows.append(
    {
        "version": "baseline_default",
        "method_label": "baseline (+dz only, fixed dz=1.0)",
        **{k: float(r[k]) for k in metric_cols},
    }
)

# scanP best
r = pick_best_rmse(scanp)
rows.append(
    {
        "version": "scanP_best",
        "method_label": "+dz only (original), best over dz",
        **{k: float(r[k]) for k in metric_cols},
    }
)

# scanN best
r = pick_best_rmse(scann)
rows.append(
    {
        "version": "scanN_best",
        "method_label": "-dz only, best over dz",
        **{k: float(r[k]) for k in metric_cols},
    }
)

# scan2 plus/dual (if available)
if "method" in scan2.columns:
    s2_plus = scan2[scan2["method"] == "original_plus_only"].copy()
    s2_dual = scan2[scan2["method"] == "dual_plane_pm"].copy()
    if len(s2_plus):
        r = pick_best_rmse(s2_plus)
        rows.append(
            {
                "version": "scan2_plus_best",
                "method_label": "scan2 branch: +dz only, best over dz",
                **{k: float(r[k]) for k in metric_cols},
            }
        )
    if len(s2_dual):
        r = pick_best_rmse(s2_dual)
        rows.append(
            {
                "version": "scan2_dual_best",
                "method_label": "scan2 branch: +dz & -dz, best over dz",
                **{k: float(r[k]) for k in metric_cols},
            }
        )

best = pd.DataFrame(rows)
best = best[
    [
        "version",
        "method_label",
        "dz_scale",
        "phase_rmse_full_mean",
        "phase_rmse_full_std",
        "phase_ssim_full_mean",
        "physics_rmse_plus_full_mean",
        "physics_rmse_minus_full_mean",
        "best_train_loss_mean",
        "selected_epoch_mean",
    ]
]
best.to_csv(os.path.join(outdir, "all_versions_best_comparison_with_scan2.csv"), index=False)

rank = best.sort_values("phase_rmse_full_mean", ascending=True).reset_index(drop=True)
rank.insert(0, "rank", np.arange(1, len(rank) + 1))
rank.to_csv(os.path.join(outdir, "all_versions_best_ranking_with_scan2.csv"), index=False)

# Build same-dz RMSE table
dz_vals = sorted(set(scanp["dz_scale"].tolist()) | set(scann["dz_scale"].tolist()) | set(scan2["dz_scale"].tolist()))

def map_rmse(df, key=None):
    d = df.copy()
    if key is not None and "method" in d.columns:
        d = d[d["method"] == key].copy()
    return {float(x): float(y) for x, y in zip(d["dz_scale"], d["phase_rmse_full_mean"])}

m_base = map_rmse(scanp)
m_n = map_rmse(scann)
m_s2p = map_rmse(scan2, "original_plus_only")
m_s2d = map_rmse(scan2, "dual_plane_pm")

same_rows = []
for dz in dz_vals:
    row = {
        "dz_scale": dz,
        "baseline_scanP_rmse": m_base.get(dz, np.nan),
        "scanN_rmse": m_n.get(dz, np.nan),
        "scan2_plus_rmse": m_s2p.get(dz, np.nan),
        "scan2_dual_rmse": m_s2d.get(dz, np.nan),
    }
    cands = {k: v for k, v in row.items() if k != "dz_scale" and pd.notna(v)}
    row["winner"] = min(cands, key=cands.get) if cands else ""
    same_rows.append(row)

same = pd.DataFrame(same_rows)
same.to_csv(os.path.join(outdir, "all_versions_same_dz_rmse_with_scan2.csv"), index=False)

same_sn = same[["dz_scale", "baseline_scanP_rmse", "scanN_rmse"]].copy()
same_sn["winner"] = same_sn[["baseline_scanP_rmse", "scanN_rmse"]].idxmin(axis=1)
same_sn.to_csv(os.path.join(outdir, "scanP_vs_scanN_same_dz.csv"), index=False)

# legacy compatibility files
best.to_csv(os.path.join(outdir, "all_versions_best_comparison.csv"), index=False)
rank.to_csv(os.path.join(outdir, "all_versions_best_ranking.csv"), index=False)

with open(os.path.join(outdir, "all_versions_comparison_with_scan2_report.md"), "w", encoding="utf-8") as f:
    f.write("# All Versions Comparison (with scan2)\n\n")
    f.write("## Best-per-version table\n\n")
    f.write(best.to_markdown(index=False))
    f.write("\n\n## Ranking\n\n")
    f.write(rank.to_markdown(index=False))
    f.write("\n\n## Same-dz RMSE\n\n")
    f.write(same.to_markdown(index=False))
PY

echo "==> Generating merged methods1-6 report"
python tools/generate_methods1to6_merged_report.py

echo "==> Generating final complete report"
python tools/generate_final_analysis_report.py

echo
echo "All tests completed."
echo "Key outputs:"
echo "- comparison/method1/method1_metrics_comparison.csv"
echo "- comparison/methods2to5_all_metrics_summary.csv"
echo "- comparison/scanP/scanP_metrics_summary.csv"
echo "- comparison/scanN/scanN_metrics_summary.csv"
echo "- comparison/scan2/scan2_metrics_summary.csv"
echo "- comparison/scan_compare_all/all_versions_best_ranking_with_scan2.csv"
echo "- comparison/methods1to6_merged/Ning_Wang_Methods1to6_Merged_Report.pdf"
echo "- comparison/final_report/Ning_Wang_Complete_Comparison_Report.pdf"
