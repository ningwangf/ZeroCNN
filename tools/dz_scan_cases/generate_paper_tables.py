#!/usr/bin/env python3
import argparse
import os

import numpy as np
import pandas as pd


def sig_mark(ci_low: float, ci_high: float) -> str:
    if np.isnan(ci_low) or np.isnan(ci_high):
        return ""
    if ci_low > 0 or ci_high < 0:
        return "*"
    return ""


def main():
    parser = argparse.ArgumentParser(description="Generate compact paper tables from semantic dz scan outputs.")
    parser.add_argument("--indir", default="comparison/semantic_dz_scan")
    parser.add_argument("--outdir", default="comparison/semantic_dz_scan/paper_tables")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    best = pd.read_csv(os.path.join(args.indir, "best_dz_by_case.csv"))
    paired = pd.read_csv(os.path.join(args.indir, "paired_seed_stats.csv"))
    robust = pd.read_csv(os.path.join(args.indir, "robust_by_case_dz.csv"))
    sens = pd.read_csv(os.path.join(args.indir, "seed_sensitivity_bestdz.csv"))

    # Table 1: compact method ranking at best dz
    keep_order = ["D-norm", "D-hybrid", "S-hybrid", "S-norm", "S-base", "D-base", "S-tv", "D-tv"]
    table1 = best.copy()
    table1["case_rank"] = table1["case_id"].map({k: i for i, k in enumerate(keep_order)})
    table1 = table1.sort_values(["case_rank", "phase_rmse_full_mean"]).drop(columns=["case_rank"])
    table1 = table1[
        [
            "case_id",
            "plane",
            "loss_family",
            "dz_scale",
            "phase_rmse_full_mean",
            "phase_rmse_full_std",
            "phase_ssim_full_mean",
            "physics_rmse_full_mean",
            "selected_epoch_mean",
        ]
    ].copy()
    table1.columns = [
        "case_id",
        "plane",
        "loss",
        "best_dz_scale",
        "rmse_mean",
        "rmse_std",
        "ssim_mean",
        "physics_rmse_mean",
        "selected_epoch_mean",
    ]
    table1.to_csv(os.path.join(args.outdir, "table_main_bestdz_compact.csv"), index=False, float_format="%.5f")

    # Table 2: significance vs plane baseline at best dz
    p = paired[(paired["metric"] == "phase_rmse_full") & (paired["context"] == "best_dz")].copy()
    rows = []
    for case_id in best["case_id"].tolist():
        if case_id.startswith("S-") and case_id != "S-base":
            a, b = "S-base", case_id
        elif case_id.startswith("D-") and case_id != "D-base":
            a, b = "D-base", case_id
        else:
            continue
        m = p[(p["case_a"] == a) & (p["case_b"] == b)]
        if m.empty:
            continue
        r = m.iloc[0]
        rows.append(
            {
                "baseline": a,
                "method": b,
                "n_pairs": int(r["n_pairs"]),
                "mean_improvement": float(r["mean_improvement_b_over_a"]),
                "ci95_low": float(r["ci95_low"]),
                "ci95_high": float(r["ci95_high"]),
                "win_rate": float(r["win_rate_b"]),
                "significant": sig_mark(float(r["ci95_low"]), float(r["ci95_high"])),
            }
        )
    table2 = pd.DataFrame(rows).sort_values(["baseline", "mean_improvement"], ascending=[True, False])
    table2.to_csv(os.path.join(args.outdir, "table_vs_baseline_significance.csv"), index=False, float_format="%.5f")

    # Table 3: top-method pairwise significance (best dz)
    top = ["D-norm", "D-hybrid", "S-hybrid", "S-norm", "S-base"]
    t3 = p[p["case_a"].isin(top) & p["case_b"].isin(top)].copy()
    t3["significant"] = t3.apply(lambda r: sig_mark(float(r["ci95_low"]), float(r["ci95_high"])), axis=1)
    t3 = t3[
        [
            "case_a",
            "case_b",
            "n_pairs",
            "mean_improvement_b_over_a",
            "ci95_low",
            "ci95_high",
            "win_rate_b",
            "significant",
        ]
    ].sort_values("mean_improvement_b_over_a", ascending=False)
    t3.to_csv(os.path.join(args.outdir, "table_top_pairwise_significance.csv"), index=False, float_format="%.5f")

    # Table 4: robust stats at best dz
    best_key = best[["case_id", "dz_scale"]].rename(columns={"dz_scale": "best_dz_scale"})
    r = robust.merge(best_key, on="case_id", how="inner")
    r = r[np.isclose(r["dz_scale"], r["best_dz_scale"])].copy()
    t4 = r[
        [
            "case_id",
            "dz_scale",
            "phase_rmse_median",
            "phase_rmse_iqr",
            "phase_rmse_min",
            "phase_rmse_max",
            "phase_rmse_max_over_median",
        ]
    ].sort_values("phase_rmse_median")
    t4.to_csv(os.path.join(args.outdir, "table_bestdz_robust_rmse.csv"), index=False, float_format="%.5f")

    # Table 5: seed sensitivity ranking
    t5 = sens[
        [
            "case_id",
            "best_dz_scale",
            "phase_rmse_mean",
            "phase_rmse_std",
            "phase_rmse_median",
            "phase_rmse_iqr",
            "phase_rmse_range",
            "phase_rmse_max_over_median",
        ]
    ].sort_values(["phase_rmse_iqr", "phase_rmse_range"], ascending=[False, False])
    t5.to_csv(os.path.join(args.outdir, "table_seed_sensitivity_bestdz.csv"), index=False, float_format="%.5f")

    print("Generated:")
    print("-", os.path.join(args.outdir, "table_main_bestdz_compact.csv"))
    print("-", os.path.join(args.outdir, "table_vs_baseline_significance.csv"))
    print("-", os.path.join(args.outdir, "table_top_pairwise_significance.csv"))
    print("-", os.path.join(args.outdir, "table_bestdz_robust_rmse.csv"))
    print("-", os.path.join(args.outdir, "table_seed_sensitivity_bestdz.csv"))


if __name__ == "__main__":
    main()
