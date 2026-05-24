#!/usr/bin/env python3
import math
import os
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = os.path.abspath(os.environ.get("ZERO_CNN_ROOT", os.path.join(os.path.dirname(__file__), "..")))
OUTDIR = os.path.join(ROOT, "comparison", "final_report")
os.makedirs(OUTDIR, exist_ok=True)

PATHS = {
    "best": os.path.join(ROOT, "comparison", "scan_compare_all", "all_versions_best_comparison_with_scan2.csv"),
    "rank": os.path.join(ROOT, "comparison", "scan_compare_all", "all_versions_best_ranking_with_scan2.csv"),
    "same_dz": os.path.join(ROOT, "comparison", "scan_compare_all", "all_versions_same_dz_rmse_with_scan2.csv"),
    "scan2_summary": os.path.join(ROOT, "comparison", "scan2", "scan2_metrics_summary.csv"),
    "scanp_summary": os.path.join(ROOT, "comparison", "scanP", "scanP_metrics_summary.csv"),
    "scann_summary": os.path.join(ROOT, "comparison", "scanN", "scanN_metrics_summary.csv"),
    "scan2_runs": os.path.join(ROOT, "comparison", "scan2", "scan2_per_run_metrics.csv"),
    "scanp_runs": os.path.join(ROOT, "comparison", "scanP", "scanP_per_run_metrics.csv"),
    "scann_runs": os.path.join(ROOT, "comparison", "scanN", "scanN_per_run_metrics.csv"),
}

OUTPDF = os.path.join(OUTDIR, "Ning_Wang_Scan_Study_IEEE_Style.pdf")
COMMON_SHORT = {
    "version": "ver",
    "dz_scale": "dz_s",
    "phase_rmse_full_mean": "rmse",
    "phase_rmse_full_std": "rmse_sd",
    "phase_ssim_full_mean": "ssim",
    "best_train_loss_mean": "Lmin",
    "selected_epoch_mean": "ep*",
    "configured_epochs_mean": "cfg_ep",
    "observed_epochs_mean": "obs_ep",
    "baseline_scanP_rmse": "V0/V1_rmse",
    "scanN_rmse": "V2_rmse",
}

VMAP = {
    "baseline_default": "V0",
    "scanP_best": "V1",
    "scanN_best": "V2",
}

VLEGEND = {
    "V0": "baseline (+dz-only, fixed dz=1.0)",
    "V1": "scanP (+dz-only, best dz)",
    "V2": "scanN (-dz-only, best dz)",
}


def ci95(mean, std, n):
    if n <= 0:
        return np.nan
    return 1.96 * std / math.sqrt(n)


def fmt_df(df):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: f"{x:.5f}" if pd.notna(x) else "nan")
    return out


def text_page(pdf, title, lines, subtitle=None):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    plt.axis("off")
    plt.text(0.04, 0.95, title, fontsize=19, fontweight="bold", va="top")
    if subtitle:
        plt.text(0.04, 0.91, subtitle, fontsize=11, va="top")
        y = 0.87
    else:
        y = 0.90
    for line in lines:
        plt.text(0.05, y, line, fontsize=10.5, va="top")
        y -= 0.032
        if y < 0.03:
            break
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def table_page(pdf, title, df, col_legend=None, row_legend=None):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left", pad=10, y=0.98)
    d = fmt_df(df).rename(columns={k: v for k, v in COMMON_SHORT.items() if k in df.columns})
    ncols = max(1, len(d.columns))
    colw = min(0.95 / ncols, 0.24)
    table_bottom = 0.20 if (col_legend or row_legend) else 0.08
    table_height = 0.68 if (col_legend or row_legend) else 0.82
    table = ax.table(
        cellText=d.values,
        colLabels=d.columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0.00, table_bottom, 1.00, table_height],
        colWidths=[colw] * ncols,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1.0, 1.28)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#555555")
        if r == 0:
            cell.set_facecolor("#DDEBF7")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F8F8F8")

    if col_legend:
        ax.text(0.02, 0.17, "Column legend:", transform=ax.transAxes, fontsize=8.8, fontweight="bold")
        for i, t in enumerate(col_legend[:8]):
            ax.text(0.02, 0.145 - 0.028 * i, t, transform=ax.transAxes, fontsize=7.8)
    if row_legend:
        ax.text(0.52, 0.17, "Row legend:", transform=ax.transAxes, fontsize=8.8, fontweight="bold")
        for i, t in enumerate(row_legend[:8]):
            ax.text(0.52, 0.145 - 0.028 * i, t, transform=ax.transAxes, fontsize=7.8)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def map_to_version(best_df):
    out = best_df.copy()
    out["version"] = out["version"].map(lambda x: VMAP.get(x, x))
    return out


def build_curves(scanp, scann):
    v1 = scanp[["dz_scale", "phase_rmse_full_mean"]].copy()
    v1["version"] = "V1"

    v2 = scann[["dz_scale", "phase_rmse_full_mean"]].copy()
    v2["version"] = "V2"

    curves = pd.concat([v1, v2], ignore_index=True)
    return curves


def best_rows_by_version(rank_df):
    rows = []
    for _, r in rank_df.iterrows():
        rows.append(
            {
                "ver": VMAP.get(r["version"], r["version"]),
                "dz": float(r["dz_scale"]),
                "rmse": float(r["phase_rmse_full_mean"]),
                "rmse_sd": float(r["phase_rmse_full_std"]),
                "ssim": float(r["phase_ssim_full_mean"]),
                "Lmin": float(r["best_train_loss_mean"]),
                "ep*": float(r["selected_epoch_mean"]),
            }
        )
    return pd.DataFrame(rows)


def build_seed_level_best(scanp_runs, scann_runs, rank_df):
    pick = {}
    for _, r in rank_df.iterrows():
        ver = VMAP.get(r["version"], r["version"])
        pick[ver] = float(r["dz_scale"])

    v0 = scanp_runs[scanp_runs["dz_scale"] == 1.0].copy()
    v0["version"] = "V0"

    v1 = scanp_runs[scanp_runs["dz_scale"] == pick["V1"]].copy()
    v1["version"] = "V1"

    v2 = scann_runs[scann_runs["dz_scale"] == pick["V2"]].copy()
    v2["version"] = "V2"

    return pd.concat([v0, v1, v2], ignore_index=True)


def effect_table(seed_best):
    base = seed_best[seed_best["version"] == "V0"]["phase_rmse_full"].to_numpy()
    rows = []
    for ver in ["V1", "V2"]:
        arr = seed_best[seed_best["version"] == ver]["phase_rmse_full"].to_numpy()
        imp = (base - arr)
        rel = (base - arr) / np.maximum(base, 1e-12) * 100.0
        rows.append(
            {
                "ver": ver,
                "mean_rmse": float(np.mean(arr)),
                "std_rmse": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "95CI": ci95(float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, len(arr)),
                "delta_vs_V0": float(np.mean(imp)),
                "rel_gain_%": float(np.mean(rel)),
            }
        )
    return pd.DataFrame(rows)


def correlation_table(scanp_runs, scann_runs):
    rows = []

    def add_rows(df, label):
        r = np.corrcoef(df["best_train_loss"], df["phase_rmse_full"])[0, 1]
        rows.append({"group": label, "n": len(df), "corr(loss,rmse)": float(r)})

    add_rows(scanp_runs, "scanP (+dz)")
    add_rows(scann_runs, "scanN (-dz)")
    return pd.DataFrame(rows)


def fig_rmse_curves(pdf, curves, rank_df):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    for ver in ["V1", "V2"]:
        d = curves[curves["version"] == ver].sort_values("dz_scale")
        ax.plot(d["dz_scale"], d["phase_rmse_full_mean"], marker="o", linewidth=2, label=f"{ver}: {VLEGEND[ver]}")
    # baseline point
    b = rank_df[rank_df["version"] == "baseline_default"].iloc[0]
    ax.scatter([b["dz_scale"]], [b["phase_rmse_full_mean"]], s=130, c="red", label="V0 baseline point")
    ax.set_xlabel("dz scale")
    ax.set_ylabel("Phase RMSE (full ground truth)")
    ax.set_title("RMSE-versus-dz Curves")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def fig_seed_box(pdf, seed_best):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    order = ["V0", "V1", "V2"]
    data = [seed_best[seed_best["version"] == v]["phase_rmse_full"].to_numpy() for v in order]
    ax.boxplot(data, tick_labels=order, showmeans=True)
    ax.set_ylabel("Phase RMSE (per-seed)")
    ax.set_title("Per-seed RMSE Distribution at Each Version's Selected dz")
    ax.grid(axis="y", alpha=0.3)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def fig_loss_rmse_scatter(pdf, scanp_runs, scann_runs):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.scatter(scanp_runs["best_train_loss"], scanp_runs["phase_rmse_full"], alpha=0.8, label="scanP", marker="o")
    ax.scatter(scann_runs["best_train_loss"], scann_runs["phase_rmse_full"], alpha=0.8, label="scanN", marker="s")
    ax.set_xlabel("Best training loss")
    ax.set_ylabel("Full-GT phase RMSE")
    ax.set_title("Loss versus Ground-Truth RMSE (baseline/scanP/scanN)")
    ax.grid(alpha=0.3)
    ax.legend()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _fmt_dz_list(values):
    vals = sorted({float(v) for v in values if pd.notna(v)})
    return "{" + ", ".join(f"{v:g}" for v in vals) + "}"


def main():
    best = pd.read_csv(PATHS["best"])
    rank = pd.read_csv(PATHS["rank"])
    same_dz = pd.read_csv(PATHS["same_dz"])
    scan2_sum = pd.read_csv(PATHS["scan2_summary"])
    scanp_sum = pd.read_csv(PATHS["scanp_summary"])
    scann_sum = pd.read_csv(PATHS["scann_summary"])
    scan2_runs = pd.read_csv(PATHS["scan2_runs"])
    scanp_runs = pd.read_csv(PATHS["scanp_runs"])
    scann_runs = pd.read_csv(PATHS["scann_runs"])
    dz_values_text = _fmt_dz_list(scanp_sum["dz_scale"].tolist() + scann_sum["dz_scale"].tolist() + scan2_sum["dz_scale"].tolist())

    # Exclude both scan2 branches from this report by design.
    best = best[best["version"].isin(["baseline_default", "scanP_best", "scanN_best"])].copy()
    rank = rank[rank["version"].isin(["baseline_default", "scanP_best", "scanN_best"])].copy()
    scan2_sum = scan2_sum[scan2_sum["method"] == "__none__"].copy()
    scan2_runs = scan2_runs[scan2_runs["method"] == "__none__"].copy()

    rank_short = map_to_version(rank)
    best_short = map_to_version(best)
    if "method_label" in rank_short.columns:
        rank_short = rank_short.drop(columns=["method_label"])
    if "method_label" in best_short.columns:
        best_short = best_short.drop(columns=["method_label"])

    curves = build_curves(scanp_sum, scann_sum)
    seed_best = build_seed_level_best(scanp_runs, scann_runs, rank)
    efx = effect_table(seed_best)
    cors = correlation_table(scanp_runs, scann_runs)

    top = rank.iloc[0]
    base = rank[rank["version"] == "baseline_default"].iloc[0]
    improve = (float(base["phase_rmse_full_mean"]) - float(top["phase_rmse_full_mean"])) / float(base["phase_rmse_full_mean"]) * 100.0
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with PdfPages(OUTPDF) as pdf:
        text_page(
            pdf,
            "IEEE-Style Technical Paper",
            [
                "Title: Scan-Based Optimization Strategies for Physics-Informed Phase Retrieval",
                "Author: Ning Wang",
                "Affiliation: University at Albany",
                "",
                "Abstract",
                "This paper analyzes scan-based variants of a physics-informed phase retrieval model.",
                "The study compares baseline (+dz, fixed dz), +dz scan (scanP), and -dz scan (scanN).",
                "Model selection uses minimum training loss; final ranking uses full ground-truth phase metrics.",
                f"Best result is {VMAP.get(top['version'], top['version'])} at dz={float(top['dz_scale']):.2f},",
                f"achieving {improve:.2f}% RMSE improvement over baseline.",
                "",
                "Index Terms: phase retrieval, physics-informed learning, defocus distance, model selection,",
                "ground-truth evaluation, dual-plane consistency",
            ],
            subtitle=f"Generated: {now}",
        )

        text_page(
            pdf,
            "I. INTRODUCTION",
            [
                "Phase retrieval quality is highly sensitive to the assumed propagation distance dz and to",
                "which physical planes are included in the loss. Prior runs indicated that minimizing training",
                "loss alone can produce very different final ground-truth RMSE values across dz.",
                "",
                "This study targets two questions:",
                "(1) Which scan variant yields the most reliable full-ground-truth reconstruction quality?",
                "(2) How strongly does the selected dz influence final performance under each variant?",
                "",
                "To isolate these effects, architecture and optimizer policy are kept unchanged from baseline,",
                "while only loss polarity (+dz / -dz / both) and dz selection are varied.",
            ],
        )

        text_page(
            pdf,
            "II. METHODS",
            [
                "A. Baseline and Scan Variants",
                "V0 baseline: +dz-only loss, fixed dz_scale=1.0.",
                f"V1 scanP: +dz-only loss, dz scanned over {dz_values_text}.",
                f"V2 scanN: -dz-only loss, same dz grid {dz_values_text}.",
                "",
                "B. Objective Forms (conceptual)",
                "L_plus = || I_hat(+dz) - I_meas(+dz) ||_2^2",
                "L_minus = || I_hat(-dz) - I_meas(-dz) ||_2^2",
                "",
                "C. Selection and Evaluation",
                "Checkpoint policy: select epoch with minimum training loss.",
                "Final evaluation: full PHASE.csv ground truth (RMSE/SSIM) + full-field physics RMSE.",
                "Each configuration uses 3 seeds (42,43,44).",
            ],
        )
        text_page(
            pdf,
            "II-A. Detailed Changes vs Baseline",
            [
                "Baseline V0: original +dz-only objective at fixed dz_scale=1.0.",
                "",
                "V1 (scanP): keeps +dz objective but scans dz and chooses best dz by final full-GT RMSE.",
                "Compared with V0: objective is same; dz is tuned.",
                "",
                "V2 (scanN): switches to -dz-only objective (UndZ target) and scans dz.",
                "Compared with V0: objective polarity changes and dz is tuned.",
                "",
                "This IEEE-style report intentionally excludes scan2 branches and focuses on V0-V2 only.",
            ],
        )

        rank_tbl = best_rows_by_version(rank)
        table_page(
            pdf,
            "III. PRIMARY RESULTS: OVERALL RANKING",
            rank_tbl,
            col_legend=[
                "rmse: full-ground-truth phase RMSE (lower is better)",
                "rmse_sd: across-seed standard deviation",
                "ssim: full-ground-truth structural similarity",
                "Lmin: selected minimum training loss",
                "ep*: selected epoch mean",
            ],
            row_legend=[f"{k}: {v}" for k, v in VLEGEND.items()],
        )

        fig_rmse_curves(pdf, curves, rank)
        same_tbl = same_dz.rename(
            columns={
                "dz_scale": "dz",
                "baseline_scanP_rmse": "V0/V1_rmse",
                "scanN_rmse": "V2_rmse",
            }
        )[["dz", "V0/V1_rmse", "V2_rmse"]].copy()
        same_tbl["winner"] = same_tbl[["V0/V1_rmse", "V2_rmse"]].idxmin(axis=1)

        table_page(
            pdf,
            "IV. SAME-DZ WINNER ANALYSIS",
            same_tbl,
            col_legend=[
                "Each row compares all methods at identical dz.",
                "winner identifies local best RMSE at that dz.",
            ],
        )

        fig_seed_box(pdf, seed_best)
        table_page(
            pdf,
            "V. EFFECT SIZE VERSUS BASELINE (SEED-LEVEL)",
            efx,
            col_legend=[
                "delta_vs_V0: absolute RMSE improvement over baseline",
                "rel_gain_%: relative improvement over baseline (%)",
                "95CI: approximate 95% confidence interval (normal approx, n=3)",
            ],
            row_legend=[f"{k}: {v}" for k, v in VLEGEND.items() if k != "V0"],
        )

        fig_loss_rmse_scatter(pdf, scanp_runs, scann_runs)
        table_page(
            pdf,
            "VI. LOSS-TO-GROUND-TRUTH CONSISTENCY",
            cors,
            col_legend=[
                "corr(loss,rmse): Pearson correlation between best training loss and full-GT RMSE.",
                "Weak/negative correlation indicates loss is not a reliable proxy for final GT quality.",
            ],
        )

        text_page(
            pdf,
            "VII. DISCUSSION",
            [
                "1) dz is a first-order control variable.",
                "The RMSE-dz curves are non-monotonic and method-dependent. Small dz changes can move the model",
                "between poor and strong reconstruction regimes.",
                "",
                "3) Training-loss minimum is necessary but not sufficient for best full-GT quality.",
                "Correlation analysis shows that lower selected loss does not consistently imply lower GT RMSE.",
                "Therefore, dz scanning plus GT-based selection is justified when GT is available offline.",
                "",
                "4) Statistical caution.",
                "Only 3 seeds were used; the direction of gain is clear, but tight inferential claims require",
                "more seeds and ideally multiple objects/scenes.",
            ],
        )

        text_page(
            pdf,
            "VIII. CONCLUSION",
            [
                f"Best-performing version: {VMAP.get(top['version'], top['version'])} ({VLEGEND[VMAP.get(top['version'], top['version'])]}),",
                f"selected dz={float(top['dz_scale']):.2f}, phase RMSE={float(top['phase_rmse_full_mean']):.6f}.",
                f"Compared with baseline V0 (RMSE={float(base['phase_rmse_full_mean']):.6f}), improvement={improve:.2f}%.",
                "",
                "Actionable recommendation:",
                "- Keep dz as a tuned hyperparameter, not a fixed constant.",
                "- Compare +dz and -dz objectives and choose by full-GT RMSE.",
                "- For production confidence, run the same protocol with larger seed count and additional samples.",
                "",
                "This report excludes dual-plane scan2 and includes only V0-V2 scans.",
            ],
        )

    print(f"Generated: {OUTPDF}")


if __name__ == "__main__":
    main()
