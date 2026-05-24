#!/usr/bin/env python3
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = os.path.abspath(os.environ.get("ZERO_CNN_ROOT", os.path.join(os.path.dirname(__file__), "..")))
OUTDIR = os.path.join(ROOT, "comparison", "final_report")
os.makedirs(OUTDIR, exist_ok=True)

BEST_CSV = os.path.join(ROOT, "comparison", "scan_compare_all", "all_versions_best_comparison_with_scan2.csv")
RANK_CSV = os.path.join(ROOT, "comparison", "scan_compare_all", "all_versions_best_ranking_with_scan2.csv")
SAME_DZ_CSV = os.path.join(ROOT, "comparison", "scan_compare_all", "all_versions_same_dz_rmse_with_scan2.csv")
SCAN2_CSV = os.path.join(ROOT, "comparison", "scan2", "scan2_metrics_summary.csv")
SCANP_CSV = os.path.join(ROOT, "comparison", "scanP", "scanP_metrics_summary.csv")
SCANN_CSV = os.path.join(ROOT, "comparison", "scanN", "scanN_metrics_summary.csv")

FIG_SCAN2 = os.path.join(ROOT, "comparison", "scan2", "scan2_comparison_figure.png")
FIG_SCANP = os.path.join(ROOT, "comparison", "scanP", "scanP_comparison_figure.png")
FIG_SCANN = os.path.join(ROOT, "comparison", "scanN", "scanN_comparison_figure.png")

OUTPDF = os.path.join(OUTDIR, "Ning_Wang_Scan_Only_Paper.pdf")
COMMON_SHORT = {
    "rank": "rk",
    "version": "ver",
    "method": "mthd",
    "mode": "mode",
    "dz_scale": "dz_s",
    "phase_rmse_full_mean": "rmse",
    "phase_rmse_full_std": "rmse_sd",
    "phase_ssim_full_mean": "ssim",
    "physics_rmse_plus_full_mean": "phys+",
    "physics_rmse_minus_full_mean": "phys-",
    "best_train_loss_mean": "Lmin",
    "selected_epoch_mean": "ep*",
    "configured_epochs_mean": "cfg_ep",
    "observed_epochs_mean": "obs_ep",
}


def fmt_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: f"{x:.5f}" if pd.notna(x) else "nan")
    return out


def add_text_page(pdf, title, lines, subtitle=None):
    fig = plt.figure(figsize=(11.69, 8.27))
    plt.axis("off")
    plt.text(0.04, 0.95, title, fontsize=20, fontweight="bold", va="top")
    if subtitle:
        plt.text(0.04, 0.90, subtitle, fontsize=12, va="top")
        y = 0.85
    else:
        y = 0.90
    for line in lines:
        plt.text(0.05, y, line, fontsize=11, va="top")
        y -= 0.036
        if y < 0.04:
            break
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_table_page(pdf, title, df, short_names=None, legend_lines=None, row_legend_lines=None):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", loc="left", pad=10, y=0.98)
    d = fmt_df(df.copy())
    d = d.rename(columns={k: v for k, v in COMMON_SHORT.items() if k in d.columns})
    if short_names:
        d = d.rename(columns=short_names)
    ncols = max(1, len(d.columns))
    col_w = min(0.96 / ncols, 0.24)
    table_bottom = 0.20 if (legend_lines or row_legend_lines) else 0.08
    table_height = 0.68 if (legend_lines or row_legend_lines) else 0.82
    table = ax.table(
        cellText=d.values,
        colLabels=d.columns,
        bbox=[0.00, table_bottom, 1.00, table_height],
        cellLoc="center",
        colLoc="center",
        colWidths=[col_w] * ncols,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#666666")
        if r == 0:
            cell.set_facecolor("#DDEBF7")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F7F7F7")

    if legend_lines:
        ax.text(0.02, 0.16, "Column Legend:", transform=ax.transAxes, fontsize=9, fontweight="bold")
        for i, line in enumerate(legend_lines[:8]):
            ax.text(0.02, 0.13 - 0.03 * i, line, transform=ax.transAxes, fontsize=8.2)
    if row_legend_lines:
        ax.text(0.52, 0.16, "Row Legend:", transform=ax.transAxes, fontsize=9, fontweight="bold")
        for i, line in enumerate(row_legend_lines[:8]):
            ax.text(0.52, 0.13 - 0.03 * i, line, transform=ax.transAxes, fontsize=8.2)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf, title, img_path):
    fig = plt.figure(figsize=(11.69, 8.27))
    title_ax = fig.add_axes([0.03, 0.90, 0.94, 0.08])
    title_ax.axis("off")
    title_ax.text(0.0, 1.0, title, fontsize=16, fontweight="bold", va="top")
    img_ax = fig.add_axes([0.03, 0.05, 0.94, 0.83])
    img_ax.axis("off")
    if os.path.exists(img_path):
        img = plt.imread(img_path)
        img_ax.imshow(img)
    else:
        img_ax.text(0.01, 0.5, f"Image not found: {img_path}", fontsize=12)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_rank_plot(pdf, rank_df):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    xs = np.arange(len(rank_df))
    ys = rank_df["phase_rmse_full_mean"].astype(float).to_numpy()
    labels = rank_df["version"].tolist()
    ax.bar(xs, ys, color="#1f77b4")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Phase RMSE (full GT)")
    ax.set_title("Overall Ranking by Full Ground-Truth RMSE", fontsize=16, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for i, y in enumerate(ys):
        ax.text(i, y, f"{y:.5f}", ha="center", va="bottom", fontsize=9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def split_cols(df, max_cols=8):
    cols = list(df.columns)
    if len(cols) <= max_cols:
        return [df]
    return [df[cols[i:i + max_cols]].copy() for i in range(0, len(cols), max_cols)]


def _fmt_dz_list(values):
    vals = sorted({float(v) for v in values if pd.notna(v)})
    return "{" + ", ".join(f"{v:g}" for v in vals) + "}"


def main():
    best = pd.read_csv(BEST_CSV)
    rank = pd.read_csv(RANK_CSV)
    same = pd.read_csv(SAME_DZ_CSV)
    scan2 = pd.read_csv(SCAN2_CSV)
    scanp = pd.read_csv(SCANP_CSV)
    scann = pd.read_csv(SCANN_CSV)
    dz_values_text = _fmt_dz_list(scanp["dz_scale"].tolist() + scann["dz_scale"].tolist() + scan2["dz_scale"].tolist())

    vmap = {
        "baseline_default": "V0",
        "scanP_best": "V1",
        "scanN_best": "V2",
        "scan2_plus_best": "V3",
        "scan2_dual_best": "V4",
    }
    version_legend = [
        "V0 = baseline default (+dz only, dz=1.0)",
        "V1 = scanP best (+dz only, best dz from scan)",
        "V2 = scanN best (-dz only, best dz from scan)",
        "V3 = scan2-plus best (scan2 +dz branch, best dz)",
        "V4 = scan2-dual best (scan2 +dz/-dz branch, best dz)",
    ]

    rank_v = rank.copy()
    best_v = best.copy()
    rank_v["version"] = rank_v["version"].map(lambda x: vmap.get(x, x))
    best_v["version"] = best_v["version"].map(lambda x: vmap.get(x, x))
    if "method_label" in rank_v.columns:
        rank_v = rank_v.drop(columns=["method_label"])
    if "method_label" in best_v.columns:
        best_v = best_v.drop(columns=["method_label"])

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top = rank.iloc[0]
    baseline_rmse = float(rank.loc[rank["version"] == "baseline_default", "phase_rmse_full_mean"].iloc[0])
    best_rmse = float(top["phase_rmse_full_mean"])
    gain = (baseline_rmse - best_rmse) / baseline_rmse * 100.0

    with PdfPages(OUTPDF) as pdf:
        add_text_page(
            pdf,
            "Scan-Based Physics-Informed Phase Retrieval: A Comparative Study",
            [
                "Author: Ning Wang",
                "Affiliation: University at Albany",
                "",
                "Abstract",
                "This paper compares scan-based training variants for physics-informed phase retrieval.",
                "The baseline (V0), +dz scan (V1), -dz scan (V2), and scan2 branches (V3, V4) are",
                "evaluated using full ground-truth metrics after model selection by minimum training loss.",
                f"Best observed model: {vmap.get(top['version'], top['version'])} at dz_scale={float(top['dz_scale']):.2f}.",
                f"Phase RMSE improved from {baseline_rmse:.6f} (V0) to {best_rmse:.6f} ({gain:.2f}% gain).",
                "",
                "Keywords: phase retrieval, physics-informed learning, dz scan, model selection, RMSE",
            ],
            subtitle=f"Generated: {now}",
        )

        add_text_page(
            pdf,
            "1. Introduction",
            [
                "The objective is to recover object phase from defocused intensity measurements.",
                "This work studies whether dz selection and loss polarity (+dz/-dz) materially change final accuracy.",
                "",
                "Research questions:",
                "1) How sensitive is final phase quality to dz?",
                "2) Is +dz or -dz loss more effective under the same architecture/training budget?",
                "3) Does dual-plane (+dz and -dz) optimization outperform single-polarity training?",
                "",
                "Scope note:",
                "This report is scan-only and excludes standalone Method1-Method6 comparison modules.",
            ],
        )

        add_text_page(
            pdf,
            "2. Methodology",
            [
                "Data and target:",
                "- Input priors and measurements are fixed to the project dataset.",
                "- Final evaluation uses full PHASE.csv as ground truth.",
                "",
                "Variants:",
                "- V0: baseline, +dz only, dz=1.0.",
                f"- V1: scanP, +dz only, dz in {dz_values_text}.",
                f"- V2: scanN, -dz only, same dz grid: {dz_values_text}.",
                "- V3: scan2 plus branch, +dz objective inside scan2 framework.",
                "- V4: scan2 dual branch, +dz and -dz jointly in loss.",
                "",
                "Selection and metrics:",
                "- Model checkpoint selection: minimum training loss.",
                "- Final ranking: phase RMSE vs full ground truth (lower is better).",
                "- Additional metrics: SSIM, physics RMSE (+dz and -dz planes), selected epoch.",
            ],
        )
        add_text_page(
            pdf,
            "2.1 Method Details vs Baseline (V0)",
            [
                "Reference baseline V0: +dz-only objective at fixed dz_scale=1.0.",
                "",
                "V1 (scanP): same +dz objective as baseline, but dz is scanned and best dz is selected.",
                "Compared with V0: objective unchanged; dz becomes tuned.",
                "",
                "V2 (scanN): uses -dz-only objective with UndZ target and dz scan.",
                "Compared with V0: polarity changes (+dz -> -dz) and dz is tuned.",
                "",
                "V3 (scan2-plus): +dz branch inside scan2 pipeline, with dz scan.",
                "Compared with V0: same polarity but scan2 training/evaluation path and tuned dz.",
                "",
                "V4 (scan2-dual): joint +dz/-dz objective with dz scan.",
                "Compared with V0: adds dual-plane constraint and tuned dz.",
            ],
        )

        short_rank = {
            "rank": "rk",
            "version": "ver",
            "dz_scale": "dz",
            "phase_rmse_full_mean": "rmse",
            "phase_rmse_full_std": "rmse_sd",
            "phase_ssim_full_mean": "ssim",
            "physics_rmse_plus_full_mean": "phys+",
            "physics_rmse_minus_full_mean": "phys-",
            "best_train_loss_mean": "Lmin",
            "selected_epoch_mean": "ep*",
        }
        rank_legend = [
            "rk: rank by rmse (1=best)",
            "ver: version code",
            "dz: selected dz scale",
            "rmse/rmse_sd: full-ground-truth RMSE mean/std",
            "ssim: full-ground-truth SSIM",
            "phys+/phys-: physics RMSE at +dz/-dz",
            "Lmin/ep*: min training loss and selected epoch mean",
        ]
        add_table_page(
            pdf,
            "3. Main Ranking (Scan-Only Study)",
            rank_v,
            short_names=short_rank,
            legend_lines=rank_legend,
            row_legend_lines=version_legend,
        )
        add_rank_plot(pdf, rank_v)

        short_same = {
            "dz_scale": "dz",
            "baseline_scanP_rmse": "V0/V1_rmse",
            "scanN_rmse": "V2_rmse",
            "scan2_plus_rmse": "V3_rmse",
            "scan2_dual_rmse": "V4_rmse",
            "winner": "winner",
        }
        same_legend = [
            "dz: tested dz scale",
            "V0/V1_rmse: baseline/scanP RMSE at this dz",
            "V2_rmse: scanN RMSE",
            "V3_rmse: scan2 plus-branch RMSE",
            "V4_rmse: scan2 dual-branch RMSE",
            "winner: lowest RMSE at this dz",
        ]
        add_table_page(pdf, "4. Same-dz Cross-Method Comparison", same, short_names=short_same, legend_lines=same_legend)

        add_table_page(
            pdf,
            "5. Best Configuration per Version",
            best_v,
            short_names=short_rank,
            legend_lines=rank_legend,
            row_legend_lines=version_legend,
        )

        short_scan = {
            "method": "method",
            "mode": "mode",
            "dz_scale": "dz",
            "n": "n",
            "phase_rmse_full_mean": "rmse",
            "phase_rmse_full_std": "rmse_sd",
            "phase_ssim_full_mean": "ssim",
            "physics_rmse_plus_full_mean": "phys+",
            "physics_rmse_minus_full_mean": "phys-",
            "best_train_loss_mean": "Lmin",
            "selected_epoch_mean": "ep*",
        }
        scan_legend = [
            "dz: dz scale, n: number of seeds",
            "rmse/rmse_sd/ssim: final full-GT quality",
            "phys+/phys-: full-field physics consistency",
            "Lmin/ep*: checkpoint selected by min loss",
        ]
        for i, part in enumerate(split_cols(scan2), 1):
            add_table_page(pdf, f"6.{i} scan2 Summary", part, short_names=short_scan, legend_lines=scan_legend)
        for i, part in enumerate(split_cols(scanp), 1):
            add_table_page(pdf, f"7.{i} scanP Summary", part, short_names=short_scan, legend_lines=scan_legend)
        for i, part in enumerate(split_cols(scann), 1):
            add_table_page(pdf, f"8.{i} scanN Summary", part, short_names=short_scan, legend_lines=scan_legend)

        add_image_page(pdf, "9. scan2 Result Figure", FIG_SCAN2)
        add_image_page(pdf, "10. scanP Result Figure", FIG_SCANP)
        add_image_page(pdf, "11. scanN Result Figure", FIG_SCANN)

        add_text_page(
            pdf,
            "12. Discussion and Conclusion",
            [
                "Key findings:",
                f"- Best overall variant is {vmap.get(top['version'], top['version'])} (dz={float(top['dz_scale']):.2f}).",
                f"- Relative to V0 baseline, full-GT RMSE improved by {gain:.2f}%.",
                "- dz selection is a dominant factor; default dz is not always near-optimal.",
                "- Dual-plane scan2 branch (V4) gave the best result in this run.",
                "",
                "Practical recommendation:",
                "- Use V4 as primary method and keep dz as a tunable hyperparameter.",
                "- Re-run with additional seeds and/or multiple objects to improve confidence.",
                "",
                "Reproducibility:",
                "- This report is generated directly from CSV outputs under /comparison/scan*/",
                "- Model selection policy in this report: minimum training loss only.",
            ],
        )

    print(f"Generated PDF: {OUTPDF}")


if __name__ == "__main__":
    main()
