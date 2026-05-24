#!/usr/bin/env python3
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
SCAN2_PER_RUN_CSV = os.path.join(ROOT, "comparison", "scan2", "scan2_per_run_metrics.csv")
SCANP_PER_RUN_CSV = os.path.join(ROOT, "comparison", "scanP", "scanP_per_run_metrics.csv")
SCANN_PER_RUN_CSV = os.path.join(ROOT, "comparison", "scanN", "scanN_per_run_metrics.csv")

FIG_SCAN2 = os.path.join(ROOT, "comparison", "scan2", "scan2_comparison_figure.png")
FIG_SCANP = os.path.join(ROOT, "comparison", "scanP", "scanP_comparison_figure.png")
FIG_SCANN = os.path.join(ROOT, "comparison", "scanN", "scanN_comparison_figure.png")

OUTPDF = os.path.join(OUTDIR, "Ning_Wang_Complete_Comparison_Report.pdf")
COMMON_SHORT = {
    "rank": "rk",
    "version": "ver",
    "method": "mthd",
    "mode": "mode",
    "dz_scale": "dz_s",
    "abs_dz_um": "|dz|(um)",
    "phase_rmse_full_mean": "rmse",
    "phase_rmse_full_std": "rmse_sd",
    "phase_ssim_full_mean": "ssim",
    "physics_rmse_plus_full_mean": "phys+",
    "physics_rmse_minus_full_mean": "phys-",
    "physics_rmse_full_mean": "phys+",
    "physics_rmse_full_std": "phys+_sd",
    "best_train_loss_mean": "Lmin",
    "selected_epoch_mean": "ep*",
    "configured_epochs_mean": "cfg_ep",
    "observed_epochs_mean": "obs_ep",
    "baseline_scanP_rmse": "baseP_rmse",
    "scanN_rmse": "scanN_rmse",
    "scan2_dual_rmse": "scan2+-_rmse",
}


def _fmt_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: f"{x:.5f}" if pd.notna(x) else "nan")
    return out


def infer_default_dz():
    for p in [SCANP_PER_RUN_CSV, SCANN_PER_RUN_CSV, SCAN2_PER_RUN_CSV]:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if "dz_scale" not in df.columns or "dz_used" not in df.columns:
            continue
        sub = df.copy()
        sub["err"] = (sub["dz_scale"].astype(float) - 1.0).abs()
        if len(sub) == 0:
            continue
        row = sub.sort_values("err").iloc[0]
        dz_scale = float(row["dz_scale"])
        dz_used = float(row["dz_used"])
        if dz_scale != 0:
            return abs(dz_used / dz_scale)
    # fallback to notebook default: Z=12.5 um -> dz=12.5e-6 m
    return 12.5e-6


def add_abs_dz_cols(df, default_dz_m):
    out = df.copy()
    if "dz_scale" in out.columns:
        abs_um = out["dz_scale"].astype(float).abs() * float(default_dz_m) * 1e6
        out["abs_dz_um"] = abs_um
    return out


def add_text_page(pdf, title, lines, fontsize=11):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    plt.axis("off")
    plt.text(0.03, 0.95, title, fontsize=20, fontweight="bold", va="top")
    y = 0.90
    step = 0.04
    for line in lines:
        if y < 0.05:
            break
        plt.text(0.04, y, line, fontsize=fontsize, va="top")
        y -= step
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _split_table(df, max_cols=8):
    cols = list(df.columns)
    if len(cols) <= max_cols:
        return [df]
    chunks = []
    for i in range(0, len(cols), max_cols):
        chunks.append(df[cols[i:i + max_cols]].copy())
    return chunks


def add_table_page(
    pdf,
    title,
    df,
    col_width_scale=1.0,
    font_size=9,
    short_names=None,
    legend_lines=None,
    row_legend_lines=None,
):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=17, fontweight="bold", loc="left", pad=10, y=0.98)

    dshow = _fmt_df(df.copy())
    dshow = dshow.rename(columns={k: v for k, v in COMMON_SHORT.items() if k in dshow.columns})
    if short_names:
        dshow = dshow.rename(columns=short_names)
    ncols = len(dshow.columns)
    col_width = min(0.98 / max(ncols, 1) * col_width_scale, 0.25)
    col_widths = [col_width] * ncols

    table_bottom = 0.20 if (legend_lines or row_legend_lines) else 0.08
    table_height = 0.68 if (legend_lines or row_legend_lines) else 0.82
    table = ax.table(
        cellText=dshow.values,
        colLabels=dshow.columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0.00, table_bottom, 1.00, table_height],
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.35)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#555555")
        if r == 0:
            cell.set_facecolor("#DDEBF7")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F7F7F7")

    if legend_lines:
        y0 = 0.08
        ax.text(
            0.02,
            y0 + 0.05,
            "Column Name Legend:",
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            va="top",
        )
        for i, line in enumerate(legend_lines[:8]):
            ax.text(0.02, y0 - 0.03 * i, line, transform=ax.transAxes, fontsize=8.2, va="top")

    if row_legend_lines:
        y1 = 0.08
        ax.text(
            0.52,
            y1 + 0.05,
            "Row Name Legend:",
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            va="top",
        )
        for i, line in enumerate(row_legend_lines[:8]):
            ax.text(0.52, y1 - 0.03 * i, line, transform=ax.transAxes, fontsize=8.2, va="top")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf, title, img_path):
    fig = plt.figure(figsize=(11.69, 8.27))
    title_ax = fig.add_axes([0.03, 0.90, 0.94, 0.08])
    title_ax.axis("off")
    title_ax.text(0.0, 1.0, title, fontsize=17, fontweight="bold", va="top")
    img_ax = fig.add_axes([0.03, 0.05, 0.94, 0.83])
    img_ax.axis("off")
    if os.path.exists(img_path):
        img = plt.imread(img_path)
        img_ax.imshow(img)
    else:
        img_ax.text(0.01, 0.5, f"Image not found: {img_path}", fontsize=12)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_bar_page(pdf, title, df_rank):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    names = df_rank["version"].tolist()
    vals = df_rank["phase_rmse_full_mean"].astype(float).to_numpy()
    ax.bar(np.arange(len(names)), vals, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd", "#d62728"][:len(names)])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("phase_rmse_full_mean (lower is better)")
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.5f}", ha="center", va="bottom", fontsize=9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_loss_vs_gt_table(scanp, scann, scan2):
    rows = []
    scan2_dual = scan2[scan2["method"] == "dual_plane_pm"].copy()

    for name, df in [
        ("V1(scanP)", scanp),
        ("V2(scanN)", scann),
        ("V3(scan2_dual)", scan2_dual),
    ]:
        corr = float(np.corrcoef(df["best_train_loss_mean"], df["phase_rmse_full_mean"])[0, 1])
        r_loss = df.loc[df["best_train_loss_mean"].idxmin()]
        r_rmse = df.loc[df["phase_rmse_full_mean"].idxmin()]
        rows.append(
            {
                "ver": name,
                "corr(loss,rmse)": corr,
                "dz@minL": float(r_loss["dz_scale"]),
                "rmse@minL": float(r_loss["phase_rmse_full_mean"]),
                "Lmin": float(r_loss["best_train_loss_mean"]),
                "dz@minRMSE": float(r_rmse["dz_scale"]),
                "minRMSE": float(r_rmse["phase_rmse_full_mean"]),
                "L@minRMSE": float(r_rmse["best_train_loss_mean"]),
            }
        )
    return pd.DataFrame(rows)


def _fmt_dz_list(values):
    vals = sorted({float(v) for v in values if pd.notna(v)})
    return "[" + ", ".join(f"{v:g}" for v in vals) + "]"


def main():
    best = pd.read_csv(BEST_CSV)
    rank = pd.read_csv(RANK_CSV)
    same = pd.read_csv(SAME_DZ_CSV)
    scan2 = pd.read_csv(SCAN2_CSV)
    scanp = pd.read_csv(SCANP_CSV)
    scann = pd.read_csv(SCANN_CSV)
    default_dz_m = infer_default_dz()
    dz_list_text = _fmt_dz_list(scanp["dz_scale"].tolist() + scann["dz_scale"].tolist() + scan2["dz_scale"].tolist())

    # Keep scan2 dual-plane branch, exclude scan2 plus-only branch.
    best = best[best["version"] != "scan2_plus_best"].copy()
    rank = rank[rank["version"] != "scan2_plus_best"].copy()
    scan2 = scan2[scan2["method"] == "dual_plane_pm"].copy()

    base = float(rank.loc[rank["version"] == "baseline_default", "phase_rmse_full_mean"].iloc[0])
    improvements = []
    for _, r in rank.iterrows():
        if r["version"] == "baseline_default":
            continue
        imp = (base - float(r["phase_rmse_full_mean"])) / base * 100.0 if base != 0 else np.nan
        improvements.append((r["version"], imp))

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    version_map = {
        "baseline_default": "V0",
        "scanP_best": "V1",
        "scanN_best": "V2",
        "scan2_dual_best": "V3",
    }
    version_legend = [
        "V0: baseline_default (+dz original, default dz=1.0)",
        "V1: scanP_best (+dz original, best dz from scan)",
        "V2: scanN_best (-dz only, best dz from scan)",
        "V3: scan2_dual_best (scan2 dual_plane_pm branch, best dz)",
    ]

    rank_short = rank.copy()
    best_short = best.copy()
    same_short = same.copy()
    rank_short["version"] = rank_short["version"].map(lambda x: version_map.get(x, x))
    best_short["version"] = best_short["version"].map(lambda x: version_map.get(x, x))
    if "method_label" in rank_short.columns:
        rank_short = rank_short.drop(columns=["method_label"])
    if "method_label" in best_short.columns:
        best_short = best_short.drop(columns=["method_label"])
    if "winner" in same_short.columns:
        winner_map = {
            "baseline_scanP_rmse": "V0/V1",
            "scanN_rmse": "V2",
            "scan2_dual_rmse": "V3",
        }
        same_short["winner"] = same_short["winner"].map(lambda x: winner_map.get(x, x))
    # Remove scan2-plus column from same-dz table and recompute winner.
    if "scan2_plus_rmse" in same_short.columns:
        same_short = same_short.drop(columns=["scan2_plus_rmse"])
    if set(["baseline_scanP_rmse", "scanN_rmse", "scan2_dual_rmse"]).issubset(set(same_short.columns)):
        num_cols = ["baseline_scanP_rmse", "scanN_rmse", "scan2_dual_rmse"]
        w = same_short[num_cols].idxmin(axis=1)
        if "winner" in same_short.columns:
            same_short["winner"] = w.map(lambda x: winner_map.get(x, x))
        else:
            same_short["winner"] = w.map(lambda x: winner_map.get(x, x))

    rank_short = add_abs_dz_cols(rank_short, default_dz_m)
    best_short = add_abs_dz_cols(best_short, default_dz_m)
    same_short = add_abs_dz_cols(same_short, default_dz_m)
    scan2 = add_abs_dz_cols(scan2, default_dz_m)
    scanp = add_abs_dz_cols(scanp, default_dz_m)
    scann = add_abs_dz_cols(scann, default_dz_m)

    with PdfPages(OUTPDF) as pdf:
        add_text_page(
            pdf,
            "Complete Analysis and Comparison Report",
            [
                "Author: Ning Wang (with Codex AI help)",
                f"Generated: {now}",
                "",
                "Project scope:",
                "1. Explain original method (theory, method, implementation).",
                "2. Explain comparison design and implementation.",
                "3. Analyze full experimental results.",
                "4. Provide final experimental comparison outcomes.",
                "",
                "Compared versions:",
                "- baseline_default (original +dz loss, dz_scale=1.0)",
                "- scanP_best (+dz-only scan over dz)",
                "- scanN_best (-dz-only scan over dz)",
                "- scan2_dual_best (scan2 branch using +dz and -dz jointly)",
            ],
        )

        add_text_page(
            pdf,
            "1) Original Code: Basic Idea, Theory, and Implementation",
            [
                "Physical inverse problem:",
                "- Input: TIE phase prior and measured intensity images at defocus planes.",
                "- Goal: estimate refined phase so forward physics matches measurements.",
                "",
                "Forward model:",
                "- Angular-spectrum propagation with NA pupil filtering.",
                "- Complex field U = sqrt(I0) * exp(i*phase), propagated by transfer function H(fx, fy, z).",
                "",
                "Network method:",
                "- U-Net style encoder-decoder predicts phase correction Dphase.",
                "- Final phase = ph0 + Dphase (residual learning over TIE prior).",
                "",
                "Original training loss:",
                "- L = MSE(I_sim(+dz), I_meas(+dz))",
                "- Optimizer: Adam; LR scheduler: ReduceLROnPlateau; fixed max epochs.",
                "",
                "Key property:",
                "- Original baseline uses +dz data in loss (not -dz).",
                "- Final quality is evaluated against full PHASE.csv in this study.",
            ],
        )

        add_text_page(
            pdf,
            "2) Comparison Method Design and Implementation",
            [
                "Design principles:",
                "- Keep architecture and core runtime from original notebook.",
                "- Compare loss designs and dz settings under same training budget/seeds.",
                "- Model selection is by minimum training loss only (as requested).",
                "- Final ranking uses full ground-truth phase metrics (RMSE/SSIM).",
                "",
                "Implemented variants:",
                f"- scanP: +dz-only objective, dz scanned over {dz_list_text}x default.",
                f"- scanN: -dz-only objective (target UndZ), same dz scan: {dz_list_text}x default.",
                "- scan2_dual: +dz/-dz joint objective in the scan2 pipeline.",
                f"- Default dz inferred from run outputs: {default_dz_m*1e6:.4f} um.",
                "",
                "Output metrics:",
                "- phase_rmse_full_mean (primary)",
                "- phase_ssim_full_mean",
                "- physics_rmse_plus_full_mean and physics_rmse_minus_full_mean",
                "- best_train_loss_mean and selected_epoch_mean.",
            ],
        )
        add_text_page(
            pdf,
            "2.1) Detailed Method Changes vs Original",
            [
                "Original reference: V0 (baseline_default) uses +dz-only loss at fixed dz_scale=1.0.",
                "",
                "V1 (scanP_best): keeps original +dz objective but scans dz and selects best by final full-GT RMSE.",
                "Difference from original: dz tuning instead of fixed dz.",
                "",
                "V2 (scanN_best): replaces +dz objective with -dz-only objective (UndZ target), scans dz.",
                "Difference from original: opposite defocus polarity supervision plus dz tuning.",
                "",
                "V3 (scan2_dual_best): jointly optimizes +dz and -dz objectives in one loss, scans dz.",
                "Difference from original: dual-plane constraints and dz tuning together.",
                "",
                "Selection note: checkpoints still come from minimum training loss; final ranking is by full-GT RMSE.",
            ],
        )

        short_rank = {
            "rank": "rk",
            "version": "ver",
            "dz_scale": "dz_s",
            "phase_rmse_full_mean": "rmse",
            "phase_rmse_full_std": "rmse_sd",
            "phase_ssim_full_mean": "ssim",
            "physics_rmse_plus_full_mean": "phys+",
            "physics_rmse_minus_full_mean": "phys-",
            "best_train_loss_mean": "Lmin",
            "selected_epoch_mean": "ep*",
            "abs_dz_um": "|dz|(um)",
        }
        legend_rank = [
            "rk: ranking index (1 is best by rmse)",
            "ver: version code",
            "dz_s: dz scale factor relative to default dz",
            "rmse/rmse_sd: full-phase RMSE mean/std vs PHASE.csv",
            "ssim: full-phase SSIM mean vs PHASE.csv",
            "phys+/phys-: full-field physics RMSE at +dz / -dz",
            "Lmin/ep*: min training loss and selected epoch mean",
            "|dz|(um): absolute defocus distance in micrometers",
        ]
        add_table_page(
            pdf,
            "3) Final Ranking (GT Full)",
            rank_short,
            short_names=short_rank,
            legend_lines=legend_rank,
            row_legend_lines=version_legend,
        )
        add_bar_page(pdf, "4) RMSE Ranking Visualization", rank_short)
        short_same = {
            "dz_scale": "dz_s",
            "baseline_scanP_rmse": "baseP_rmse",
            "scanN_rmse": "scanN_rmse",
            "scan2_dual_rmse": "scan2+-_rmse",
            "abs_dz_um": "|dz|(um)",
            "winner": "winner",
        }
        legend_same = [
            "dz_s: dz scale factor",
            "baseP_rmse: baseline/scanP RMSE at same dz",
            "scanN_rmse: scanN RMSE at same dz",
            "scan2+-_rmse: scan2 dual_plane_pm branch RMSE",
            "|dz|(um): absolute defocus distance in micrometers",
            "winner: lowest RMSE among methods at that dz",
        ]
        add_table_page(
            pdf,
            "5) Same-dz RMSE",
            same_short,
            short_names=short_same,
            legend_lines=legend_same + ["", "winner legend: V0/V1=baseline/scanP, V2=scanN, V3=scan2_dual"],
        )

        # Best rows only for concise comparison
        add_table_page(
            pdf,
            "6) Best Per Version",
            best_short,
            short_names=short_rank,
            legend_lines=legend_rank,
            row_legend_lines=version_legend,
        )

        loss_gt = build_loss_vs_gt_table(scanp, scann, scan2)
        short_lg = {
            "ver": "ver",
            "corr(loss,rmse)": "corr",
            "dz@minL": "dz@Lmin",
            "rmse@minL": "rmse@Lmin",
            "Lmin": "Lmin",
            "dz@minRMSE": "dz@Rmin",
            "minRMSE": "Rmin",
            "L@minRMSE": "L@Rmin",
        }
        legend_lg = [
            "corr: Pearson correlation between loss and RMSE across dz",
            "dz@Lmin/rmse@Lmin: dz and RMSE where training loss is minimum",
            "dz@Rmin/Rmin: dz and RMSE where RMSE is minimum",
            "L@Rmin: training loss at RMSE-optimal dz",
        ]
        add_table_page(
            pdf,
            "7) Loss-vs-GT Consistency Check",
            loss_gt,
            short_names=short_lg,
            legend_lines=legend_lg,
            row_legend_lines=version_legend[1:],
        )

        short_scan = {
            "method": "mthd",
            "mode": "mode",
            "dz_scale": "dz_s",
            "n": "n",
            "phase_rmse_full_mean": "rmse",
            "phase_rmse_full_std": "rmse_sd",
            "phase_ssim_full_mean": "ssim",
            "physics_rmse_plus_full_mean": "phys+",
            "physics_rmse_minus_full_mean": "phys-",
            "best_train_loss_mean": "Lmin",
            "selected_epoch_mean": "ep*",
            "abs_dz_um": "|dz|(um)",
        }
        legend_scan = [
            "mthd/mode: compared method branch",
            "dz_s: dz scale factor, n: number of seeds",
            "|dz|(um): absolute defocus distance in micrometers",
            "rmse/rmse_sd/ssim: full-phase metrics vs PHASE.csv",
            "phys+/phys-: physics RMSE at +dz/-dz planes",
            "Lmin/ep*: min training loss and selected epoch mean",
        ]

        for i, part in enumerate(_split_table(scan2, max_cols=8), start=1):
            add_table_page(
                pdf,
                f"8.{i}) scan2_dual Summary",
                part,
                short_names=short_scan,
                legend_lines=legend_scan,
            )
        for i, part in enumerate(_split_table(scanp, max_cols=8), start=1):
            add_table_page(
                pdf,
                f"9.{i}) scanP Summary",
                part,
                short_names=short_scan,
                legend_lines=legend_scan,
            )
        for i, part in enumerate(_split_table(scann, max_cols=8), start=1):
            add_table_page(
                pdf,
                f"10.{i}) scanN Summary",
                part,
                short_names=short_scan,
                legend_lines=legend_scan,
            )

        add_image_page(pdf, "11) scanP Figure", FIG_SCANP)
        add_image_page(pdf, "12) scanN Figure", FIG_SCANN)

        lines = [
            "Primary outcome (lower phase RMSE is better):",
        ]
        top = rank_short.iloc[0]
        lines.append(
            f"- Best overall: {top['version']} at dz_scale={top['dz_scale']}, "
            f"phase_rmse_full_mean={float(top['phase_rmse_full_mean']):.6f}."
        )
        lines.append("")
        lines.append("Version code legend:")
        for item in version_legend:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("Loss-vs-GT finding:")
        lines.append("- Minimum training loss does not consistently give minimum ground-truth RMSE.")
        lines.append("- dz should be selected by final target metric if ground truth is available.")
        lines.append("")
        lines.append("Improvement vs baseline_default (phase RMSE):")
        for v, imp in improvements:
            lines.append(f"- {version_map.get(v, v)}: {imp:.2f}% better")
        lines.extend([
            "",
            "Interpretation:",
            "- dz selection strongly affects phase quality.",
            "- Joint +dz/-dz training (scan2_dual) is included as scan2 in this report.",
            "- Baseline default dz=1.0 is much weaker than tuned dz variants.",
            "",
            "Practical recommendation:",
            "- Use scanP / scanN / scan2_dual scanning to choose dz and objective polarity.",
            "- Repeat with more seeds/samples for stronger statistical confidence.",
        ])
        add_text_page(pdf, "13) Complete Analysis and Conclusions", lines)

    print(f"PDF report generated: {OUTPDF}")


if __name__ == "__main__":
    main()
