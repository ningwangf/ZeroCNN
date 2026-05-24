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
OUTDIR = os.path.join(ROOT, "comparison", "methods1to6_merged")
os.makedirs(OUTDIR, exist_ok=True)

OUTPDF = os.path.join(OUTDIR, "Ning_Wang_Methods1to6_Merged_Report.pdf")
OUTCSV = os.path.join(OUTDIR, "methods1to6_merged_summary.csv")
OUTMD = os.path.join(OUTDIR, "methods1to6_merged_summary.md")

VARIANT_SHORT = {
    "tie_prior": "VTP",
    "baseline_original_min_loss": "V0",
    "method1": "V1",
    "method2": "V2",
    "method3": "V3",
    "method4": "V4",
    "method5": "V5",
    "method6_best_dz": "V6",
}

VARIANT_FULL = {
    "VTP": "tie_prior",
    "V0": "baseline_original_min_loss",
    "V1": "method1",
    "V2": "method2",
    "V3": "method3",
    "V4": "method4",
    "V5": "method5",
    "V6": "method6_best_dz",
}

COL_SHORT = {
    "rank": "rk",
    "variant": "ver",
    "phase_rmse_full_mean": "rmse",
    "phase_rmse_full_std": "rmse_sd",
    "phase_ssim_full_mean": "ssim",
    "physics_rmse_full_mean": "phys+",
    "physics_rmse_minus_full_mean": "phys-",
    "best_train_loss_mean": "Lmin",
    "selected_epoch_mean": "ep*",
    "configured_epochs_mean": "cfg_ep",
    "observed_epochs_mean": "obs_ep",
    "physics_rmse_full_std": "phys+_sd",
    "phase_ssim_full_std": "ssim_sd",
    "rmse_gain_vs_baseline_pct": "gain_%",
    "method": "mdl",
    "source_method": "src",
    "n": "n",
}


def read_method_metrics(method_id: int):
    p = os.path.join(ROOT, "comparison", f"method{method_id}", f"method{method_id}_metrics_comparison.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    df["source_method"] = method_id
    return df


def read_method_per_seed(method_id: int):
    p = os.path.join(ROOT, "comparison", f"method{method_id}", f"method{method_id}_per_seed_metrics.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    df["source_method"] = method_id
    return df


def fmt_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: f"{x:.5f}" if pd.notna(x) else "nan")
    return out


def pick_representative_rows(metrics_by_method):
    rows = []

    m1 = metrics_by_method[1].set_index("method")
    rows.append(("tie_prior", m1.loc["tie_prior"]))
    rows.append(("baseline_original_min_loss", m1.loc["original_min_loss_selected"]))
    rows.append(("method1", m1.loc["method1_min_loss_selected"]))

    for mid in [2, 3, 4, 5]:
        mm = metrics_by_method[mid].set_index("method")
        rows.append((f"method{mid}", mm.loc[f"method{mid}"]))

    m6 = metrics_by_method[6].copy()
    m6c = m6[m6["method"].astype(str).str.startswith("method6_dz_x")].copy()
    m6c = m6c.sort_values("phase_rmse_full_mean", ascending=True)
    rows.append(("method6_best_dz", m6c.iloc[0]))

    out = []
    for label, r in rows:
        out.append(
            {
                "variant": label,
                "phase_rmse_full_mean": float(r["phase_rmse_full_mean"]),
                "phase_rmse_full_std": float(r["phase_rmse_full_std"]) if pd.notna(r["phase_rmse_full_std"]) else np.nan,
                "phase_ssim_full_mean": float(r["phase_ssim_full_mean"]),
                "physics_rmse_full_mean": float(r["physics_rmse_full_mean"]),
                "physics_rmse_minus_full_mean": float(r["physics_rmse_minus_full_mean"]) if "physics_rmse_minus_full_mean" in r else np.nan,
                "best_train_loss_mean": float(r["best_train_loss_mean"]) if pd.notna(r["best_train_loss_mean"]) else np.nan,
                "selected_epoch_mean": float(r["selected_epoch_mean"]),
            }
        )
    out = pd.DataFrame(out)
    base = float(out.loc[out["variant"] == "baseline_original_min_loss", "phase_rmse_full_mean"].iloc[0])
    out["rmse_gain_vs_baseline_pct"] = (base - out["phase_rmse_full_mean"]) / base * 100.0
    out = out.sort_values("phase_rmse_full_mean", ascending=True).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def make_text_page(pdf, title, lines):
    fig = plt.figure(figsize=(11.69, 8.27))
    plt.axis("off")
    plt.text(0.04, 0.95, title, fontsize=19, fontweight="bold", va="top")
    y = 0.90
    for line in lines:
        plt.text(0.05, y, line, fontsize=10.5, va="top")
        y -= 0.035
        if y < 0.03:
            break
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def make_table_page(pdf, title, df, legend=None, row_legend=None):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left", pad=10, y=0.98)
    d = df.copy()
    if "variant" in d.columns:
        d["variant"] = d["variant"].map(lambda x: VARIANT_SHORT.get(x, x))
    if "method" in d.columns:
        d["method"] = d["method"].map(
            lambda x: x.replace("original_min_loss_selected", "orig_minL")
            .replace("method1_min_loss_selected", "m1_minL")
            .replace("tie_prior", "tie")
            .replace("method6_dz_x", "m6x")
        )
    d = d.rename(columns={k: v for k, v in COL_SHORT.items() if k in d.columns})
    d = fmt_df(d)
    ncols = max(1, len(d.columns))
    colw = min(0.95 / ncols, 0.22)
    table_bottom = 0.22 if (legend or row_legend) else 0.08
    table_height = 0.66 if (legend or row_legend) else 0.82
    table = ax.table(
        cellText=d.values,
        colLabels=d.columns,
        bbox=[0.00, table_bottom, 1.00, table_height],
        cellLoc="center",
        colLoc="center",
        colWidths=[colw] * ncols,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#555555")
        if r == 0:
            cell.set_facecolor("#DDEBF7")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F7F7F7")

    if legend:
        ax.text(0.02, 0.14, "Legend:", transform=ax.transAxes, fontsize=8.8, fontweight="bold")
        for i, line in enumerate(legend[:8]):
            ax.text(0.02, 0.11 - 0.03 * i, line, transform=ax.transAxes, fontsize=7.9)
    if row_legend:
        ax.text(0.52, 0.14, "Row legend:", transform=ax.transAxes, fontsize=8.8, fontweight="bold")
        for i, line in enumerate(row_legend[:8]):
            ax.text(0.52, 0.11 - 0.03 * i, line, transform=ax.transAxes, fontsize=7.9)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def make_plots(pdf, summary, method6_all):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 5.4))

    s = summary.sort_values("phase_rmse_full_mean")
    axes[0].bar(np.arange(len(s)), s["phase_rmse_full_mean"], color="#1f77b4")
    axes[0].set_xticks(np.arange(len(s)))
    axes[0].set_xticklabels(s["variant"].map(lambda x: VARIANT_SHORT.get(x, x)), rotation=25, ha="right")
    axes[0].set_ylabel("Phase RMSE (full GT)")
    axes[0].set_title("Final Ranking by RMSE")
    axes[0].grid(axis="y", alpha=0.25)

    m6 = method6_all[method6_all["method"].astype(str).str.startswith("method6_dz_x")].copy()
    m6["dz_scale"] = m6["method"].str.replace("method6_dz_x", "", regex=False).astype(float)
    m6 = m6.sort_values("dz_scale")
    axes[1].plot(m6["dz_scale"], m6["phase_rmse_full_mean"], marker="o")
    axes[1].set_xlabel("dz scale")
    axes[1].set_ylabel("Phase RMSE (full GT)")
    axes[1].set_title("Method6: RMSE vs dz scale")
    axes[1].grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    metrics = {i: read_method_metrics(i) for i in [1, 2, 3, 4, 5, 6]}
    _ = {i: read_method_per_seed(i) for i in [1, 2, 3, 4, 5, 6]}

    summary = pick_representative_rows(metrics)
    summary.to_csv(OUTCSV, index=False)

    with PdfPages(OUTPDF) as pdf:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        make_text_page(
            pdf,
            "Merged Comparison Report (Methods 1-6)",
            [
                "Author: Ning Wang (with Codex AI help)",
                f"Generated: {now}",
                "",
                "Protocol used for all methods:",
                "- Model selection: minimum training loss only.",
                "- Final comparison: full ground-truth metrics.",
                "- Seeds/epochs are taken from this production run configuration.",
                "",
                "Included variants in final merged table:",
                "- VTP, V0, V1, V2, V3, V4, V5, V6",
                "",
                "Short-name mapping:",
                "- VTP=tie_prior, V0=baseline_original_min_loss, V1=method1, V2=method2",
                "- V3=method3, V4=method4, V5=method5, V6=method6_best_dz",
            ],
        )
        make_text_page(
            pdf,
            "Method Details vs Original (V0)",
            [
                "Reference baseline V0: original +dz physics loss, fixed dz_scale=1.0, min-loss checkpoint selection.",
                "",
                "V1 (Method1): same original loss and setup, but reported in a strict comparison protocol with full-GT metrics.",
                "Compared with V0: objective unchanged; focus is robust validation and selection bookkeeping.",
                "",
                "V2 (Method2): explicit complex-to-real consistency in forward intensity before MSE.",
                "Compared with V0: same +dz target, cleaner numerical treatment in loss evaluation.",
                "",
                "V3 (Method3): Method2 data term plus TV regularization on predicted phase.",
                "Compared with V0: adds smoothness prior (TV) to reduce phase noise/artifacts.",
                "",
                "V4 (Method4): dual-plane objective (+dz and -dz) when UndZ is available.",
                "Compared with V0: uses extra -dz supervision to better constrain reconstruction.",
                "",
                "V5 (Method5): z-score normalized +dz loss.",
                "Compared with V0: improves robustness to intensity scale mismatch.",
                "",
                "V6 (Method6): original +dz loss with dz sweep; final row is best dz among scanned scales.",
                "Compared with V0: same objective, but dz is tuned rather than fixed.",
            ],
        )

        make_table_page(
            pdf,
            "Merged Ranking Table",
            summary,
            legend=[
                "rk: ranking index by rmse",
                "rmse/rmse_sd: full-GT phase RMSE mean/std",
                "ssim: full-GT SSIM mean",
                "phys+/phys-: physics RMSE (+dz/-dz)",
                "Lmin: mean selected minimum train loss",
                "ep*: selected epoch mean",
                "gain_%: RMSE gain vs baseline V0 (positive is better)",
            ],
            row_legend=[
                "VTP=tie_prior",
                "V0=baseline_original_min_loss",
                "V1=method1",
                "V2=method2",
                "V3=method3",
                "V4=method4",
                "V5=method5",
                "V6=method6_best_dz (best among m6x*)",
            ],
        )

        make_plots(pdf, summary, metrics[6])

        # Method-specific table pages
        for i in [1, 2, 3, 4, 5, 6]:
            make_table_page(
                pdf,
                f"Method{i} Aggregate Metrics",
                metrics[i],
                legend=[
                    "mdl: method row label (shortened)",
                    "rmse/rmse_sd: full-GT phase RMSE mean/std",
                    "ssim: full-GT SSIM mean",
                    "phys+/phys-: physics RMSE (+dz/-dz)",
                    "phys+_sd/ssim_sd: standard deviations",
                    "Lmin: mean selected minimum train loss",
                    "ep*: selected epoch mean, cfg_ep/obs_ep: configured/observed epochs",
                    "src: source method index",
                ],
            )

    with open(OUTMD, "w", encoding="utf-8") as f:
        f.write("# Merged Comparison Report (Methods 1-6)\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Final merged ranking\n\n```text\n")
        f.write(summary.to_string(index=False))
        f.write("\n```\n\n")
        f.write("## Artifacts\n")
        f.write(f"- CSV: `{OUTCSV}`\n")
        f.write(f"- PDF: `{OUTPDF}`\n")
        f.write("\n## Row-name legend\n")
        for k, v in VARIANT_FULL.items():
            f.write(f"- {k}: `{v}`\n")

    print("Generated:")
    print("-", OUTCSV)
    print("-", OUTPDF)
    print("-", OUTMD)


if __name__ == "__main__":
    main()
