#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def _fmt(v, n=5):
    try:
        return f"{float(v):.{n}f}"
    except Exception:
        return str(v)


def _collect_histories(outdir: Path) -> list[tuple[int, pd.DataFrame]]:
    histories = []
    for p in sorted(outdir.glob("seed*_history.csv")):
        stem = p.stem
        seed = int(stem.replace("seed", "").replace("_history", ""))
        histories.append((seed, pd.read_csv(p)))
    return histories


def main():
    ap = argparse.ArgumentParser(description="Build learnable-dz PDF report.")
    ap.add_argument(
        "--outdir",
        default="comparison/learnable_dz_single_case",
        help="Directory with learnable_dz CSV outputs",
    )
    ap.add_argument(
        "--outpdf",
        default="comparison/learnable_dz_single_case/learnable_dz_experiment_report.pdf",
        help="Output PDF path",
    )
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outpdf = Path(args.outpdf)
    outpdf.parent.mkdir(parents=True, exist_ok=True)

    all_runs = pd.read_csv(outdir / "learnable_dz_all_runs.csv")
    summary = pd.read_csv(outdir / "learnable_dz_summary.csv").iloc[0]
    histories = _collect_histories(outdir)
    first = all_runs.iloc[0]
    dz_prior_mode = str(first["dz_prior_mode"]) if "dz_prior_mode" in all_runs.columns else "anchor(legacy)"
    dz_prior_center = float(first["dz_prior_center"]) if "dz_prior_center" in all_runs.columns else 1.0
    lambda_dz = float(first["lambda_dz"]) if "lambda_dz" in all_runs.columns else float("nan")

    with PdfPages(outpdf) as pdf:
        # Page 1: experiment summary text + compact table
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("Learnable-dz Single-Case Experiment Report", fontsize=16, y=0.97)
        txt = [
            "Objective:",
            "Jointly optimize phase prediction and unknown dz scale using an approximate dz prior.",
            "",
            "Setting:",
            f"- Case: {all_runs['case_id'].iloc[0]}",
            f"- Seeds: {', '.join(str(int(x)) for x in sorted(all_runs['seed'].tolist()))}",
            f"- Epochs: {int(all_runs['configured_epochs'].iloc[0])}",
            f"- dz prior abs: {all_runs['dz_prior_abs'].iloc[0]}",
            f"- dz init scale: {all_runs['dz_scale_init'].iloc[0]}",
            f"- dz prior mode: {dz_prior_mode}",
            f"- dz prior center: {_fmt(dz_prior_center)}",
            f"- lambda_dz: {_fmt(lambda_dz)}",
            "",
            "Summary metrics:",
            f"- phase RMSE mean/std: {_fmt(summary['phase_rmse_mean'])} / {_fmt(summary['phase_rmse_std'])}",
            f"- phase RMSE best: {_fmt(summary['phase_rmse_best'])} (seed {int(summary['best_seed'])})",
            f"- phase SSIM mean: {_fmt(summary['phase_ssim_mean'])}",
            f"- dz scale final mean/std: {_fmt(summary['dz_scale_final_mean'])} / {_fmt(summary['dz_scale_final_std'])}",
            f"- dz scale final min/max: {_fmt(summary['dz_scale_final_min'])} / {_fmt(summary['dz_scale_final_max'])}",
        ]
        if dz_prior_mode.lower() == "none":
            txt += [
                "",
                "Interpretation:",
                "- dz is not explicitly pulled toward 1.0 in this run (no anchoring prior).",
                "- dz trajectory is governed by data-fit objective + bounded search range.",
            ]
        fig.text(0.06, 0.88, "\n".join(txt), va="top", fontsize=11, family="monospace")

        cols = [
            "seed",
            "dz_scale_init",
            "dz_scale_final",
            "phase_rmse_full",
            "phase_ssim_full",
            "selected_epoch",
            "dz_accept_count",
            "dz_reject_count",
        ]
        table_df = all_runs[cols].copy().sort_values("seed")
        table_df["phase_rmse_full"] = table_df["phase_rmse_full"].map(lambda x: _fmt(x))
        table_df["phase_ssim_full"] = table_df["phase_ssim_full"].map(lambda x: _fmt(x))
        table_df["dz_scale_final"] = table_df["dz_scale_final"].map(lambda x: _fmt(x))
        ax_tbl = fig.add_axes([0.05, 0.05, 0.9, 0.36])
        ax_tbl.axis("off")
        tbl = ax_tbl.table(
            cellText=table_df.values.tolist(),
            colLabels=table_df.columns.tolist(),
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.3)
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Page 2: all-seed loss vs epoch
        fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
        ax1, ax2 = axes
        for seed, hist in histories:
            ax1.plot(hist["epoch"], hist["train_total"], label=f"seed {seed}", linewidth=1.4)
            ax2.plot(hist["epoch"], hist["l_data"], label=f"seed {seed}", linewidth=1.2)
        ax1.set_title("Loss evolution over epochs")
        ax1.set_ylabel("train_total")
        ax1.grid(alpha=0.3)
        ax1.legend(ncol=3, fontsize=8)
        ax2.set_title("Data-term loss (l_data) over epochs")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("l_data")
        ax2.grid(alpha=0.3)
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Page 3: dz update trajectories
        fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
        ax1, ax2 = axes
        for seed, hist in histories:
            ax1.plot(hist["epoch"], hist["dz_scale"], label=f"seed {seed}", linewidth=1.6)
            accepted = hist[hist["dz_update_accepted"] == 1]
            if not accepted.empty:
                ax1.scatter(
                    accepted["epoch"],
                    accepted["dz_scale"],
                    s=14,
                    marker="o",
                    alpha=0.8,
                )
            ax2.plot(hist["epoch"], hist["dz_used"], label=f"seed {seed}", linewidth=1.4)
        ax1.set_title("dz_scale update trajectory across epochs")
        ax1.set_ylabel("dz_scale")
        ax1.grid(alpha=0.3)
        ax1.legend(ncol=3, fontsize=8)
        ax2.set_title("Absolute dz value used during training")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("dz_used")
        ax2.grid(alpha=0.3)
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Page 4+: one page per seed with combined curves
        for seed, hist in histories:
            row = all_runs[all_runs["seed"] == seed].iloc[0]
            fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
            fig.suptitle(
                f"Seed {seed} details | RMSE={_fmt(row['phase_rmse_full'])}, "
                f"SSIM={_fmt(row['phase_ssim_full'])}, dz_final={_fmt(row['dz_scale_final'])}",
                fontsize=13,
            )
            axs[0, 0].plot(hist["epoch"], hist["train_total"], color="#1f77b4")
            axs[0, 0].set_title("train_total")
            axs[0, 0].set_xlabel("Epoch")
            axs[0, 0].grid(alpha=0.3)

            axs[0, 1].plot(hist["epoch"], hist["l_data"], color="#ff7f0e")
            axs[0, 1].set_title("l_data")
            axs[0, 1].set_xlabel("Epoch")
            axs[0, 1].grid(alpha=0.3)

            axs[1, 0].plot(hist["epoch"], hist["dz_scale"], color="#2ca02c")
            accepted = hist[hist["dz_update_accepted"] == 1]
            if not accepted.empty:
                axs[1, 0].scatter(
                    accepted["epoch"],
                    accepted["dz_scale"],
                    s=18,
                    color="#d62728",
                    label="accepted update",
                )
                axs[1, 0].legend(fontsize=8)
            axs[1, 0].set_title("dz_scale vs epoch")
            axs[1, 0].set_xlabel("Epoch")
            axs[1, 0].grid(alpha=0.3)

            axs[1, 1].plot(hist["epoch"], hist["dz_used"], color="#9467bd")
            axs[1, 1].set_title("dz_used vs epoch")
            axs[1, 1].set_xlabel("Epoch")
            axs[1, 1].grid(alpha=0.3)
            pdf.savefig(fig, dpi=180)
            plt.close(fig)

    print(f"wrote: {outpdf}")


if __name__ == "__main__":
    main()
