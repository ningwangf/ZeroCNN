#!/usr/bin/env python3
import argparse
import json
import os
import random
import re
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import ReduceLROnPlateau

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _sanitize_cell_source(src: str) -> str:
    # Normalize legacy absolute data paths from older notebooks to local relative paths.
    patterns = [
        r"/mnt/lab/People/Ning/ZeroCNN/",
        r"/mnt/GPU_A100_On-prem/Propagation paper/Prior giuded/Simulation\s*/Simulated intensities/",
        r"/mnt/GPU_A100_On-prem/Propagation paper/Prior guided/Simulation\s*/Simulated intensities/",
        r"/mnt/GPU_A100_On-prem/Propagation paper/Prior giuded/Simulation/Simulated intensities/",
        r"/mnt/GPU_A100_On-prem/Propagation paper/Prior guided/Simulation/Simulated intensities/",
    ]
    out = src
    for p in patterns:
        out = re.sub(p, "./", out)
    # Final guard: force known CSV paths to local files if an absolute path remains.
    out = re.sub(r"['\"][^'\"]*/(PHASE\.csv)['\"]", r"'./\1'", out)
    out = re.sub(r"['\"][^'\"]*/(I0-[^'\"]*\.csv)['\"]", r"'./\1'", out)
    out = re.sub(r"['\"][^'\"]*/(UpdZ-[^'\"]*\.csv)['\"]", r"'./\1'", out)
    out = re.sub(r"['\"][^'\"]*/(UndZ-[^'\"]*\.csv)['\"]", r"'./\1'", out)
    out = re.sub(r"['\"][^'\"]*/(TIE_phase-[^'\"]*\.csv)['\"]", r"'./\1'", out)
    return out


def load_notebook_runtime(nb_path: str):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    ns = {}
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        src = _sanitize_cell_source(src)
        if not src.strip():
            continue

        # Stop before training cell; training is controlled here.
        if "model.fit(" in src and "custom_loss_function" in src:
            break

        lines = src.splitlines()
        if lines and lines[0].lstrip().startswith("%%"):
            lines = lines[1:]
        src = "\n".join(lines)
        if not src.strip():
            continue
        exec(compile(src, f"nb_cell_{i}", "exec"), ns)

    required = [
        "UNetArbitrary",
        "custom_loss_function",
        "Class",
        "Phys_model_type",
        "inputCNN",
        "Ground_truth",
        "true_phase",
        "up",
        "amp",
        "NA",
        "LR",
        "LR_reduce_fac",
        "LR_patiece",
    ]
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError(f"Missing required runtime symbols from notebook: {missing}")

    return ns


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _ssim(a, b):
    dr = float(np.max(b) - np.min(b))
    dr = dr if dr > 0 else 1.0
    return float(ssim(a, b, data_range=dr))


def _simulate_intensity(ns, phase):
    sim = getattr(ns["Class"], ns["Phys_model_type"])(phase, ns["amp"], NA=ns["NA"])
    sim = np.array(sim)
    if np.iscomplexobj(sim):
        sim = np.real(sim)
    return sim


class MinLossCheckpoint(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best_weights = None
        self.best_loss = np.inf
        self.best_epoch = -1

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = float(logs.get("loss", np.inf))
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_epoch = int(epoch) + 1
            self.best_weights = self.model.get_weights()

    def restore_best(self, model):
        if self.best_weights is not None:
            model.set_weights(self.best_weights)


def evaluate_phase(ns, pred_phase):
    gt = np.array(ns["true_phase"])
    up = np.array(ns["up"])
    sim = _simulate_intensity(ns, pred_phase)

    return {
        "phase_rmse_full": _rmse(pred_phase, gt),
        "phase_ssim_full": _ssim(pred_phase, gt),
        "physics_rmse_full": _rmse(sim, up),
    }


def train_one(ns, seed, epochs):
    set_seed(seed)

    model = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)
    _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(ns["LR"])),
        loss=ns["custom_loss_function"],
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="loss",
        factor=float(ns["LR_reduce_fac"]),
        patience=int(ns["LR_patiece"]),
        min_lr=1e-8,
        verbose=0,
    )

    callbacks = [reduce_lr]
    minloss_cb = MinLossCheckpoint()
    callbacks.append(minloss_cb)

    hist = model.fit(
        x=ns["inputCNN"],
        y=ns["Ground_truth"],
        epochs=epochs,
        verbose=0,
        callbacks=callbacks,
    )
    observed_epochs = len(hist.history.get("loss", []))
    if observed_epochs != int(epochs):
        raise RuntimeError(
            f"Epoch mismatch for seed={seed}: requested {int(epochs)} but trained {observed_epochs}."
        )

    selected_epoch = epochs
    minloss_cb.restore_best(model)
    selected_epoch = minloss_cb.best_epoch if minloss_cb.best_epoch > 0 else epochs

    dphase = tf.squeeze(model(ns["inputCNN"], training=False), axis=[0, -1]).numpy()
    ph0 = tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy()
    pred_phase = dphase + ph0

    metrics = evaluate_phase(ns, pred_phase)
    metrics.update({
        "final_train_loss": float(hist.history["loss"][-1]),
        "best_train_loss": float(minloss_cb.best_loss),
        "selected_epoch": int(selected_epoch),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "seed": int(seed),
        "train_loss_history": list(hist.history["loss"]),
        "val_rmse_history": [],
        "pred_phase": pred_phase,
    })
    return metrics


def tie_prior_baseline(ns, seed, epochs):
    # Seed included for schema consistency; this baseline is deterministic.
    pred_phase = np.array(tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy())
    metrics = evaluate_phase(ns, pred_phase)
    metrics.update({
        "final_train_loss": np.nan,
        "best_train_loss": np.nan,
        "selected_epoch": 0,
        "configured_epochs": int(epochs),
        "observed_epochs": int(epochs),
        "seed": int(seed),
        "train_loss_history": [],
        "val_rmse_history": [],
        "pred_phase": pred_phase,
    })
    return metrics


def summarize_table(df):
    agg = (
        df.groupby("method", as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            phase_ssim_full_std=("phase_ssim_full", "std"),
            physics_rmse_full_mean=("physics_rmse_full", "mean"),
            physics_rmse_full_std=("physics_rmse_full", "std"),
            best_train_loss_mean=("best_train_loss", "mean"),
            selected_epoch_mean=("selected_epoch", "mean"),
            configured_epochs_mean=("configured_epochs", "mean"),
            observed_epochs_mean=("observed_epochs", "mean"),
        )
    )
    return agg


def build_outputs(out_dir, df_runs, seed_plot_payload, requested_epochs):
    os.makedirs(out_dir, exist_ok=True)

    per_seed_csv = os.path.join(out_dir, "method1_per_seed_metrics.csv")
    df_runs.drop(columns=["train_loss_history", "val_rmse_history", "pred_phase"]).to_csv(per_seed_csv, index=False)

    agg = summarize_table(df_runs)
    agg_csv = os.path.join(out_dir, "method1_metrics_comparison.csv")
    agg.to_csv(agg_csv, index=False)

    # Figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    axes[0, 0].plot(seed_plot_payload["original_loss"], label="Original train loss")
    axes[0, 0].plot(seed_plot_payload["method1_loss"], label="Method1 train loss")
    axes[0, 0].set_title("Training Loss (seed example)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(seed_plot_payload["method1_loss"], color="tab:orange")
    axes[0, 1].set_title("Method1 Training Loss (min-loss selection)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")

    methods = ["tie_prior", "original_min_loss_selected", "method1_min_loss_selected"]
    box_data = [
        df_runs[df_runs["method"] == m]["phase_rmse_full"].values
        for m in methods
    ]
    axes[1, 0].boxplot(box_data, labels=methods)
    axes[1, 0].set_title("Full-GT Phase RMSE Across Seeds")
    axes[1, 0].set_ylabel("RMSE")
    axes[1, 0].tick_params(axis="x", rotation=15)

    m = agg.set_index("method")
    names = methods
    x = np.arange(len(names))
    vals = [float(m.loc[n, "phase_rmse_full_mean"]) for n in names]
    errs = [0.0 if np.isnan(m.loc[n, "phase_rmse_full_std"]) else float(m.loc[n, "phase_rmse_full_std"]) for n in names]
    axes[1, 1].bar(x, vals, yerr=errs, capsize=4)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names, rotation=15)
    axes[1, 1].set_title("Mean Full-GT RMSE (± std)")

    fig.suptitle(f"Method1 comparison (configured epochs={int(requested_epochs)})")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, "method1_comparison_figure.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    report_path = os.path.join(out_dir, "method1_comparison_report.md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Method-1 Comparison Report (Min-Loss Selection, Full-GT Evaluation)\n\n")
        f.write(f"Generated: {now}\n\n")

        f.write("## Protocol\n")
        f.write("1. Multi-seed comparison for stability.\n")
        f.write("2. Model selection by minimum training loss only.\n")
        f.write("3. Final comparison by full ground-truth metrics.\n")
        f.write(f"4. Configured training epochs: `{int(requested_epochs)}`.\n\n")
        f.write("`selected_epoch` is the min-loss checkpoint and can be lower than configured epochs.\n\n")

        f.write("## Aggregate Metrics (Full Ground Truth)\n\n```text\n")
        f.write(agg.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Per-Seed Metrics\n")
        f.write(f"- Saved to `{per_seed_csv}`\n\n")

        if "original_min_loss_selected" in m.index and "method1_min_loss_selected" in m.index:
            o = m.loc["original_min_loss_selected"]
            mm = m.loc["method1_min_loss_selected"]
            d_rmse = (mm["phase_rmse_full_mean"] - o["phase_rmse_full_mean"]) / o["phase_rmse_full_mean"] * 100.0 if o["phase_rmse_full_mean"] != 0 else np.nan
            d_ssim = (mm["phase_ssim_full_mean"] - o["phase_ssim_full_mean"]) / o["phase_ssim_full_mean"] * 100.0 if o["phase_ssim_full_mean"] != 0 else np.nan
            d_phys = (mm["physics_rmse_full_mean"] - o["physics_rmse_full_mean"]) / o["physics_rmse_full_mean"] * 100.0 if o["physics_rmse_full_mean"] != 0 else np.nan
            f.write("## Method1 vs Original-MinLoss (Full-GT Mean)\n")
            f.write(f"- phase_rmse_full: {d_rmse:.2f}% (negative is better)\n")
            f.write(f"- phase_ssim_full: {d_ssim:.2f}% (positive is better)\n")
            f.write(f"- physics_rmse_full: {d_phys:.2f}% (negative is better)\n\n")

        f.write("## Output Artifacts\n")
        f.write(f"- Aggregate CSV: `{agg_csv}`\n")
        f.write(f"- Per-seed CSV: `{per_seed_csv}`\n")
        f.write(f"- Figure: `{fig_path}`\n")
        f.write(f"- Report: `{report_path}`\n")

    return agg_csv, per_seed_csv, fig_path, report_path


def main():
    parser = argparse.ArgumentParser(description="Trustworthy comparison: original vs method1 with additional checks.")
    parser.add_argument("--notebook", default="Zero CNN.ipynb")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--outdir", default="comparison/method1")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
    os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    rows = []
    plot_payload = None

    print("before seed")
    for seed in seeds:
        print(f"test for {seed}")
        tie = tie_prior_baseline(ns, seed, args.epochs)
        tie["method"] = "tie_prior"
        rows.append(tie)

        orig = train_one(ns, seed=seed, epochs=args.epochs)
        orig["method"] = "original_min_loss_selected"
        rows.append(orig)

        m1 = train_one(ns, seed=seed, epochs=args.epochs)
        m1["method"] = "method1_min_loss_selected"
        rows.append(m1)

        if plot_payload is None:
            plot_payload = {
                "original_loss": orig["train_loss_history"],
                "method1_loss": m1["train_loss_history"],
            }

    df = pd.DataFrame(rows)

    agg_csv, per_seed_csv, fig_path, report_path = build_outputs(args.outdir, df, plot_payload, args.epochs)

    print("Comparison completed.")
    print("Aggregate metrics:", agg_csv)
    print("Per-seed metrics:", per_seed_csv)
    print("Figure:", fig_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
