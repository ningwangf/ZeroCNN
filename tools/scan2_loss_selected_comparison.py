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
    patterns = [
        r"/mnt/lab/People/Ning/ZeroCNN/",
        r"/mnt/lab/People/Ning/ZeroCNN/",
        r"/mnt/lab/People/Ning/ZeroCNN/",
        r"/mnt/lab/People/Ning/ZeroCNN/",
    ]
    out = src
    for p in patterns:
        out = re.sub(p, "./", out)
    return out


def _rmse(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _ssim(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    dr = float(np.max(b) - np.min(b))
    dr = dr if dr > 0 else 1.0
    return float(ssim(a, b, data_range=dr))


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
        "Class2",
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
        "dz",
    ]
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError(f"Missing required runtime symbols from notebook: {missing}")

    und = None
    name4 = ns.get("name4")
    if isinstance(name4, str) and os.path.exists(name4):
        try:
            und = pd.read_csv(name4, header=None).values.astype(np.float32)
        except Exception:
            und = None
    ns["_und_arr"] = und

    return ns


def _simulate_intensity(ns, phase, use_minus=False):
    cls = ns["Class2"] if use_minus else ns["Class"]
    sim = getattr(cls, ns["Phys_model_type"])(phase, ns["amp"], NA=ns["NA"])
    sim = np.array(sim)
    if np.iscomplexobj(sim):
        sim = np.real(sim)
    return sim


def make_dual_plane_loss(ns):
    if ns.get("_und_arr") is None:
        raise RuntimeError("UndZ data is unavailable; scan2 requires both +dz and -dz targets.")

    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32)

    def forward_plus(ph):
        y = getattr(ns["Class"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        return tf.math.real(tf.cast(y, tf.complex64))

    def forward_minus(ph):
        y = getattr(ns["Class2"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        return tf.math.real(tf.cast(y, tf.complex64))

    def loss_dual(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim_p = forward_plus(ph)
        loss = tf.reduce_mean(tf.math.squared_difference(sim_p, up))
        sim_m = forward_minus(ph)
        loss = loss + tf.reduce_mean(tf.math.squared_difference(sim_m, und))
        return loss

    return loss_dual


def make_plus_m2m5_loss(ns):
    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)

    def forward_plus(ph):
        y = getattr(ns["Class"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        return tf.math.real(tf.cast(y, tf.complex64))

    def zscore(x):
        x = tf.cast(x, tf.float32)
        mu = tf.reduce_mean(x)
        sd = tf.math.reduce_std(x)
        return (x - mu) / (sd + 1e-6)

    def loss_plus_m2m5(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim_p = forward_plus(ph)
        loss_m2 = tf.reduce_mean(tf.math.squared_difference(sim_p, up))
        loss_m5 = tf.reduce_mean(tf.math.squared_difference(zscore(sim_p), zscore(up)))
        return loss_m2 + 0.5 * loss_m5

    return loss_plus_m2m5


def make_dual_plane_m2m5_loss(ns):
    if ns.get("_und_arr") is None:
        raise RuntimeError("UndZ data is unavailable; scan2 m2+m5 dual variant requires UndZ.")

    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32)

    def forward_plus(ph):
        y = getattr(ns["Class"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        return tf.math.real(tf.cast(y, tf.complex64))

    def forward_minus(ph):
        y = getattr(ns["Class2"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        return tf.math.real(tf.cast(y, tf.complex64))

    def zscore(x):
        x = tf.cast(x, tf.float32)
        mu = tf.reduce_mean(x)
        sd = tf.math.reduce_std(x)
        return (x - mu) / (sd + 1e-6)

    def loss_dual_m2m5(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim_p = forward_plus(ph)
        sim_m = forward_minus(ph)
        loss_data = tf.reduce_mean(tf.math.squared_difference(sim_p, up))
        loss_data += tf.reduce_mean(tf.math.squared_difference(sim_m, und))
        loss_norm = tf.reduce_mean(tf.math.squared_difference(zscore(sim_p), zscore(up)))
        loss_norm += tf.reduce_mean(tf.math.squared_difference(zscore(sim_m), zscore(und)))
        return loss_data + 0.5 * loss_norm

    return loss_dual_m2m5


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


def evaluate_full(ns, pred_phase):
    gt = np.array(ns["true_phase"])
    up = np.array(ns["up"])

    sim_p = _simulate_intensity(ns, pred_phase, use_minus=False)
    out = {
        "phase_rmse_full": _rmse(pred_phase, gt),
        "phase_ssim_full": _ssim(pred_phase, gt),
        "physics_rmse_plus_full": _rmse(sim_p, up),
    }

    if ns.get("_und_arr") is not None:
        und = np.array(ns["_und_arr"])
        sim_m = _simulate_intensity(ns, pred_phase, use_minus=True)
        out["physics_rmse_minus_full"] = _rmse(sim_m, und)
    else:
        out["physics_rmse_minus_full"] = np.nan

    return out


def train_one(ns, seed, epochs, method_name, variant, dz_value):
    set_seed(seed)

    ns["Class"].Z = float(dz_value)
    ns["Class2"].Z = -float(dz_value)

    model = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)
    _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))

    if method_name == "original_plus_only":
        if variant == "original":
            loss_fn = ns["custom_loss_function"]
        elif variant == "m2m5":
            loss_fn = make_plus_m2m5_loss(ns)
        else:
            raise ValueError(f"Unsupported variant for method={method_name}: {variant}")
    elif method_name == "dual_plane_pm":
        if variant == "original":
            loss_fn = make_dual_plane_loss(ns)
        elif variant == "m2m5":
            loss_fn = make_dual_plane_m2m5_loss(ns)
        else:
            raise ValueError(f"Unsupported variant for method={method_name}: {variant}")
    else:
        raise ValueError(f"Unknown method: {method_name}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(ns["LR"])),
        loss=loss_fn,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="loss",
        factor=float(ns["LR_reduce_fac"]),
        patience=int(ns["LR_patiece"]),
        min_lr=1e-8,
        verbose=0,
    )
    minloss_cb = MinLossCheckpoint()

    hist = model.fit(
        x=ns["inputCNN"],
        y=ns["Ground_truth"],
        epochs=int(epochs),
        verbose=0,
        callbacks=[reduce_lr, minloss_cb],
    )
    observed_epochs = len(hist.history.get("loss", []))
    if observed_epochs != int(epochs):
        raise RuntimeError(
            f"Epoch mismatch for seed={seed}, method={method_name}, variant={variant}, dz={dz_value}: requested {int(epochs)} but trained {observed_epochs}."
        )

    minloss_cb.restore_best(model)

    dphase = tf.squeeze(model(ns["inputCNN"], training=False), axis=[0, -1]).numpy()
    ph0 = tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy()
    pred_phase = dphase + ph0

    metrics = evaluate_full(ns, pred_phase)
    metrics.update({
        "method": method_name,
        "variant": variant,
        "seed": int(seed),
        "epochs": int(epochs),
        "dz_used": float(dz_value),
        "dz_scale": float(dz_value) / float(ns["dz"]),
        "best_train_loss": float(minloss_cb.best_loss),
        "selected_epoch": int(minloss_cb.best_epoch if minloss_cb.best_epoch > 0 else epochs),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "final_train_loss": float(hist.history["loss"][-1]),
        "train_loss_history": list(hist.history["loss"]),
        "pred_phase": pred_phase,
    })
    return metrics


def summarize(df_runs):
    return (
        df_runs.groupby(["method", "variant", "dz_scale"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            physics_rmse_plus_full_mean=("physics_rmse_plus_full", "mean"),
            physics_rmse_minus_full_mean=("physics_rmse_minus_full", "mean"),
            best_train_loss_mean=("best_train_loss", "mean"),
            selected_epoch_mean=("selected_epoch", "mean"),
            configured_epochs_mean=("configured_epochs", "mean"),
            observed_epochs_mean=("observed_epochs", "mean"),
        )
    )


def pick_best_per_method(df_summary):
    rows = []
    for method in sorted(df_summary["method"].unique()):
        for variant in sorted(df_summary["variant"].unique()):
            sub = df_summary[(df_summary["method"] == method) & (df_summary["variant"] == variant)].copy()
            if sub.empty:
                continue
            sub = sub.sort_values(["phase_rmse_full_mean", "best_train_loss_mean"], ascending=[True, True])
            rows.append(sub.iloc[0].to_dict())
    return pd.DataFrame(rows)


def make_gt_ranking(df_summary):
    cols = [
        "method",
        "variant",
        "dz_scale",
        "phase_rmse_full_mean",
        "phase_rmse_full_std",
        "phase_ssim_full_mean",
        "physics_rmse_plus_full_mean",
        "physics_rmse_minus_full_mean",
        "best_train_loss_mean",
        "selected_epoch_mean",
    ]
    rank = df_summary[cols].copy()
    rank = rank.sort_values(
        ["phase_rmse_full_mean", "phase_ssim_full_mean", "best_train_loss_mean"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    rank.insert(0, "rank", np.arange(1, len(rank) + 1))
    return rank


def make_figure(df_runs, df_summary, sample_seed, out_png):
    labels = sorted(df_summary.assign(label=lambda x: x["method"] + "__" + x["variant"])["label"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: training loss at default dz for sample seed
    for label in labels:
        method, variant = label.split("__", 1)
        sub = df_runs[(df_runs["seed"] == sample_seed) & (df_runs["method"] == method) & (df_runs["variant"] == variant)]
        if sub.empty:
            continue
        row = sub.iloc[(sub["dz_scale"] - 1.0).abs().argsort().iloc[0]]
        axes[0, 0].plot(row["train_loss_history"], label=label)
    axes[0, 0].set_title("Training Loss (sample seed, dz~default)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    # Panel 2: RMSE vs dz
    for label in labels:
        method, variant = label.split("__", 1)
        sub = df_summary[(df_summary["method"] == method) & (df_summary["variant"] == variant)].sort_values("dz_scale")
        axes[0, 1].errorbar(
            sub["dz_scale"],
            sub["phase_rmse_full_mean"],
            yerr=sub["phase_rmse_full_std"].fillna(0.0),
            marker="o",
            capsize=4,
            label=label,
        )
    axes[0, 1].set_title("Full-phase RMSE vs dz scale")
    axes[0, 1].set_xlabel("dz scale")
    axes[0, 1].set_ylabel("Phase RMSE (full)")
    axes[0, 1].legend()

    # Panel 3: best-train-loss vs dz
    for label in labels:
        method, variant = label.split("__", 1)
        sub = df_summary[(df_summary["method"] == method) & (df_summary["variant"] == variant)].sort_values("dz_scale")
        axes[1, 0].plot(sub["dz_scale"], sub["best_train_loss_mean"], marker="o", label=label)
    axes[1, 0].set_title("Best training loss vs dz scale")
    axes[1, 0].set_xlabel("dz scale")
    axes[1, 0].set_ylabel("Best train loss")
    axes[1, 0].legend()

    # Panel 4: bar chart at default dz
    bar_rows = []
    for label in labels:
        method, variant = label.split("__", 1)
        sub = df_summary[(df_summary["method"] == method) & (df_summary["variant"] == variant)].copy()
        if sub.empty:
            continue
        row = sub.iloc[(sub["dz_scale"] - 1.0).abs().argsort().iloc[0]]
        bar_rows.append((label, float(row["phase_rmse_full_mean"]), float(row["phase_rmse_full_std"] if not pd.isna(row["phase_rmse_full_std"]) else 0.0)))

    if bar_rows:
        names = [x[0] for x in bar_rows]
        vals = [x[1] for x in bar_rows]
        errs = [x[2] for x in bar_rows]
        x = np.arange(len(names))
        axes[1, 1].bar(x, vals, yerr=errs, capsize=4)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(names, rotation=10)
    axes[1, 1].set_title("Full-phase RMSE at default dz")
    axes[1, 1].set_ylabel("Phase RMSE (full)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="scan2: loss-selected comparison for +dz vs ±dz over dz sweep")
    parser.add_argument("--notebook", default="Zero CNN.ipynb")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--dz-scales", default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3")
    parser.add_argument("--variant", choices=["original", "m2m5", "both"], default="original")
    parser.add_argument("--outdir", default="comparison/scan2")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
    os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)

    os.makedirs(args.outdir, exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dz_scales = [float(x.strip()) for x in args.dz_scales.split(",") if x.strip()]
    default_dz = float(ns["dz"])

    rows = []
    variants = ["original", "m2m5"] if args.variant == "both" else [args.variant]
    for sd in seeds:
        for sc in dz_scales:
            dz_val = default_dz * sc
            for variant in variants:
                rows.append(train_one(ns, sd, args.epochs, "original_plus_only", variant, dz_val))
                rows.append(train_one(ns, sd, args.epochs, "dual_plane_pm", variant, dz_val))

    df_runs = pd.DataFrame(rows)
    df_summary = summarize(df_runs)
    df_best = pick_best_per_method(df_summary)
    df_rank = make_gt_ranking(df_summary)

    runs_csv = os.path.join(args.outdir, "scan2_per_run_metrics.csv")
    summary_csv = os.path.join(args.outdir, "scan2_metrics_summary.csv")
    best_csv = os.path.join(args.outdir, "scan2_best_by_method.csv")
    rank_csv = os.path.join(args.outdir, "scan2_ground_truth_ranking.csv")

    df_runs.drop(columns=["train_loss_history", "pred_phase"]).to_csv(runs_csv, index=False)
    df_summary.to_csv(summary_csv, index=False)
    df_best.to_csv(best_csv, index=False)
    df_rank.to_csv(rank_csv, index=False)

    fig_path = os.path.join(args.outdir, "scan2_comparison_figure.png")
    make_figure(df_runs, df_summary, sample_seed=seeds[0], out_png=fig_path)

    report_path = os.path.join(args.outdir, "scan2_comparison_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# scan2 Comparison Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Protocol\n")
        f.write("- Checkpoint selection: minimum training loss (not validation RMSE).\n")
        f.write(f"- Variants: `{','.join(variants)}`\n")
        f.write("- Methods compared:\n")
        f.write("  - `original_plus_only`: original +dz-only physics loss.\n")
        f.write("  - `dual_plane_pm`: +dz and -dz physics loss combined.\n")
        f.write("- dz sweep: both methods run at each dz scale.\n")
        f.write("- Final evaluation: full `PHASE.csv` metrics (phase RMSE/SSIM) and full physics RMSE.\n\n")

        f.write("## Run Settings\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- dz_scales: `{args.dz_scales}`\n")
        f.write(f"- default dz: `{default_dz}`\n\n")

        f.write("## Best dz Per Method (by lowest mean full-phase RMSE)\n\n")
        f.write("```text\n")
        f.write(df_best.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Full Summary Table\n\n")
        f.write("```text\n")
        f.write(df_summary.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Ground-Truth Ranking (Primary: lowest phase_rmse_full_mean)\n\n")
        f.write("```text\n")
        f.write(df_rank.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Direct Comparison at Each Variant's Best dz\n")
        for variant in variants:
            b = df_best[df_best["variant"] == variant]
            if set(b["method"].tolist()) == {"original_plus_only", "dual_plane_pm"}:
                bb = b.set_index("method")
                rmse_orig = float(bb.loc["original_plus_only", "phase_rmse_full_mean"])
                rmse_dual = float(bb.loc["dual_plane_pm", "phase_rmse_full_mean"])
                delta_pct = (rmse_dual - rmse_orig) / rmse_orig * 100.0 if rmse_orig != 0 else np.nan
                f.write(f"- variant={variant}: dual_plane_pm vs original_plus_only: `{delta_pct:.2f}%` (negative is better)\n")
        f.write("\n")

        f.write("## Artifacts\n")
        f.write(f"- per-run metrics: `{runs_csv}`\n")
        f.write(f"- summary metrics: `{summary_csv}`\n")
        f.write(f"- best by method: `{best_csv}`\n")
        f.write(f"- ground-truth ranking: `{rank_csv}`\n")
        f.write(f"- figure: `{fig_path}`\n")
        f.write(f"- report: `{report_path}`\n")

    print("scan2 completed")
    print("per-run:", runs_csv)
    print("summary:", summary_csv)
    print("best:", best_csv)
    print("gt ranking:", rank_csv)
    print("figure:", fig_path)
    print("report:", report_path)


if __name__ == "__main__":
    main()
