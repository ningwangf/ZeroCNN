#!/usr/bin/env python3
import argparse
import json
import os
import random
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


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _ssim(a, b):
    dr = float(np.max(b) - np.min(b))
    dr = dr if dr > 0 else 1.0
    return float(ssim(a, b, data_range=dr))


def region_slices(H, W):
    val = (slice(0, H // 2), slice(0, W // 2))
    test = (slice(H // 2, H), slice(W // 2, W))
    return val, test


def load_notebook_runtime(nb_path: str):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    ns = {}
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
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


def make_v2_loss(ns, w_data=1.0, w_tv=1e-4, w_dual=0.5, w_norm=0.2):
    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32) if ns.get("_und_arr") is not None else None

    def forward_plus(ph):
        y = getattr(ns["Class"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        y = tf.math.real(tf.cast(y, tf.complex64))
        return y

    def forward_minus(ph):
        y = getattr(ns["Class2"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        y = tf.math.real(tf.cast(y, tf.complex64))
        return y

    def zscore(x):
        x = tf.cast(x, tf.float32)
        mu = tf.reduce_mean(x)
        sd = tf.math.reduce_std(x)
        return (x - mu) / (sd + 1e-6)

    def loss_v2(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0

        sim_p = forward_plus(ph)
        data_term = tf.reduce_mean(tf.math.squared_difference(sim_p, up))
        norm_term = tf.reduce_mean(tf.math.squared_difference(zscore(sim_p), zscore(up)))
        tv_term = tf.reduce_mean(tf.image.total_variation(ph[tf.newaxis, ..., tf.newaxis]))

        dual_term = 0.0
        if und is not None:
            sim_m = forward_minus(ph)
            dual_term = tf.reduce_mean(tf.math.squared_difference(sim_m, und))

        return (
            float(w_data) * data_term
            + float(w_tv) * tv_term
            + float(w_dual) * dual_term
            + float(w_norm) * norm_term
        )

    return loss_v2


class BestValPhaseCallback(tf.keras.callbacks.Callback):
    def __init__(self, input_cnn, true_phase, val_slice, min_select_epoch=1):
        super().__init__()
        self.input_cnn = input_cnn
        self.true_phase = true_phase
        self.val_slice = val_slice
        self.min_select_epoch = int(min_select_epoch)
        self.best_weights = None
        self.best_val_rmse = np.inf
        self.best_epoch = -1
        self.val_rmse_history = []

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model(self.input_cnn, training=False)
        pred = tf.squeeze(pred, axis=[0, -1]).numpy()
        ph0 = tf.squeeze(self.input_cnn, axis=[0, -1]).numpy()
        recon = pred + ph0
        ys, xs = self.val_slice
        rmse = _rmse(recon[ys, xs], self.true_phase[ys, xs])
        self.val_rmse_history.append(rmse)

        if (int(epoch) + 1) < self.min_select_epoch:
            return
        if rmse < self.best_val_rmse:
            self.best_val_rmse = rmse
            self.best_epoch = int(epoch) + 1
            self.best_weights = self.model.get_weights()

    def restore_best(self, model):
        if self.best_weights is not None:
            model.set_weights(self.best_weights)


def evaluate_phase(ns, pred_phase, test_slice):
    gt = np.array(ns["true_phase"])
    up = np.array(ns["up"])
    ys, xs = test_slice

    sim_p = _simulate_intensity(ns, pred_phase, use_minus=False)

    out = {
        "phase_rmse_full": _rmse(pred_phase, gt),
        "phase_ssim_full": _ssim(pred_phase, gt),
        "physics_rmse_full": _rmse(sim_p, up),
        "phase_rmse_test": _rmse(pred_phase[ys, xs], gt[ys, xs]),
        "phase_ssim_test": _ssim(pred_phase[ys, xs], gt[ys, xs]),
        "physics_rmse_test": _rmse(sim_p[ys, xs], up[ys, xs]),
    }

    if ns.get("_und_arr") is not None:
        und = np.array(ns["_und_arr"])
        sim_m = _simulate_intensity(ns, pred_phase, use_minus=True)
        out["physics_rmse_minus_test"] = _rmse(sim_m[ys, xs], und[ys, xs])
    else:
        out["physics_rmse_minus_test"] = np.nan

    return out


def train_one(ns, seed, epochs, loss_fn, select_best=True, min_select_epoch=1):
    set_seed(seed)

    true_phase = np.array(ns["true_phase"])
    H, W = true_phase.shape
    val_slice, test_slice = region_slices(H, W)

    model = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)
    _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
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
    val_cb = BestValPhaseCallback(ns["inputCNN"], true_phase, val_slice, min_select_epoch=min_select_epoch)

    hist = model.fit(
        x=ns["inputCNN"],
        y=ns["Ground_truth"],
        epochs=epochs,
        verbose=0,
        callbacks=[reduce_lr, val_cb],
    )

    if select_best:
        val_cb.restore_best(model)
        selected_epoch = val_cb.best_epoch if val_cb.best_epoch > 0 else epochs
    else:
        selected_epoch = epochs

    dphase = tf.squeeze(model(ns["inputCNN"], training=False), axis=[0, -1]).numpy()
    ph0 = tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy()
    pred_phase = dphase + ph0

    metrics = evaluate_phase(ns, pred_phase, test_slice)
    metrics.update({
        "final_train_loss": float(hist.history["loss"][-1]),
        "selected_epoch": int(selected_epoch),
        "best_val_rmse": float(val_cb.best_val_rmse),
        "seed": int(seed),
        "train_loss_history": list(hist.history["loss"]),
        "val_rmse_history": list(val_cb.val_rmse_history),
        "pred_phase": pred_phase,
    })
    return metrics


def tie_prior_baseline(ns, seed):
    true_phase = np.array(ns["true_phase"])
    H, W = true_phase.shape
    _, test_slice = region_slices(H, W)
    pred_phase = np.array(tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy())

    metrics = evaluate_phase(ns, pred_phase, test_slice)
    metrics.update({
        "final_train_loss": np.nan,
        "selected_epoch": 0,
        "best_val_rmse": np.nan,
        "seed": int(seed),
        "train_loss_history": [],
        "val_rmse_history": [],
        "pred_phase": pred_phase,
    })
    return metrics


def summarize_table(df):
    return (
        df.groupby("method", as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_test_mean=("phase_rmse_test", "mean"),
            phase_rmse_test_std=("phase_rmse_test", "std"),
            phase_ssim_test_mean=("phase_ssim_test", "mean"),
            phase_ssim_test_std=("phase_ssim_test", "std"),
            physics_rmse_test_mean=("physics_rmse_test", "mean"),
            physics_rmse_test_std=("physics_rmse_test", "std"),
            selected_epoch_mean=("selected_epoch", "mean"),
        )
    )


def build_outputs(out_dir, df_runs, df_candidates, payload):
    os.makedirs(out_dir, exist_ok=True)

    per_seed_csv = os.path.join(out_dir, "method_v2_per_seed_metrics.csv")
    df_runs.drop(columns=["train_loss_history", "val_rmse_history", "pred_phase"]).to_csv(per_seed_csv, index=False)

    candidate_csv = os.path.join(out_dir, "method_v2_candidate_metrics.csv")
    df_candidates.drop(columns=["train_loss_history", "val_rmse_history", "pred_phase"]).to_csv(candidate_csv, index=False)

    agg = summarize_table(df_runs)
    agg_csv = os.path.join(out_dir, "method_v2_metrics_comparison.csv")
    agg.to_csv(agg_csv, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes[0, 0].plot(payload["original_loss"], label="Original train loss")
    axes[0, 0].plot(payload["v2_loss"], label=f"V2 train loss ({payload['v2_label']})")
    axes[0, 0].set_title("Training Loss (seed example)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(payload["v2_val"], color="tab:orange")
    axes[0, 1].set_title("V2 Validation RMSE (disjoint val region)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("RMSE")

    m = agg.set_index("method")
    order = [x for x in ["tie_prior", "original_final_epoch", "original_best_val", "v2_best"] if x in m.index]
    box_data = [df_runs[df_runs["method"] == name]["phase_rmse_test"].values for name in order]
    axes[1, 0].boxplot(box_data, labels=order)
    axes[1, 0].set_title("Test Region Phase RMSE Across Seeds")
    axes[1, 0].set_ylabel("RMSE")
    axes[1, 0].tick_params(axis="x", rotation=15)

    vals = [float(m.loc[n, "phase_rmse_test_mean"]) for n in order]
    errs = [0.0 if np.isnan(m.loc[n, "phase_rmse_test_std"]) else float(m.loc[n, "phase_rmse_test_std"]) for n in order]
    x = np.arange(len(order))
    axes[1, 1].bar(x, vals, yerr=errs, capsize=4)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(order, rotation=15)
    axes[1, 1].set_title("Mean Test RMSE (± std)")

    fig.tight_layout()
    fig_path = os.path.join(out_dir, "method_v2_comparison_figure.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    report_path = os.path.join(out_dir, "method_v2_comparison_report.md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Method V2 Comparison Report\n\n")
        f.write(f"Generated: {now}\n\n")
        f.write("## V2 Definition\n")
        f.write("- Merged objective: data-consistent + TV regularization + dual-plane + normalized term\n")
        f.write("- dz tuned per-seed by validation RMSE across provided dz scale candidates\n\n")
        f.write("## Aggregate Metrics (Test Region)\n\n```text\n")
        f.write(agg.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Candidate dz Sweep (Per Seed)\n")
        f.write(f"- Saved to `{candidate_csv}`\n\n")

        m = agg.set_index("method")
        if "v2_best" in m.index and "original_best_val" in m.index:
            vb = m.loc["v2_best"]
            ob = m.loc["original_best_val"]
            d_rmse = (vb["phase_rmse_test_mean"] - ob["phase_rmse_test_mean"]) / ob["phase_rmse_test_mean"] * 100.0 if ob["phase_rmse_test_mean"] != 0 else np.nan
            d_ssim = (vb["phase_ssim_test_mean"] - ob["phase_ssim_test_mean"]) / ob["phase_ssim_test_mean"] * 100.0 if ob["phase_ssim_test_mean"] != 0 else np.nan
            d_phys = (vb["physics_rmse_test_mean"] - ob["physics_rmse_test_mean"]) / ob["physics_rmse_test_mean"] * 100.0 if ob["physics_rmse_test_mean"] != 0 else np.nan
            f.write("## V2 vs Original-BestVal\n")
            f.write(f"- phase_rmse_test: {d_rmse:.2f}% (negative is better)\n")
            f.write(f"- phase_ssim_test: {d_ssim:.2f}% (positive is better)\n")
            f.write(f"- physics_rmse_test: {d_phys:.2f}% (negative is better)\n\n")

        f.write("## Output Artifacts\n")
        f.write(f"- Aggregate CSV: `{agg_csv}`\n")
        f.write(f"- Per-seed selected CSV: `{per_seed_csv}`\n")
        f.write(f"- Per-candidate CSV: `{candidate_csv}`\n")
        f.write(f"- Figure: `{fig_path}`\n")
        f.write(f"- Report: `{report_path}`\n")

    return agg_csv, per_seed_csv, candidate_csv, fig_path, report_path


def main():
    parser = argparse.ArgumentParser(description="Run merged v2 method and compare with original.")
    parser.add_argument("--notebook", default="Zero CNN.ipynb")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--min-select-epoch", type=int, default=20)
    parser.add_argument("--dz-scales", default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3")
    parser.add_argument("--w-data", type=float, default=1.0)
    parser.add_argument("--w-tv", type=float, default=1e-4)
    parser.add_argument("--w-dual", type=float, default=0.5)
    parser.add_argument("--w-norm", type=float, default=0.2)
    parser.add_argument("--outdir", default="comparison/method_v2")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
    os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dz_scales = [float(x.strip()) for x in args.dz_scales.split(",") if x.strip()]
    default_dz = float(ns["dz"])

    rows = []
    candidate_rows = []
    payload = None

    for seed in seeds:
        tie = tie_prior_baseline(ns, seed)
        tie["method"] = "tie_prior"
        tie["dz_used"] = default_dz
        rows.append(tie)

        orig_final = train_one(
            ns,
            seed=seed,
            epochs=args.epochs,
            loss_fn=ns["custom_loss_function"],
            select_best=False,
            min_select_epoch=args.min_select_epoch,
        )
        orig_final["method"] = "original_final_epoch"
        orig_final["dz_used"] = default_dz
        rows.append(orig_final)

        orig_best = train_one(
            ns,
            seed=seed,
            epochs=args.epochs,
            loss_fn=ns["custom_loss_function"],
            select_best=True,
            min_select_epoch=args.min_select_epoch,
        )
        orig_best["method"] = "original_best_val"
        orig_best["dz_used"] = default_dz
        rows.append(orig_best)

        best_candidate = None
        for sc in dz_scales:
            dz_val = default_dz * sc
            ns["Class"].Z = dz_val
            ns["Class2"].Z = -dz_val

            v2_loss = make_v2_loss(
                ns,
                w_data=args.w_data,
                w_tv=args.w_tv,
                w_dual=args.w_dual,
                w_norm=args.w_norm,
            )

            cand = train_one(
                ns,
                seed=seed,
                epochs=args.epochs,
                loss_fn=v2_loss,
                select_best=True,
                min_select_epoch=args.min_select_epoch,
            )
            cand["method"] = f"v2_candidate_dz_x{sc:g}"
            cand["dz_used"] = dz_val
            candidate_rows.append(cand)

            if best_candidate is None or cand["best_val_rmse"] < best_candidate["best_val_rmse"]:
                best_candidate = cand

        # Restore default dz after sweep.
        ns["Class"].Z = default_dz
        ns["Class2"].Z = -default_dz

        selected = dict(best_candidate)
        selected["method"] = "v2_best"
        rows.append(selected)

        if payload is None:
            payload = {
                "original_loss": orig_final["train_loss_history"],
                "v2_loss": selected["train_loss_history"],
                "v2_val": selected["val_rmse_history"],
                "v2_label": f"dz={selected['dz_used']:.3e}",
            }

    df_runs = pd.DataFrame(rows)
    df_candidates = pd.DataFrame(candidate_rows)

    agg_csv, per_seed_csv, candidate_csv, fig_path, report_path = build_outputs(
        args.outdir,
        df_runs,
        df_candidates,
        payload,
    )

    print("V2 comparison completed.")
    print("Aggregate metrics:", agg_csv)
    print("Per-seed selected metrics:", per_seed_csv)
    print("Per-candidate metrics:", candidate_csv)
    print("Figure:", fig_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
