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
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _ssim(a, b):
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
    ]
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError(f"Missing required runtime symbols from notebook: {missing}")

    # Optional UndZ support for method-4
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


def make_method_loss(ns, method_id: int):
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

    def loss_method2(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim = forward_plus(ph)
        return tf.reduce_mean(tf.math.squared_difference(sim, up))

    def loss_method3(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim = forward_plus(ph)
        data_term = tf.reduce_mean(tf.math.squared_difference(sim, up))
        tv = tf.reduce_mean(tf.image.total_variation(ph[tf.newaxis, ..., tf.newaxis]))
        return data_term + 1e-4 * tv

    def loss_method4(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim_p = forward_plus(ph)
        loss = tf.reduce_mean(tf.math.squared_difference(sim_p, up))
        if und is not None:
            sim_m = forward_minus(ph)
            loss = loss + tf.reduce_mean(tf.math.squared_difference(sim_m, und))
        return loss

    def loss_method5(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim = forward_plus(ph)
        return tf.reduce_mean(tf.math.squared_difference(zscore(sim), zscore(up)))

    def loss_method7(_ground_truth, model_output):
        # Hybrid objective: Method2 data fidelity + Method5 normalized fidelity.
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim = forward_plus(ph)
        loss_m2 = tf.reduce_mean(tf.math.squared_difference(sim, up))
        loss_m5 = tf.reduce_mean(tf.math.squared_difference(zscore(sim), zscore(up)))
        return loss_m2 + 0.5 * loss_m5

    if method_id == 2:
        return loss_method2
    if method_id == 3:
        return loss_method3
    if method_id == 4:
        return loss_method4
    if method_id == 5:
        return loss_method5
    if method_id == 7:
        return loss_method7
    raise ValueError(f"Unsupported method id: {method_id}")


def make_method7_dual_loss(ns):
    if ns.get("_und_arr") is None:
        raise RuntimeError("Method7 dual case requires UndZ data.")

    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32)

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

    def loss_method7_dual(_ground_truth, model_output):
        phase_pred = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32)
        ph = phase_pred + ph0
        sim_p = forward_plus(ph)
        sim_m = forward_minus(ph)
        loss_data = tf.reduce_mean(tf.math.squared_difference(sim_p, up))
        loss_data += tf.reduce_mean(tf.math.squared_difference(sim_m, und))
        loss_norm = tf.reduce_mean(tf.math.squared_difference(zscore(sim_p), zscore(up)))
        loss_norm += tf.reduce_mean(tf.math.squared_difference(zscore(sim_m), zscore(und)))
        return loss_data + 0.5 * loss_norm

    return loss_method7_dual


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

    sim = _simulate_intensity(ns, pred_phase, use_minus=False)

    out = {
        "phase_rmse_full": _rmse(pred_phase, gt),
        "phase_ssim_full": _ssim(pred_phase, gt),
        "physics_rmse_full": _rmse(sim, up),
    }

    if ns.get("_und_arr") is not None:
        und = np.array(ns["_und_arr"])
        sim_m = _simulate_intensity(ns, pred_phase, use_minus=True)
        out["physics_rmse_minus_full"] = _rmse(sim_m, und)
    else:
        out["physics_rmse_minus_full"] = np.nan

    return out


def train_one(ns, seed, epochs, loss_fn, select_best=True, min_select_epoch=1):
    set_seed(seed)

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
    minloss_cb = MinLossCheckpoint()

    hist = model.fit(
        x=ns["inputCNN"],
        y=ns["Ground_truth"],
        epochs=epochs,
        verbose=0,
        callbacks=[reduce_lr, minloss_cb],
    )
    observed_epochs = len(hist.history.get("loss", []))
    if observed_epochs != int(epochs):
        raise RuntimeError(
            f"Epoch mismatch for seed={seed}: requested {int(epochs)} but trained {observed_epochs}."
        )

    if select_best:
        minloss_cb.restore_best(model)
        selected_epoch = minloss_cb.best_epoch if minloss_cb.best_epoch > 0 else epochs
    else:
        selected_epoch = epochs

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
    return (
        df.groupby("method", as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            phase_ssim_full_std=("phase_ssim_full", "std"),
            physics_rmse_full_mean=("physics_rmse_full", "mean"),
            physics_rmse_full_std=("physics_rmse_full", "std"),
            physics_rmse_minus_full_mean=("physics_rmse_minus_full", "mean"),
            best_train_loss_mean=("best_train_loss", "mean"),
            selected_epoch_mean=("selected_epoch", "mean"),
            configured_epochs_mean=("configured_epochs", "mean"),
            observed_epochs_mean=("observed_epochs", "mean"),
        )
    )


def method_desc(method_id: int) -> str:
    return {
        2: "Complex-consistent data loss (explicit real-part handling before MSE)",
        3: "Method-2 plus TV phase regularization",
        4: "Dual-plane physics loss (+dz and -dz, if UndZ exists)",
        5: "Normalized (z-scored) physics data term for scale robustness",
        6: "dz sweep: compare default dz against scaled dz values using same training protocol",
        7: "Hybrid objective (Method2 + 0.5*Method5) with dz sweep, reported in two cases: single-plane and dual-plane",
    }[method_id]


def write_method_outputs(base_outdir, method_id, df_runs, payload, requested_epochs):
    out_dir = os.path.join(base_outdir, f"method{method_id}")
    os.makedirs(out_dir, exist_ok=True)

    per_seed_csv = os.path.join(out_dir, f"method{method_id}_per_seed_metrics.csv")
    df_runs.drop(columns=["train_loss_history", "val_rmse_history", "pred_phase"]).to_csv(per_seed_csv, index=False)

    agg = summarize_table(df_runs)
    agg_csv = os.path.join(out_dir, f"method{method_id}_metrics_comparison.csv")
    agg.to_csv(agg_csv, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    axes[0, 0].plot(payload["original_loss"], label="Original train loss")
    axes[0, 0].plot(payload["method_loss"], label=payload.get("method_label", f"Method{method_id} train loss"))
    axes[0, 0].set_title("Training Loss (seed example)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(payload["method_loss"], color="tab:orange")
    axes[0, 1].set_title(f"Method{method_id} Training Loss (min-loss selection)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")

    m = agg.set_index("method")
    preferred = ["tie_prior", "original_min_loss_selected"]
    methods = [x for x in preferred if x in m.index]
    methods += [x for x in m.index if x not in methods]
    box_data = [df_runs[df_runs["method"] == m]["phase_rmse_full"].values for m in methods]
    axes[1, 0].boxplot(box_data, labels=methods)
    axes[1, 0].set_title("Full-GT Phase RMSE Across Seeds")
    axes[1, 0].set_ylabel("RMSE")
    axes[1, 0].tick_params(axis="x", rotation=15)

    vals = [float(m.loc[n, "phase_rmse_full_mean"]) for n in methods]
    errs = [0.0 if np.isnan(m.loc[n, "phase_rmse_full_std"]) else float(m.loc[n, "phase_rmse_full_std"]) for n in methods]
    x = np.arange(len(methods))
    axes[1, 1].bar(x, vals, yerr=errs, capsize=4)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(methods, rotation=15)
    axes[1, 1].set_title("Mean Full-GT RMSE (± std)")

    fig.suptitle(f"Method{method_id} comparison (configured epochs={int(requested_epochs)})")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, f"method{method_id}_comparison_figure.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    report_path = os.path.join(out_dir, f"method{method_id}_comparison_report.md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Method-{method_id} Comparison Report\n\n")
        f.write(f"Generated: {now}\n\n")
        f.write("## Method Definition\n")
        f.write(f"- {method_desc(method_id)}\n\n")
        f.write("## Evaluation Protocol\n")
        f.write("- Multi-seed runs for stability\n")
        f.write("- Model selection by minimum training loss only\n")
        f.write("- Final comparison by full ground-truth metrics\n")
        f.write("- Includes TIE-prior baseline\n\n")
        f.write(f"- Configured training epochs: `{int(requested_epochs)}`\n\n")
        f.write("`selected_epoch` is the min-loss checkpoint and can be lower than configured epochs.\n\n")
        f.write("## Aggregate Metrics (Full Ground Truth)\n\n```text\n")
        f.write(agg.to_string(index=False))
        f.write("\n```\n\n")

        candidate_methods = [x for x in m.index if x not in {"tie_prior", "original_min_loss_selected"}]
        if "original_min_loss_selected" in m.index and candidate_methods:
            f.write("## Methods vs Original-MinLoss (Full-GT Mean)\n")
            o = m.loc["original_min_loss_selected"]
            for cname in candidate_methods:
                mm = m.loc[cname]
                d_rmse = (mm["phase_rmse_full_mean"] - o["phase_rmse_full_mean"]) / o["phase_rmse_full_mean"] * 100.0 if o["phase_rmse_full_mean"] != 0 else np.nan
                d_ssim = (mm["phase_ssim_full_mean"] - o["phase_ssim_full_mean"]) / o["phase_ssim_full_mean"] * 100.0 if o["phase_ssim_full_mean"] != 0 else np.nan
                d_phys = (mm["physics_rmse_full_mean"] - o["physics_rmse_full_mean"]) / o["physics_rmse_full_mean"] * 100.0 if o["physics_rmse_full_mean"] != 0 else np.nan
                f.write(f"- {cname}: phase_rmse_full {d_rmse:.2f}%, phase_ssim_full {d_ssim:.2f}%, physics_rmse_full {d_phys:.2f}%\n")
            f.write("\n")

        f.write("## Output Artifacts\n")
        f.write(f"- Aggregate CSV: `{agg_csv}`\n")
        f.write(f"- Per-seed CSV: `{per_seed_csv}`\n")
        f.write(f"- Figure: `{fig_path}`\n")
        f.write(f"- Report: `{report_path}`\n")

    return {
        "method": f"method{method_id}",
        "out_dir": out_dir,
        "agg_csv": agg_csv,
        "per_seed_csv": per_seed_csv,
        "figure": fig_path,
        "report": report_path,
    }


def write_master_summary(base_outdir, summaries):
    rows = []
    for s in summaries:
        df = pd.read_csv(s["agg_csv"])
        for _, r in df.iterrows():
            rows.append({
                "comparison": s["method"],
                **r.to_dict(),
            })

    all_df = pd.DataFrame(rows)
    all_csv = os.path.join(base_outdir, "methods2to5_all_metrics_summary.csv")
    all_df.to_csv(all_csv, index=False)

    report = os.path.join(base_outdir, "methods2to5_master_report.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("# Methods Comparison Master Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Included Methods\n")
        for s in summaries:
            mid = int(str(s["method"]).replace("method", ""))
            f.write(f"- Method{mid}: {method_desc(mid)}\n")
        f.write("\n")
        f.write("## Aggregate Table (all methods)\n\n```text\n")
        f.write(all_df.to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Per-Method Artifacts\n")
        for s in summaries:
            f.write(f"- {s['method']}:\n")
            f.write(f"  - `{s['agg_csv']}`\n")
            f.write(f"  - `{s['per_seed_csv']}`\n")
            f.write(f"  - `{s['figure']}`\n")
            f.write(f"  - `{s['report']}`\n")

    return all_csv, report


def main():
    parser = argparse.ArgumentParser(description="Run methods 2-7 comparisons with min-loss model selection.")
    parser.add_argument("--notebook", default="Zero CNN.ipynb")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--methods", default="2,3,4,5,6,7")
    parser.add_argument("--outdir", default="comparison")
    parser.add_argument(
        "--dz-scales",
        default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3",
        help="Comma-separated scales for default dz used by methods 6/7.",
    )
    parser.add_argument(
        "--min-select-epoch",
        type=int,
        default=1,
        help="Compatibility arg (unused; model selection is min-loss).",
    )
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
    os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    methods = [int(x.strip()) for x in args.methods.split(",") if x.strip()]
    for mid in methods:
        if mid not in {2, 3, 4, 5, 6, 7}:
            raise ValueError(f"Unsupported method id in --methods: {mid}. Allowed: 2,3,4,5,6,7")
    dz_scales = [float(x.strip()) for x in args.dz_scales.split(",") if x.strip()]

    summaries = []

    for mid in methods:
        rows = []
        payload = None

        for sd in seeds:
            tie = tie_prior_baseline(ns, sd, args.epochs)
            tie["method"] = "tie_prior"
            rows.append(tie)

            orig_best = train_one(
                ns,
                seed=sd,
                epochs=args.epochs,
                loss_fn=ns["custom_loss_function"],
                select_best=True,
                min_select_epoch=args.min_select_epoch,
            )
            orig_best["method"] = "original_min_loss_selected"
            rows.append(orig_best)

            if mid in {6, 7}:
                default_dz = float(ns["dz"])
                chosen_payload = None
                for sc in dz_scales:
                    dz_val = default_dz * sc
                    ns["Class"].Z = dz_val
                    ns["Class2"].Z = -dz_val
                    if mid == 6:
                        label = f"method6_dz_x{sc:g}"
                        mres = train_one(
                            ns,
                            seed=sd,
                            epochs=args.epochs,
                            loss_fn=ns["custom_loss_function"],
                            select_best=True,
                            min_select_epoch=args.min_select_epoch,
                        )
                        mres["method"] = label
                        mres["dz_used"] = dz_val
                        rows.append(mres)
                        if chosen_payload is None and abs(sc - 1.0) > 1e-12:
                            chosen_payload = (label, mres)
                    else:
                        label_sp = f"method7_single_dz_x{sc:g}"
                        mres_sp = train_one(
                            ns,
                            seed=sd,
                            epochs=args.epochs,
                            loss_fn=make_method_loss(ns, 7),
                            select_best=True,
                            min_select_epoch=args.min_select_epoch,
                        )
                        mres_sp["method"] = label_sp
                        mres_sp["dz_used"] = dz_val
                        rows.append(mres_sp)

                        if ns.get("_und_arr") is not None:
                            label_dp = f"method7_dual_dz_x{sc:g}"
                            mres_dp = train_one(
                                ns,
                                seed=sd,
                                epochs=args.epochs,
                                loss_fn=make_method7_dual_loss(ns),
                                select_best=True,
                                min_select_epoch=args.min_select_epoch,
                            )
                            mres_dp["method"] = label_dp
                            mres_dp["dz_used"] = dz_val
                            rows.append(mres_dp)
                            if chosen_payload is None and abs(sc - 1.0) > 1e-12:
                                chosen_payload = (label_dp, mres_dp)
                        elif chosen_payload is None and abs(sc - 1.0) > 1e-12:
                            chosen_payload = (label_sp, mres_sp)
                ns["Class"].Z = default_dz
                ns["Class2"].Z = -default_dz
                if payload is None:
                    if chosen_payload is None:
                        if mid == 6:
                            chosen_payload = ("method6_dz_x1", mres)
                        else:
                            chosen_payload = ("method7_single_dz_x1", mres_sp)
                    payload = {
                        "original_loss": orig_best["train_loss_history"],
                        "method_loss": chosen_payload[1]["train_loss_history"],
                        "method_label": chosen_payload[0] + " train loss",
                    }
            else:
                m_loss = make_method_loss(ns, mid)
                mres = train_one(
                    ns,
                    seed=sd,
                    epochs=args.epochs,
                    loss_fn=m_loss,
                    select_best=True,
                    min_select_epoch=args.min_select_epoch,
                )
                mres["method"] = f"method{mid}"
                rows.append(mres)

                if payload is None:
                    payload = {
                        "original_loss": orig_best["train_loss_history"],
                        "method_loss": mres["train_loss_history"],
                    }

        df = pd.DataFrame(rows)
        summaries.append(write_method_outputs(args.outdir, mid, df, payload, args.epochs))

    all_csv, master_report = write_master_summary(args.outdir, summaries)

    print("All comparisons completed.")
    print("Master summary CSV:", all_csv)
    print("Master report:", master_report)
    for s in summaries:
        print("-", s["method"], s["report"])


if __name__ == "__main__":
    main()
