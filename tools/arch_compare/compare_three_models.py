#!/usr/bin/env python3
import argparse
import json
import os
import random
import re
import time
import traceback
from datetime import datetime
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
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
        "dz",
    ]
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError(f"Missing required runtime symbols from notebook: {missing}")
    return ns


def _simulate_intensity(ns, phase):
    sim = getattr(ns["Class"], ns["Phys_model_type"])(phase, ns["amp"], NA=ns["NA"])
    sim = np.array(sim)
    if np.iscomplexobj(sim):
        sim = np.real(sim)
    return sim


def evaluate_phase(ns, pred_phase):
    gt = np.array(ns["true_phase"])
    up = np.array(ns["up"])
    sim = _simulate_intensity(ns, pred_phase)
    return {
        "phase_rmse_full": _rmse(pred_phase, gt),
        "phase_ssim_full": _ssim(pred_phase, gt),
        "physics_rmse_full": _rmse(sim, up),
    }


def invert_tensor(x: tf.Tensor) -> tf.Tensor:
    xmin = tf.reduce_min(x, axis=[1, 2, 3], keepdims=True)
    xmax = tf.reduce_max(x, axis=[1, 2, 3], keepdims=True)
    return xmax + xmin - x


class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attn = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // max(1, num_heads), dropout=dropout)
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="gelu"),
            tf.keras.layers.Dense(embed_dim),
        ])
        self.do = tf.keras.layers.Dropout(dropout)

    def call(self, x, training=False):
        h = self.ln1(x)
        h = self.attn(h, h, training=training)
        x = x + self.do(h, training=training)
        h2 = self.ln2(x)
        h2 = self.ffn(h2, training=training)
        return x + self.do(h2, training=training)


class TransformerPreUNet(tf.keras.Model):
    def __init__(self, ns, embed_dim=32, num_heads=4, ff_dim=64, depth=2, patch_size=32):
        super().__init__()
        in_ch = int(ns["inputCNN"].shape[-1])
        self.patch_size = int(max(1, patch_size))
        # Patchify first to keep attention sequence length tractable.
        self.to_embed = tf.keras.layers.Conv2D(
            embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding="same",
        )
        self.blocks = [TransformerBlock(embed_dim, num_heads, ff_dim) for _ in range(depth)]
        self.post_attn = tf.keras.layers.Conv2D(embed_dim, 1, padding="same")
        self.to_unet = tf.keras.layers.Conv2D(in_ch, 1, padding="same")
        self.unet = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)

    def call(self, x, training=False):
        h = self.to_embed(x, training=training)  # B,H,W,Ce
        shp = tf.shape(h)
        b, hh, ww, cc = shp[0], shp[1], shp[2], shp[3]
        t = tf.reshape(h, [b, hh * ww, cc])
        for blk in self.blocks:
            t = blk(t, training=training)
        h2 = tf.reshape(t, [b, hh, ww, cc])
        h2 = self.post_attn(h2, training=training)
        # Restore to full resolution before U-Net head.
        target_hw = tf.shape(x)[1:3]
        h2 = tf.image.resize(h2, size=target_hw, method="bilinear")
        x2 = self.to_unet(h2, training=training)
        return self.unet(x2, training=training)


def build_model(ns, model_name: str, t_embed: int, t_heads: int, t_ff: int, t_depth: int, t_patch: int):
    if model_name in {"baseline_unet", "inverse_consistency_unet"}:
        model = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)
        _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
        return model
    if model_name == "transformer_unet":
        model = TransformerPreUNet(
            ns,
            embed_dim=t_embed,
            num_heads=t_heads,
            ff_dim=t_ff,
            depth=t_depth,
            patch_size=t_patch,
        )
        _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
        return model
    raise ValueError(f"Unknown model name: {model_name}")


def maybe_reduce_lr(optimizer, best_loss, bad_epochs, current_loss, factor, patience):
    lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
    if current_loss < best_loss - 1e-12:
        return current_loss, 0, lr
    bad_epochs += 1
    if bad_epochs >= patience:
        new_lr = max(lr * factor, 1e-8)
        tf.keras.backend.set_value(optimizer.learning_rate, new_lr)
        return best_loss, 0, new_lr
    return best_loss, bad_epochs, lr


def train_one(
    ns,
    model_name: str,
    seed: int,
    epochs: int,
    lambda_inv: float,
    t_embed: int,
    t_heads: int,
    t_ff: int,
    t_depth: int,
    t_patch: int,
    ldata_early_exit: bool,
    ldata_target_mode: str,
    ldata_target_value: float,
    ldata_target_eps: float,
    ldata_target_k: int,
):
    set_seed(seed)
    model = build_model(ns, model_name, t_embed, t_heads, t_ff, t_depth, t_patch)
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(ns["LR"]))
    base_loss_fn = ns["custom_loss_function"]

    x = tf.cast(ns["inputCNN"], tf.float32)
    y = tf.cast(ns["Ground_truth"], tf.float32)

    hist = []
    best_loss = np.inf
    best_epoch = -1
    best_weights = None
    bad_epochs = 0
    lr_hist = []
    ldata_hist = []
    epoch_time_hist = []
    run_t0 = time.perf_counter()
    ldata_target_used = np.nan
    ldata_consecutive = 0
    reached_ldata_target = 0
    epoch_to_ldata_target = np.nan

    for ep in range(int(epochs)):
        ep_t0 = time.perf_counter()
        with tf.GradientTape() as tape:
            pred = model(x, training=True)
            task_loss = tf.cast(base_loss_fn(y, pred), tf.float32)
            if model_name == "inverse_consistency_unet":
                x_inv = invert_tensor(x)
                pred_inv = model(x_inv, training=True)
                pred_inv_back = invert_tensor(pred_inv)
                inv_cons = tf.reduce_mean(tf.math.squared_difference(pred, pred_inv_back))
                loss = task_loss + float(lambda_inv) * inv_cons
            else:
                loss = task_loss
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        loss_v = float(loss.numpy())
        ldata_v = float(task_loss.numpy())
        hist.append(loss_v)
        ldata_hist.append(ldata_v)
        epoch_time_hist.append(float(time.perf_counter() - ep_t0))
        lr_hist.append(float(tf.keras.backend.get_value(optimizer.learning_rate)))
        if loss_v < best_loss:
            best_loss = loss_v
            best_epoch = ep + 1
            best_weights = model.get_weights()
        best_loss, bad_epochs, _ = maybe_reduce_lr(
            optimizer=optimizer,
            best_loss=best_loss,
            bad_epochs=bad_epochs,
            current_loss=loss_v,
            factor=float(ns["LR_reduce_fac"]),
            patience=int(ns["LR_patiece"]),
        )

        if ldata_target_mode == "absolute":
            ldata_target_used = float(ldata_target_value)
        elif ldata_target_mode == "relative" and len(ldata_hist) > 0:
            ldata_target_used = float(ldata_hist[0] * float(ldata_target_value))
        else:
            ldata_target_used = np.nan

        if np.isfinite(ldata_target_used):
            hit = ldata_v <= (ldata_target_used + float(ldata_target_eps))
            if hit:
                ldata_consecutive += 1
                if reached_ldata_target == 0:
                    reached_ldata_target = 1
                    epoch_to_ldata_target = ep + 1
            else:
                ldata_consecutive = 0
            if ldata_early_exit and ldata_consecutive >= int(max(1, ldata_target_k)):
                break

    if best_weights is not None:
        model.set_weights(best_weights)

    dphase = tf.squeeze(model(x, training=False), axis=[0, -1]).numpy()
    ph0 = tf.squeeze(x, axis=[0, -1]).numpy()
    pred_phase = dphase + ph0
    m = evaluate_phase(ns, pred_phase)
    observed_epochs = int(len(hist))
    ldata_best = float(min(ldata_hist)) if ldata_hist else np.nan
    ldata_last = float(ldata_hist[-1]) if ldata_hist else np.nan
    m.update({
        "model": model_name,
        "seed": int(seed),
        "configured_epochs": int(epochs),
        "observed_epochs": observed_epochs,
        "selected_epoch": int(best_epoch if best_epoch > 0 else epochs),
        "best_train_loss": float(min(hist) if hist else np.nan),
        "final_train_loss": float(hist[-1] if hist else np.nan),
        "l_data_best": ldata_best,
        "l_data_last": ldata_last,
        "l_data_target_mode": ldata_target_mode,
        "l_data_target_value": float(ldata_target_value),
        "l_data_target_used": float(ldata_target_used) if np.isfinite(ldata_target_used) else np.nan,
        "reached_l_data_target": int(reached_ldata_target),
        "epoch_to_l_data_target": float(epoch_to_ldata_target),
        "time_sec_total": float(time.perf_counter() - run_t0),
        "train_loss_history": hist,
        "l_data_history": ldata_hist,
        "epoch_time_history": epoch_time_hist,
        "lr_history": lr_hist,
    })
    return m


def summarize_runs(df_runs: pd.DataFrame) -> pd.DataFrame:
    out = (
        df_runs[df_runs["status"] == "ok"].groupby("model", as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            phase_ssim_full_std=("phase_ssim_full", "std"),
            physics_rmse_full_mean=("physics_rmse_full", "mean"),
            physics_rmse_full_std=("physics_rmse_full", "std"),
            selected_epoch_mean=("selected_epoch", "mean"),
            best_train_loss_mean=("best_train_loss", "mean"),
            l_data_best_mean=("l_data_best", "mean"),
            reached_l_data_target_rate=("reached_l_data_target", "mean"),
            epoch_to_l_data_target_mean=("epoch_to_l_data_target", "mean"),
            time_sec_total_mean=("time_sec_total", "mean"),
        )
        .sort_values("phase_rmse_full_mean")
    )
    if out.empty:
        return out
    base_rows = out[out["model"] == "baseline_unet"]
    base_rmse = float(base_rows.iloc[0]["phase_rmse_full_mean"]) if not base_rows.empty else np.nan
    out["delta_rmse_vs_baseline"] = out["phase_rmse_full_mean"] - base_rmse if np.isfinite(base_rmse) else np.nan
    out["rank_phase_rmse"] = out["phase_rmse_full_mean"].rank(method="min", ascending=True).astype(int)
    return out


def paired_seed_table(df_runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    def bootstrap_ci(vals):
        vals = np.asarray(vals, dtype=np.float64)
        if vals.size == 0:
            return np.nan, np.nan, np.nan
        if vals.size == 1:
            v = float(vals[0])
            return v, v, v
        rng = np.random.default_rng(123)
        idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
        means = vals[idx].mean(axis=1)
        return float(vals.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

    rows = []
    dfr = df_runs[df_runs["status"] == "ok"].copy()
    models = sorted(dfr["model"].unique().tolist())
    for a, b in combinations(models, 2):
        m = dfr[dfr["model"].isin([a, b])][["seed", "model", "phase_rmse_full"]]
        p = m.pivot(index="seed", columns="model", values="phase_rmse_full").dropna()
        if a not in p.columns or b not in p.columns:
            continue
        delta = p[a].values - p[b].values
        mean_d, low, high = bootstrap_ci(delta)
        rows.append({
            "model_a": a,
            "model_b": b,
            "n_pairs": int(len(delta)),
            "mean_rmse_improvement_b_over_a": mean_d,
            "ci95_low": low,
            "ci95_high": high,
            "win_rate_b": float(np.mean(p[b].values < p[a].values)),
        })
    return pd.DataFrame(rows)


def make_figure(df_runs: pd.DataFrame, outdir: str):
    df_runs = df_runs[df_runs["status"] == "ok"].copy()
    if df_runs.empty:
        return ""
    sample_seed = int(df_runs["seed"].min())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for mname, d in df_runs[df_runs["seed"] == sample_seed].groupby("model"):
        hist = d.iloc[0]["train_loss_history"]
        axes[0].plot(hist, label=mname)
    axes[0].set_title(f"Training Loss (seed={sample_seed})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    order = (
        df_runs.groupby("model")["phase_rmse_full"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    box_data = [df_runs[df_runs["model"] == m]["phase_rmse_full"].values for m in order]
    axes[1].boxplot(box_data, labels=order)
    axes[1].set_title("Phase RMSE Across Seeds")
    axes[1].set_ylabel("RMSE")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    p = os.path.join(outdir, "arch_compare_figure.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def write_report(args, outdir, summary, paired, fig_path):
    report = os.path.join(outdir, "arch_compare_report.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("# Architecture Comparison Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Models\n")
        f.write("- baseline_unet: current baseline architecture\n")
        f.write("- inverse_consistency_unet: baseline + inversion-consistency penalty\n")
        f.write("- transformer_unet: transformer encoder features + U-Net head\n\n")
        f.write("## Run Config\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- lambda_inv: `{args.lambda_inv}`\n")
        f.write(f"- lambda_inv_list: `{args.lambda_inv_list}`\n")
        f.write(
            f"- t_embed/t_heads/t_ff/t_depth/t_patch: "
            f"`{args.t_embed}/{args.t_heads}/{args.t_ff}/{args.t_depth}/{args.t_patch}`\n\n"
        )
        f.write(f"- l_data_early_exit: `{args.ldata_early_exit}`\n")
        f.write(f"- l_data_target_mode/value/eps/k: `{args.ldata_target_mode}/{args.ldata_target_value}/{args.ldata_target_eps}/{args.ldata_target_k}`\n\n")
        f.write("## Summary Metrics\n\n```text\n")
        f.write(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")
        f.write("## Paired Seed RMSE Comparison\n\n")
        if paired.empty:
            f.write("No paired-seed rows generated.\n\n")
        else:
            f.write("Positive `mean_rmse_improvement_b_over_a` favors model_b (lower RMSE).\n\n```text\n")
            f.write(paired.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
            f.write("\n```\n\n")
        f.write("## Outputs\n")
        f.write(f"- figure: `{fig_path}`\n")
        f.write(f"- report: `{report}`\n")
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Compare baseline, inverse-consistency, and transformer+U-Net models.")
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--lambda-inv", type=float, default=0.1)
    p.add_argument("--lambda-inv-list", default="", help="Comma-separated lambda sweep for inverse model, e.g. 0.01,0.03,0.1")
    p.add_argument("--t-embed", type=int, default=32)
    p.add_argument("--t-heads", type=int, default=4)
    p.add_argument("--t-ff", type=int, default=64)
    p.add_argument("--t-depth", type=int, default=2)
    p.add_argument("--t-patch", type=int, default=32, help="Patch size before transformer attention.")
    p.add_argument("--ldata-early-exit", choices=["off", "on"], default="off")
    p.add_argument("--ldata-target-mode", choices=["absolute", "relative"], default="relative")
    p.add_argument("--ldata-target-value", type=float, default=0.9)
    p.add_argument("--ldata-target-eps", type=float, default=1e-6)
    p.add_argument("--ldata-target-k", type=int, default=3)
    p.add_argument("--reset-progress", choices=["off", "on"], default="off", help="If on, ignore and overwrite existing progress csv.")
    p.add_argument("--outdir", default="comparison/arch_compare")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
    os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    lambda_list = [float(args.lambda_inv)]
    if args.lambda_inv_list.strip():
        lambda_list = [float(x.strip()) for x in args.lambda_inv_list.split(",") if x.strip()]
    model_variants = [("baseline_unet", float(args.lambda_inv))]
    model_variants.extend([("inverse_consistency_unet", lam) for lam in lambda_list])
    model_variants.append(("transformer_unet", float(args.lambda_inv)))

    progress_csv = os.path.join(args.outdir, "arch_compare_progress.csv")
    progress = pd.DataFrame()
    if args.reset_progress == "on" and os.path.exists(progress_csv):
        os.remove(progress_csv)
    if os.path.exists(progress_csv):
        try:
            progress = pd.read_csv(progress_csv)
        except Exception:
            progress = pd.DataFrame()

    def run_key(seed_v, model_base_v, lam_v):
        return f"{int(seed_v)}::{model_base_v}::{float(lam_v):.8f}"

    done_ok = set()
    if not progress.empty and "status" in progress.columns:
        for _, r in progress.iterrows():
            if str(r.get("status", "")) == "ok":
                mb = r.get("model_base", r.get("model"))
                try:
                    done_ok.add(run_key(r.get("seed"), mb, r.get("lambda_inv_effective", args.lambda_inv)))
                except Exception:
                    continue

    rows = []
    total = len(seeds) * len(model_variants)
    done = 0
    for sd in seeds:
        for mn, lam in model_variants:
            if run_key(sd, mn, lam) in done_ok:
                done += 1
                print(f"[{done}/{total}] seed={sd} model={mn} lambda={lam:g} skip (already done)")
                continue
            try:
                r = train_one(
                    ns=ns,
                    model_name=mn,
                    seed=sd,
                    epochs=args.epochs,
                    lambda_inv=float(lam),
                    t_embed=int(args.t_embed),
                    t_heads=int(args.t_heads),
                    t_ff=int(args.t_ff),
                    t_depth=int(args.t_depth),
                    t_patch=int(args.t_patch),
                    ldata_early_exit=(args.ldata_early_exit == "on"),
                    ldata_target_mode=args.ldata_target_mode,
                    ldata_target_value=float(args.ldata_target_value),
                    ldata_target_eps=float(args.ldata_target_eps),
                    ldata_target_k=int(args.ldata_target_k),
                )
                r["status"] = "ok"
                r["error"] = ""
            except Exception as e:
                r = {
                    "model": mn,
                    "model_base": mn,
                    "seed": int(sd),
                    "configured_epochs": int(args.epochs),
                    "observed_epochs": np.nan,
                    "status": "failed",
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(),
                }
            r["model_base"] = mn
            r["lambda_inv_effective"] = float(lam)
            if mn == "inverse_consistency_unet":
                r["model"] = f"inverse_consistency_unet_lam{lam:g}"
            rows.append(r)
            done += 1
            pnow = pd.concat([progress, pd.DataFrame(rows)], ignore_index=True)
            pnow.to_csv(progress_csv, index=False)
            print(f"[{done}/{total}] seed={sd} model={mn} lambda={lam:g} {r['status']}")

    df_runs = pd.concat([progress, pd.DataFrame(rows)], ignore_index=True) if not progress.empty else pd.DataFrame(rows)
    if not df_runs.empty:
        def safe_run_key(rr):
            try:
                return run_key(rr.get("seed", np.nan), rr.get("model_base", rr.get("model", "")), rr.get("lambda_inv_effective", args.lambda_inv))
            except Exception:
                return ""
        df_runs["run_key"] = df_runs.apply(safe_run_key, axis=1)
        df_runs = df_runs[df_runs["run_key"] != ""].copy()
        df_runs = df_runs.drop_duplicates(subset=["run_key"], keep="last")
    per_seed_csv = os.path.join(args.outdir, "arch_compare_per_seed.csv")
    df_runs.drop(columns=["train_loss_history", "l_data_history", "epoch_time_history", "lr_history"], errors="ignore").to_csv(per_seed_csv, index=False)

    summary = summarize_runs(df_runs)
    summary_csv = os.path.join(args.outdir, "arch_compare_summary.csv")
    summary.to_csv(summary_csv, index=False)

    paired = paired_seed_table(df_runs)
    paired_csv = os.path.join(args.outdir, "arch_compare_paired_seed.csv")
    paired.to_csv(paired_csv, index=False)

    fig_path = make_figure(df_runs, args.outdir)
    report = write_report(args, args.outdir, summary, paired, fig_path)

    print("Completed architecture comparison.")
    print("per-seed:", per_seed_csv)
    print("summary:", summary_csv)
    print("paired:", paired_csv)
    print("figure:", fig_path)
    print("report:", report)


if __name__ == "__main__":
    main()
