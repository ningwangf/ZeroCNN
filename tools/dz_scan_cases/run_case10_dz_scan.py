#!/usr/bin/env python3
import argparse
import json
import os
import random
import re
import itertools
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from skimage.metrics import structural_similarity as ssim
from tensorflow.keras.callbacks import ReduceLROnPlateau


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

    und = None
    name4 = ns.get("name4")
    if isinstance(name4, str) and os.path.exists(name4):
        try:
            und = pd.read_csv(name4, header=None).values.astype(np.float32)
        except Exception:
            und = None
    ns["_und_arr"] = und
    return ns


@dataclass(frozen=True)
class CaseDef:
    case_id: str
    plane: str
    loss_family: str
    description: str


CASE_DEFS: List[CaseDef] = [
    CaseDef("S-base", "single", "base", "Single-plane baseline data term"),
    CaseDef("S-tv", "single", "tv", "Single-plane + TV phase regularization"),
    CaseDef("S-norm", "single", "norm", "Single-plane + normalized data term"),
    CaseDef("S-hybrid", "single", "hybrid", "Single-plane + hybrid (base + alpha*norm)"),
    CaseDef("D-base", "dual", "base", "Dual-plane baseline data terms"),
    CaseDef("D-tv", "dual", "tv", "Dual-plane + TV phase regularization"),
    CaseDef("D-norm", "dual", "norm", "Dual-plane + normalized data terms"),
    CaseDef("D-hybrid", "dual", "hybrid", "Dual-plane + hybrid (base + alpha*norm)"),
]


def make_loss(ns, case_def: CaseDef, tv_weight: float, lac_alpha: float):
    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32) if ns.get("_und_arr") is not None else None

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

    def data_plus(ph):
        return tf.reduce_mean(tf.math.squared_difference(forward_plus(ph), up))

    def data_minus(ph):
        if und is None:
            raise RuntimeError("Dual-plane case requires UndZ input (name4).")
        return tf.reduce_mean(tf.math.squared_difference(forward_minus(ph), und))

    def norm_plus(ph):
        return tf.reduce_mean(tf.math.squared_difference(zscore(forward_plus(ph)), zscore(up)))

    def norm_minus(ph):
        if und is None:
            raise RuntimeError("Dual-plane case requires UndZ input (name4).")
        return tf.reduce_mean(tf.math.squared_difference(zscore(forward_minus(ph)), zscore(und)))

    def tv_term(ph):
        return tf.reduce_mean(tf.image.total_variation(ph[tf.newaxis, ..., tf.newaxis]))

    def loss_single_l0(_gt, model_output):
        return ns["custom_loss_function"](_gt, model_output)

    def loss_single_tv(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        return data_plus(ph) + float(tv_weight) * tv_term(ph)

    def loss_single_norm(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        return norm_plus(ph)

    def loss_single_hybrid(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        return data_plus(ph) + float(lac_alpha) * norm_plus(ph)

    def loss_dual_l0(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        return ns["custom_loss_function"](_gt, model_output) + data_minus(ph)

    def loss_dual_tv(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        return data_plus(ph) + data_minus(ph) + float(tv_weight) * tv_term(ph)

    def loss_dual_norm(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        return norm_plus(ph) + norm_minus(ph)

    def loss_dual_hybrid(_gt, model_output):
        ph = tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0
        data = data_plus(ph) + data_minus(ph)
        norm = norm_plus(ph) + norm_minus(ph)
        return data + float(lac_alpha) * norm

    key = (case_def.plane, case_def.loss_family)
    table = {
        ("single", "base"): loss_single_l0,
        ("single", "tv"): loss_single_tv,
        ("single", "norm"): loss_single_norm,
        ("single", "hybrid"): loss_single_hybrid,
        ("dual", "base"): loss_dual_l0,
        ("dual", "tv"): loss_dual_tv,
        ("dual", "norm"): loss_dual_norm,
        ("dual", "hybrid"): loss_dual_hybrid,
    }
    if key not in table:
        raise ValueError(f"Unsupported case key: {key}")
    return table[key]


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


class SelectionAlignmentTracker(tf.keras.callbacks.Callback):
    def __init__(self, ns):
        super().__init__()
        self.ns = ns
        self.loss_history = []
        self.phase_rmse_history = []
        self.phase_ssim_history = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.loss_history.append(float(logs.get("loss", np.nan)))
        dphase = tf.squeeze(self.model(self.ns["inputCNN"], training=False), axis=[0, -1]).numpy()
        ph0 = tf.squeeze(self.ns["inputCNN"], axis=[0, -1]).numpy()
        pred_phase = dphase + ph0
        gt = np.array(self.ns["true_phase"])
        self.phase_rmse_history.append(_rmse(pred_phase, gt))
        self.phase_ssim_history.append(_ssim(pred_phase, gt))


def _simulate_intensity(ns, phase, use_minus=False):
    cls = ns["Class2"] if use_minus else ns["Class"]
    sim = getattr(cls, ns["Phys_model_type"])(phase, ns["amp"], NA=ns["NA"])
    sim = np.array(sim)
    if np.iscomplexobj(sim):
        sim = np.real(sim)
    return sim


def evaluate_phase(ns, pred_phase):
    gt = np.array(ns["true_phase"])
    up = np.array(ns["up"])
    sim_plus = _simulate_intensity(ns, pred_phase, use_minus=False)

    out = {
        "phase_rmse_full": _rmse(pred_phase, gt),
        "phase_ssim_full": _ssim(pred_phase, gt),
        "physics_rmse_full": _rmse(sim_plus, up),
    }
    if ns.get("_und_arr") is not None:
        und = np.array(ns["_und_arr"])
        sim_minus = _simulate_intensity(ns, pred_phase, use_minus=True)
        out["physics_rmse_minus_full"] = _rmse(sim_minus, und)
    else:
        out["physics_rmse_minus_full"] = np.nan
    return out


def train_one(
    ns,
    case_def: CaseDef,
    seed: int,
    epochs: int,
    dz_used: float,
    tv_weight: float,
    lac_alpha: float,
    selection_alignment: bool = False,
):
    set_seed(seed)
    ns["Class"].Z = float(dz_used)
    ns["Class2"].Z = -float(dz_used)

    model = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)
    _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(ns["LR"])),
        loss=make_loss(ns, case_def, tv_weight=tv_weight, lac_alpha=lac_alpha),
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="loss",
        factor=float(ns["LR_reduce_fac"]),
        patience=int(ns["LR_patiece"]),
        min_lr=1e-8,
        verbose=0,
    )
    minloss_cb = MinLossCheckpoint()
    align_cb = SelectionAlignmentTracker(ns) if selection_alignment else None
    callbacks = [reduce_lr, minloss_cb]
    if align_cb is not None:
        callbacks.append(align_cb)

    hist = model.fit(
        x=ns["inputCNN"],
        y=ns["Ground_truth"],
        epochs=int(epochs),
        verbose=0,
        callbacks=callbacks,
    )
    observed_epochs = len(hist.history.get("loss", []))
    if observed_epochs != int(epochs):
        raise RuntimeError(
            f"Epoch mismatch case={case_def.case_id}, seed={seed}, dz={dz_used}: requested={epochs}, observed={observed_epochs}"
        )

    minloss_cb.restore_best(model)
    selected_epoch = minloss_cb.best_epoch if minloss_cb.best_epoch > 0 else int(epochs)

    dphase = tf.squeeze(model(ns["inputCNN"], training=False), axis=[0, -1]).numpy()
    ph0 = tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy()
    pred_phase = dphase + ph0
    metrics = evaluate_phase(ns, pred_phase)

    rmse_oracle_epoch = np.nan
    rmse_oracle_value = np.nan
    rmse_loss_selected = float(metrics["phase_rmse_full"])
    rmse_gap_loss_minus_oracle = np.nan
    ssim_oracle_epoch = np.nan
    ssim_oracle_value = np.nan
    ssim_loss_selected = float(metrics["phase_ssim_full"])
    ssim_gap_oracle_minus_loss = np.nan
    epoch_gap_loss_vs_oracle = np.nan

    if align_cb is not None and len(align_cb.phase_rmse_history) > 0:
        arr_rmse = np.asarray(align_cb.phase_rmse_history, dtype=np.float64)
        arr_ssim = np.asarray(align_cb.phase_ssim_history, dtype=np.float64)
        rmse_oracle_idx = int(np.argmin(arr_rmse))
        rmse_oracle_epoch = rmse_oracle_idx + 1
        rmse_oracle_value = float(arr_rmse[rmse_oracle_idx])
        rmse_gap_loss_minus_oracle = float(rmse_loss_selected - rmse_oracle_value)
        epoch_gap_loss_vs_oracle = float(abs(selected_epoch - rmse_oracle_epoch))

        ssim_oracle_idx = int(np.argmax(arr_ssim))
        ssim_oracle_epoch = ssim_oracle_idx + 1
        ssim_oracle_value = float(arr_ssim[ssim_oracle_idx])
        ssim_gap_oracle_minus_loss = float(ssim_oracle_value - ssim_loss_selected)

    metrics.update({
        "case_id": case_def.case_id,
        "plane": case_def.plane,
        "loss_family": case_def.loss_family,
        "seed": int(seed),
        "dz_used": float(dz_used),
        "dz_scale": float(dz_used) / float(ns["dz"]),
        "best_train_loss": float(minloss_cb.best_loss),
        "final_train_loss": float(hist.history["loss"][-1]),
        "selected_epoch": int(selected_epoch),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "selection_alignment_enabled": int(selection_alignment),
        "rmse_oracle_epoch": rmse_oracle_epoch,
        "rmse_oracle_value": rmse_oracle_value,
        "rmse_loss_selected_value": rmse_loss_selected,
        "rmse_gap_loss_minus_oracle": rmse_gap_loss_minus_oracle,
        "ssim_oracle_epoch": ssim_oracle_epoch,
        "ssim_oracle_value": ssim_oracle_value,
        "ssim_loss_selected_value": ssim_loss_selected,
        "ssim_gap_oracle_minus_loss": ssim_gap_oracle_minus_loss,
        "epoch_gap_loss_vs_oracle": epoch_gap_loss_vs_oracle,
    })
    return metrics


def summarize_by_case_dz(df_runs: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df_runs.groupby(["case_id", "plane", "loss_family", "dz_scale"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            phase_ssim_full_std=("phase_ssim_full", "std"),
            physics_rmse_full_mean=("physics_rmse_full", "mean"),
            physics_rmse_full_std=("physics_rmse_full", "std"),
            physics_rmse_minus_full_mean=("physics_rmse_minus_full", "mean"),
            physics_rmse_minus_full_std=("physics_rmse_minus_full", "std"),
            best_train_loss_mean=("best_train_loss", "mean"),
            best_train_loss_std=("best_train_loss", "std"),
            selected_epoch_mean=("selected_epoch", "mean"),
        )
    )
    return agg


def robust_by_case_dz(df_runs: pd.DataFrame) -> pd.DataFrame:
    def q1(x):
        return float(np.quantile(np.asarray(x, dtype=np.float64), 0.25))

    def q3(x):
        return float(np.quantile(np.asarray(x, dtype=np.float64), 0.75))

    agg = (
        df_runs.groupby(["case_id", "plane", "loss_family", "dz_scale"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_median=("phase_rmse_full", "median"),
            phase_rmse_q1=("phase_rmse_full", q1),
            phase_rmse_q3=("phase_rmse_full", q3),
            phase_rmse_min=("phase_rmse_full", "min"),
            phase_rmse_max=("phase_rmse_full", "max"),
            phase_ssim_median=("phase_ssim_full", "median"),
            physics_rmse_median=("physics_rmse_full", "median"),
        )
    )
    agg["phase_rmse_iqr"] = agg["phase_rmse_q3"] - agg["phase_rmse_q1"]
    agg["phase_rmse_range"] = agg["phase_rmse_max"] - agg["phase_rmse_min"]
    agg["phase_rmse_max_over_median"] = agg["phase_rmse_max"] / np.maximum(agg["phase_rmse_median"], 1e-12)
    return agg


def pick_best_dz(df_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, sub in df_summary.groupby("case_id"):
        best = sub.loc[sub["phase_rmse_full_mean"].idxmin()]
        rows.append(best.to_dict())
    out = pd.DataFrame(rows).sort_values("phase_rmse_full_mean").reset_index(drop=True)
    return out


def seed_sensitivity_at_best_dz(df_runs: pd.DataFrame, best_df: pd.DataFrame) -> pd.DataFrame:
    merged = df_runs.merge(
        best_df[["case_id", "dz_scale"]].rename(columns={"dz_scale": "best_dz_scale"}),
        on="case_id",
        how="inner",
    )
    d = merged[np.isclose(merged["dz_scale"], merged["best_dz_scale"])].copy()
    if d.empty:
        return pd.DataFrame()
    rows = []
    for cid, sub in d.groupby("case_id"):
        vals = np.asarray(sub["phase_rmse_full"].values, dtype=np.float64)
        med = float(np.median(vals))
        q1 = float(np.quantile(vals, 0.25))
        q3 = float(np.quantile(vals, 0.75))
        iqr = q3 - q1
        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        rows.append(
            {
                "case_id": cid,
                "best_dz_scale": float(sub["best_dz_scale"].iloc[0]),
                "n": int(vals.size),
                "phase_rmse_mean": float(np.mean(vals)),
                "phase_rmse_std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "phase_rmse_median": med,
                "phase_rmse_iqr": iqr,
                "phase_rmse_min": vmin,
                "phase_rmse_max": vmax,
                "phase_rmse_range": vmax - vmin,
                "phase_rmse_max_over_median": float(vmax / max(med, 1e-12)),
            }
        )
    return pd.DataFrame(rows).sort_values("phase_rmse_median").reset_index(drop=True)


def _bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 123):
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    mean_v = float(np.mean(vals))
    if vals.size == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(int(n_boot), vals.size))
    boot_means = vals[idx].mean(axis=1)
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_v, low, high


def _paired_for_metric(
    df: pd.DataFrame,
    metric: str,
    context: str,
    higher_is_better: bool,
    n_boot: int,
) -> pd.DataFrame:
    rows = []
    case_ids = sorted(df["case_id"].unique().tolist())
    for case_a, case_b in itertools.combinations(case_ids, 2):
        a = df[df["case_id"] == case_a][["seed", metric]].rename(columns={metric: "a"})
        b = df[df["case_id"] == case_b][["seed", metric]].rename(columns={metric: "b"})
        m = a.merge(b, on="seed", how="inner")
        if m.empty:
            continue
        if higher_is_better:
            improvement_b = m["b"].values - m["a"].values
            wins_b = np.mean(m["b"].values > m["a"].values)
        else:
            improvement_b = m["a"].values - m["b"].values
            wins_b = np.mean(m["b"].values < m["a"].values)
        mean_imp, ci_low, ci_high = _bootstrap_mean_ci(
            improvement_b,
            n_boot=n_boot,
            alpha=0.05,
            seed=123 + abs(hash((context, metric, case_a, case_b))) % 10000,
        )
        rows.append({
            "context": context,
            "metric": metric,
            "direction": "higher_is_better" if higher_is_better else "lower_is_better",
            "case_a": case_a,
            "case_b": case_b,
            "n_pairs": int(len(m)),
            "mean_improvement_b_over_a": mean_imp,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "win_rate_b": float(wins_b),
        })
    return pd.DataFrame(rows)


def build_paired_seed_stats(df_runs: pd.DataFrame, best_df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    lower_metrics = ["phase_rmse_full", "physics_rmse_full", "physics_rmse_minus_full"]
    higher_metrics = ["phase_ssim_full"]

    # Context 1: default dz
    d_default = df_runs[np.isclose(df_runs["dz_scale"], 1.0)].copy()
    out_frames = []
    for m in lower_metrics:
        if m in d_default.columns:
            out_frames.append(_paired_for_metric(d_default, m, "default_dz", higher_is_better=False, n_boot=n_boot))
    for m in higher_metrics:
        if m in d_default.columns:
            out_frames.append(_paired_for_metric(d_default, m, "default_dz", higher_is_better=True, n_boot=n_boot))

    # Context 2: each case at its own best dz
    merged_best = df_runs.merge(
        best_df[["case_id", "dz_scale"]].rename(columns={"dz_scale": "best_dz_scale"}),
        on="case_id",
        how="inner",
    )
    d_best = merged_best[np.isclose(merged_best["dz_scale"], merged_best["best_dz_scale"])].copy()
    for m in lower_metrics:
        if m in d_best.columns:
            out_frames.append(_paired_for_metric(d_best, m, "best_dz", higher_is_better=False, n_boot=n_boot))
    for m in higher_metrics:
        if m in d_best.columns:
            out_frames.append(_paired_for_metric(d_best, m, "best_dz", higher_is_better=True, n_boot=n_boot))

    if not out_frames:
        return pd.DataFrame()
    return pd.concat(out_frames, ignore_index=True)


def summarize_selection_alignment(df_runs: pd.DataFrame) -> pd.DataFrame:
    if "selection_alignment_enabled" not in df_runs.columns:
        return pd.DataFrame()
    d = df_runs[df_runs["selection_alignment_enabled"] == 1].copy()
    if d.empty:
        return pd.DataFrame()
    return (
        d.groupby(["case_id", "plane", "loss_family", "dz_scale"], as_index=False)
        .agg(
            n=("seed", "count"),
            epoch_gap_mean=("epoch_gap_loss_vs_oracle", "mean"),
            epoch_gap_std=("epoch_gap_loss_vs_oracle", "std"),
            rmse_gap_mean=("rmse_gap_loss_minus_oracle", "mean"),
            rmse_gap_std=("rmse_gap_loss_minus_oracle", "std"),
            ssim_gap_mean=("ssim_gap_oracle_minus_loss", "mean"),
            ssim_gap_std=("ssim_gap_oracle_minus_loss", "std"),
        )
    )


def make_figures(df_summary: pd.DataFrame, outdir: str, epoch_note: str):
    order = [c.case_id for c in CASE_DEFS]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    for cid in order:
        sub = df_summary[df_summary["case_id"] == cid].sort_values("dz_scale")
        if sub.empty:
            continue
        axes[0, 0].plot(sub["dz_scale"], sub["phase_rmse_full_mean"], marker="o", label=cid)
        axes[0, 1].plot(sub["dz_scale"], sub["phase_ssim_full_mean"], marker="o", label=cid)
        axes[1, 0].plot(sub["dz_scale"], sub["physics_rmse_full_mean"], marker="o", label=cid)
        axes[1, 1].plot(sub["dz_scale"], sub["best_train_loss_mean"], marker="o", label=cid)

    axes[0, 0].set_title("Phase RMSE vs dz scale")
    axes[0, 0].set_xlabel("dz scale")
    axes[0, 0].set_ylabel("RMSE")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].set_title("Phase SSIM vs dz scale")
    axes[0, 1].set_xlabel("dz scale")
    axes[0, 1].set_ylabel("SSIM")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].set_title("Physics RMSE (+dz) vs dz scale")
    axes[1, 0].set_xlabel("dz scale")
    axes[1, 0].set_ylabel("RMSE")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].set_title("Best Training Intensity Loss vs dz scale")
    axes[1, 1].set_xlabel("dz scale")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle(f"Semantic dz scan curves ({epoch_note})")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.08, 0.5))
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    path = os.path.join(outdir, "semantic_dz_scan_curves.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_report(
    outdir: str,
    args,
    df_runs: pd.DataFrame,
    df_summary: pd.DataFrame,
    best_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    robust_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    align_summary_df: pd.DataFrame,
    fig_path: str,
):
    report_path = os.path.join(outdir, "semantic_dz_scan_report.md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Semantic dz Scan Report\n\n")
        f.write(f"Generated: {now}\n\n")
        f.write("## Experiment Setup\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        configured_unique = sorted(df_runs["configured_epochs"].unique().tolist())
        observed_unique = sorted(df_runs["observed_epochs"].unique().tolist())
        selected_min = int(df_runs["selected_epoch"].min())
        selected_max = int(df_runs["selected_epoch"].max())
        f.write(f"- requested epochs: `{args.epochs}`\n")
        f.write(f"- configured epochs (from runs): `{configured_unique}`\n")
        f.write(f"- observed epochs (from runs): `{observed_unique}`\n")
        f.write(f"- selected checkpoint epoch range: `[{selected_min}, {selected_max}]`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- dz_scales: `{args.dz_scales}`\n")
        f.write(f"- tv_weight: `{args.tv_weight}`\n")
        f.write(f"- lac_alpha: `{args.lac_alpha}`\n\n")

        f.write("## Case Definitions\n")
        for c in CASE_DEFS:
            f.write(f"- {c.case_id}: {c.description}\n")
        f.write("\n")

        f.write("## Best dz by Case (min mean phase RMSE)\n\n```text\n")
        f.write(best_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        f.write("## Summary by Case and dz\n\n```text\n")
        f.write(df_summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        f.write("## Robust Summary by Case and dz (Median/IQR)\n\n```text\n")
        f.write(robust_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        f.write("## Seed Sensitivity at Best dz\n\n")
        f.write("Larger `phase_rmse_iqr`, `phase_rmse_range`, and `phase_rmse_max_over_median` indicate stronger seed sensitivity.\n\n```text\n")
        if sens_df.empty:
            f.write("No rows.\n")
        else:
            f.write(sens_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        f.write("## Paired-Seed Statistics (phase RMSE)\n\n")
        if paired_df.empty:
            f.write("No paired-seed statistics were generated.\n\n")
        else:
            p = paired_df[paired_df["metric"] == "phase_rmse_full"].copy()
            if p.empty:
                f.write("No phase RMSE paired statistics were generated.\n\n")
            else:
                p = p.sort_values(["context", "mean_improvement_b_over_a"], ascending=[True, False])
                cols = [
                    "context",
                    "case_a",
                    "case_b",
                    "n_pairs",
                    "mean_improvement_b_over_a",
                    "ci95_low",
                    "ci95_high",
                    "win_rate_b",
                ]
                f.write("Positive `mean_improvement_b_over_a` favors case_b (lower RMSE).\n\n```text\n")
                f.write(p[cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
                f.write("\n```\n\n")

        f.write("## Selection-Alignment (Loss vs Oracle Truth Selection)\n\n")
        if align_summary_df.empty:
            f.write("Selection-alignment tracking was not enabled for this run.\n\n")
        else:
            f.write("`rmse_gap_mean` = RMSE(loss-selected) - RMSE(oracle-selected), so smaller is better.\n\n```text\n")
            cols = [
                "case_id",
                "dz_scale",
                "n",
                "epoch_gap_mean",
                "rmse_gap_mean",
                "ssim_gap_mean",
            ]
            f.write(
                align_summary_df.sort_values(["rmse_gap_mean", "epoch_gap_mean"])[cols].to_string(
                    index=False, float_format=lambda x: f"{x:.5f}"
                )
            )
            f.write("\n```\n\n")

        f.write("## Outputs\n")
        f.write(f"- all runs: `{os.path.join(outdir, 'all_runs.csv')}`\n")
        f.write(f"- summary by case and dz: `{os.path.join(outdir, 'summary_by_case_dz.csv')}`\n")
        f.write(f"- best dz by case: `{os.path.join(outdir, 'best_dz_by_case.csv')}`\n")
        f.write(f"- robust summary by case and dz: `{os.path.join(outdir, 'robust_by_case_dz.csv')}`\n")
        f.write(f"- seed sensitivity at best dz: `{os.path.join(outdir, 'seed_sensitivity_bestdz.csv')}`\n")
        f.write(f"- paired-seed stats: `{os.path.join(outdir, 'paired_seed_stats.csv')}`\n")
        f.write(f"- selection-alignment summary: `{os.path.join(outdir, 'selection_alignment_summary.csv')}`\n")
        f.write(f"- figure: `{fig_path}`\n")
        f.write(f"- report: `{report_path}`\n")
    return report_path


def parse_args():
    parser = argparse.ArgumentParser(description="Run dz scan for semantic case matrix (S/D x base/tv/norm/hybrid).")
    parser.add_argument("--notebook", default="Zero CNN.ipynb")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--dz-scales", default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3")
    parser.add_argument("--tv-weight", type=float, default=1e-4, help="TV weight used in tv loss.")
    parser.add_argument("--lac-alpha", type=float, default=0.5, help="Mixing coefficient used in hybrid loss.")
    parser.add_argument("--outdir", default="comparison/semantic_dz_scan")
    parser.add_argument("--bootstrap-samples", type=int, default=2000, help="Bootstrap samples for paired-seed CI.")
    parser.add_argument(
        "--selection-alignment",
        choices=["off", "on"],
        default="off",
        help="Track oracle truth-based epoch selection each epoch (slower).",
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case IDs to run (e.g., S-base,D-base) or 'all'.",
    )
    return parser.parse_args()


def select_cases(cases_arg: str) -> List[CaseDef]:
    if cases_arg.strip().lower() == "all":
        return CASE_DEFS
    wanted = [x.strip() for x in cases_arg.split(",") if x.strip()]
    lookup: Dict[str, CaseDef] = {c.case_id: c for c in CASE_DEFS}
    out = []
    for w in wanted:
        if w not in lookup:
            raise ValueError(f"Unknown case '{w}'. Allowed: {', '.join(lookup.keys())}")
        out.append(lookup[w])
    return out


def main():
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
    os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    if ns.get("_und_arr") is None:
        dual_needed = any(c.plane == "dual" for c in select_cases(args.cases))
        if dual_needed:
            raise RuntimeError("Dual-plane cases requested but UndZ data is missing. Check notebook variable `name4`.")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dz_scales = [float(x.strip()) for x in args.dz_scales.split(",") if x.strip()]
    default_dz = float(ns["dz"])
    case_defs = select_cases(args.cases)

    rows = []
    total = len(case_defs) * len(dz_scales) * len(seeds)
    done = 0
    for c in case_defs:
        for sc in dz_scales:
            dz_val = default_dz * sc
            for sd in seeds:
                res = train_one(
                    ns=ns,
                    case_def=c,
                    seed=sd,
                    epochs=args.epochs,
                    dz_used=dz_val,
                    tv_weight=args.tv_weight,
                    lac_alpha=args.lac_alpha,
                    selection_alignment=(args.selection_alignment == "on"),
                )
                rows.append(res)
                done += 1
                print(f"[{done}/{total}] case={c.case_id} seed={sd} dz_scale={sc:g} done")

    df_runs = pd.DataFrame(rows)
    df_summary = summarize_by_case_dz(df_runs)
    best_df = pick_best_dz(df_summary)

    all_runs_csv = os.path.join(args.outdir, "all_runs.csv")
    summary_csv = os.path.join(args.outdir, "summary_by_case_dz.csv")
    best_csv = os.path.join(args.outdir, "best_dz_by_case.csv")
    robust_csv = os.path.join(args.outdir, "robust_by_case_dz.csv")
    sens_csv = os.path.join(args.outdir, "seed_sensitivity_bestdz.csv")
    paired_csv = os.path.join(args.outdir, "paired_seed_stats.csv")
    align_csv = os.path.join(args.outdir, "selection_alignment_summary.csv")
    df_runs.to_csv(all_runs_csv, index=False)
    df_summary.to_csv(summary_csv, index=False)
    best_df.to_csv(best_csv, index=False)
    robust_df = robust_by_case_dz(df_runs)
    robust_df.to_csv(robust_csv, index=False)
    sens_df = seed_sensitivity_at_best_dz(df_runs, best_df)
    sens_df.to_csv(sens_csv, index=False)
    paired_df = build_paired_seed_stats(df_runs, best_df, n_boot=int(args.bootstrap_samples))
    paired_df.to_csv(paired_csv, index=False)
    align_summary_df = summarize_selection_alignment(df_runs)
    align_summary_df.to_csv(align_csv, index=False)

    cfg_set = sorted(df_runs["configured_epochs"].unique().tolist())
    obs_set = sorted(df_runs["observed_epochs"].unique().tolist())
    epoch_note = f"configured={cfg_set}, observed={obs_set}"
    fig_path = make_figures(df_summary, args.outdir, epoch_note=epoch_note)
    report_path = write_report(
        args.outdir, args, df_runs, df_summary, best_df, paired_df, robust_df, sens_df, align_summary_df, fig_path
    )

    print("Completed semantic dz scan.")
    print("all runs:", all_runs_csv)
    print("summary:", summary_csv)
    print("best dz:", best_csv)
    print("robust:", robust_csv)
    print("seed sensitivity:", sens_csv)
    print("paired stats:", paired_csv)
    print("selection alignment:", align_csv)
    print("figure:", fig_path)
    print("report:", report_path)


if __name__ == "__main__":
    main()
