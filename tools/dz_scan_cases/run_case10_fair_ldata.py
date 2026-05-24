#!/usr/bin/env python3
import argparse
import itertools
import json
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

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


def make_loss_bundle(ns, case_def: CaseDef, tv_weight: float, lac_alpha: float):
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

    def phase_from_output(model_output):
        return tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0

    def shared_l_data(ph):
        if case_def.plane == "single":
            return data_plus(ph)
        return data_plus(ph) + data_minus(ph)

    def components_from_phase(ph):
        out = {
            "l_plus": float(data_plus(ph).numpy()),
            "l_minus": float(data_minus(ph).numpy()) if case_def.plane == "dual" else np.nan,
            "l_tv": float(tv_term(ph).numpy()),
            "l_norm_plus": float(norm_plus(ph).numpy()),
            "l_norm_minus": float(norm_minus(ph).numpy()) if case_def.plane == "dual" else np.nan,
        }
        out["l_data"] = float((out["l_plus"] if np.isfinite(out["l_plus"]) else 0.0) + (out["l_minus"] if np.isfinite(out["l_minus"]) else 0.0))
        return out

    def loss_single_base(_gt, model_output):
        return ns["custom_loss_function"](_gt, model_output)

    def loss_single_tv(_gt, model_output):
        ph = phase_from_output(model_output)
        return data_plus(ph) + float(tv_weight) * tv_term(ph)

    def loss_single_norm(_gt, model_output):
        ph = phase_from_output(model_output)
        return norm_plus(ph)

    def loss_single_hybrid(_gt, model_output):
        ph = phase_from_output(model_output)
        return data_plus(ph) + float(lac_alpha) * norm_plus(ph)

    def loss_dual_base(_gt, model_output):
        ph = phase_from_output(model_output)
        return ns["custom_loss_function"](_gt, model_output) + data_minus(ph)

    def loss_dual_tv(_gt, model_output):
        ph = phase_from_output(model_output)
        return data_plus(ph) + data_minus(ph) + float(tv_weight) * tv_term(ph)

    def loss_dual_norm(_gt, model_output):
        ph = phase_from_output(model_output)
        return norm_plus(ph) + norm_minus(ph)

    def loss_dual_hybrid(_gt, model_output):
        ph = phase_from_output(model_output)
        data = data_plus(ph) + data_minus(ph)
        norm = norm_plus(ph) + norm_minus(ph)
        return data + float(lac_alpha) * norm

    key = (case_def.plane, case_def.loss_family)
    table = {
        ("single", "base"): loss_single_base,
        ("single", "tv"): loss_single_tv,
        ("single", "norm"): loss_single_norm,
        ("single", "hybrid"): loss_single_hybrid,
        ("dual", "base"): loss_dual_base,
        ("dual", "tv"): loss_dual_tv,
        ("dual", "norm"): loss_dual_norm,
        ("dual", "hybrid"): loss_dual_hybrid,
    }
    if key not in table:
        raise ValueError(f"Unsupported case key: {key}")
    return table[key], phase_from_output, shared_l_data, components_from_phase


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


class SharedLDataTracker(tf.keras.callbacks.Callback):
    def __init__(
        self,
        ns,
        phase_from_output,
        shared_l_data_fn,
        components_fn,
        early_exit: bool,
        target_mode: str,
        target_value: float,
        target_abs: Optional[float],
        target_eps: float,
        target_k: int,
    ):
        super().__init__()
        self.ns = ns
        self.phase_from_output = phase_from_output
        self.shared_l_data_fn = shared_l_data_fn
        self.components_fn = components_fn
        self.early_exit = early_exit
        self.target_mode = target_mode
        self.target_value = target_value
        self.target_abs = target_abs
        self.target_eps = target_eps
        self.target_k = max(1, int(target_k))
        self.target_used = np.nan
        self.l_data_history = []
        self.comp_history = []
        self.epoch_times = []
        self.cum_times = []
        self._epoch_t0 = None
        self._cum = 0.0
        self._consecutive = 0
        self.reached_target = 0
        self.epoch_to_target = np.nan
        self.time_to_target_sec = np.nan

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        dt = time.perf_counter() - self._epoch_t0 if self._epoch_t0 is not None else np.nan
        self._cum += float(dt) if np.isfinite(dt) else 0.0
        self.epoch_times.append(float(dt) if np.isfinite(dt) else np.nan)
        self.cum_times.append(float(self._cum))

        pred = self.model(self.ns["inputCNN"], training=False)
        ph = self.phase_from_output(pred)
        l_data = float(self.shared_l_data_fn(ph).numpy())
        comps = self.components_fn(ph)
        self.l_data_history.append(l_data)
        self.comp_history.append(comps)

        if self.target_mode == "absolute":
            self.target_used = float(self.target_value)
        elif self.target_mode == "relative":
            if np.isnan(self.target_used):
                self.target_used = float(l_data) * float(self.target_value)
        elif self.target_mode == "baseline_median":
            self.target_used = float(self.target_abs) if self.target_abs is not None else np.nan

        if not np.isfinite(self.target_used):
            return

        hit = l_data <= (self.target_used + float(self.target_eps))
        if hit:
            self._consecutive += 1
            if self.reached_target == 0:
                self.reached_target = 1
                self.epoch_to_target = int(epoch) + 1
                self.time_to_target_sec = float(self._cum)
        else:
            self._consecutive = 0

        if self.early_exit and self._consecutive >= self.target_k:
            self.model.stop_training = True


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
    early_exit: bool,
    target_mode: str,
    target_value: float,
    target_abs: Optional[float],
    target_eps: float,
    target_k: int,
):
    set_seed(seed)
    ns["Class"].Z = float(dz_used)
    ns["Class2"].Z = -float(dz_used)

    loss_fn, phase_from_output, shared_l_data_fn, components_fn = make_loss_bundle(ns, case_def, tv_weight, lac_alpha)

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
    ldata_cb = SharedLDataTracker(
        ns=ns,
        phase_from_output=phase_from_output,
        shared_l_data_fn=shared_l_data_fn,
        components_fn=components_fn,
        early_exit=early_exit,
        target_mode=target_mode,
        target_value=target_value,
        target_abs=target_abs,
        target_eps=target_eps,
        target_k=target_k,
    )

    hist = model.fit(
        x=ns["inputCNN"],
        y=ns["Ground_truth"],
        epochs=int(epochs),
        verbose=0,
        callbacks=[reduce_lr, minloss_cb, ldata_cb],
    )
    observed_epochs = len(hist.history.get("loss", []))
    minloss_cb.restore_best(model)
    selected_epoch = minloss_cb.best_epoch if minloss_cb.best_epoch > 0 else int(observed_epochs)

    pred = model(ns["inputCNN"], training=False)
    dphase = tf.squeeze(pred, axis=[0, -1]).numpy()
    ph0 = tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy()
    pred_phase = dphase + ph0
    metrics = evaluate_phase(ns, pred_phase)

    l_data_best = float(np.min(ldata_cb.l_data_history)) if ldata_cb.l_data_history else np.nan
    l_data_last = float(ldata_cb.l_data_history[-1]) if ldata_cb.l_data_history else np.nan
    comp_last = ldata_cb.comp_history[-1] if ldata_cb.comp_history else {}

    metrics.update({
        "case_id": case_def.case_id,
        "plane": case_def.plane,
        "loss_family": case_def.loss_family,
        "seed": int(seed),
        "dz_used": float(dz_used),
        "dz_scale": float(dz_used) / float(ns["dz"]),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "selected_epoch": int(selected_epoch),
        "best_train_loss": float(minloss_cb.best_loss),
        "final_train_loss": float(hist.history["loss"][-1]),
        "l_data_best": l_data_best,
        "l_data_last": l_data_last,
        "l_plus_last": float(comp_last.get("l_plus", np.nan)),
        "l_minus_last": float(comp_last.get("l_minus", np.nan)),
        "l_tv_last": float(comp_last.get("l_tv", np.nan)),
        "l_norm_plus_last": float(comp_last.get("l_norm_plus", np.nan)),
        "l_norm_minus_last": float(comp_last.get("l_norm_minus", np.nan)),
        "target_mode": target_mode,
        "target_used": float(ldata_cb.target_used) if np.isfinite(ldata_cb.target_used) else np.nan,
        "reached_target": int(ldata_cb.reached_target),
        "epoch_to_target": float(ldata_cb.epoch_to_target),
        "time_to_target_sec": float(ldata_cb.time_to_target_sec),
    })
    return metrics


def summarize_by_case_dz(df_runs: pd.DataFrame) -> pd.DataFrame:
    d = df_runs.copy()
    d["epoch_to_target_capped"] = d["epoch_to_target"].where(d["reached_target"] == 1, d["configured_epochs"])
    return (
        d.groupby(["case_id", "plane", "loss_family", "dz_scale"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            phase_ssim_full_std=("phase_ssim_full", "std"),
            l_data_best_mean=("l_data_best", "mean"),
            l_data_best_std=("l_data_best", "std"),
            reached_target_rate=("reached_target", "mean"),
            epoch_to_target_mean=("epoch_to_target", "mean"),
            epoch_to_target_capped_mean=("epoch_to_target_capped", "mean"),
            observed_epochs_mean=("observed_epochs", "mean"),
        )
    )


def pick_best_dz(df_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, sub in df_summary.groupby("case_id"):
        rows.append(sub.loc[sub["phase_rmse_full_mean"].idxmin()].to_dict())
    return pd.DataFrame(rows).sort_values("phase_rmse_full_mean").reset_index(drop=True)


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
    return mean_v, float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def paired_seed_stats(df_runs: pd.DataFrame, metric: str, higher_is_better: bool, n_boot: int):
    rows = []
    for case_a, case_b in itertools.combinations(sorted(df_runs["case_id"].unique().tolist()), 2):
        a = df_runs[df_runs["case_id"] == case_a][["seed", metric]].rename(columns={metric: "a"})
        b = df_runs[df_runs["case_id"] == case_b][["seed", metric]].rename(columns={metric: "b"})
        m = a.merge(b, on="seed", how="inner")
        if m.empty:
            continue
        if higher_is_better:
            imp = m["b"].values - m["a"].values
            wins = np.mean(m["b"].values > m["a"].values)
        else:
            imp = m["a"].values - m["b"].values
            wins = np.mean(m["b"].values < m["a"].values)
        mean_imp, low, high = _bootstrap_mean_ci(imp, n_boot=n_boot, seed=123 + abs(hash((case_a, case_b, metric))) % 10000)
        rows.append({
            "metric": metric,
            "direction": "higher_is_better" if higher_is_better else "lower_is_better",
            "case_a": case_a,
            "case_b": case_b,
            "n_pairs": int(len(m)),
            "mean_improvement_b_over_a": mean_imp,
            "ci95_low": low,
            "ci95_high": high,
            "win_rate_b": float(wins),
        })
    return pd.DataFrame(rows)


def make_figures(df_summary: pd.DataFrame, outdir: str):
    order = [c.case_id for c in CASE_DEFS]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    for cid in order:
        sub = df_summary[df_summary["case_id"] == cid].sort_values("dz_scale")
        if sub.empty:
            continue
        axes[0, 0].plot(sub["dz_scale"], sub["phase_rmse_full_mean"], marker="o", label=cid)
        axes[0, 1].plot(sub["dz_scale"], sub["l_data_best_mean"], marker="o", label=cid)
        axes[1, 0].plot(sub["dz_scale"], sub["epoch_to_target_capped_mean"], marker="o", label=cid)
        axes[1, 1].plot(sub["dz_scale"], sub["reached_target_rate"], marker="o", label=cid)

    axes[0, 0].set_title("Phase RMSE vs dz scale")
    axes[0, 1].set_title("Best Shared L_data vs dz scale")
    axes[1, 0].set_title("Epochs-to-target (capped) vs dz scale")
    axes[1, 1].set_title("Target Reach Rate vs dz scale")
    for ax in axes.ravel():
        ax.set_xlabel("dz scale")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("RMSE")
    axes[0, 1].set_ylabel("L_data")
    axes[1, 0].set_ylabel("Epoch")
    axes[1, 1].set_ylabel("Rate")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.08, 0.5))
    fig.tight_layout(rect=[0, 0, 0.9, 1.0])
    path = os.path.join(outdir, "fair_ldata_curves.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def parse_args():
    p = argparse.ArgumentParser(description="Fair comparison: train with method losses, evaluate/stop on shared L_data.")
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--dz-scales", default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3")
    p.add_argument("--tv-weight", type=float, default=1e-4)
    p.add_argument("--lac-alpha", type=float, default=0.5)
    p.add_argument("--cases", default="all")
    p.add_argument("--outdir", default="comparison/semantic_dz_scan_fair")
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--early-exit", choices=["off", "on"], default="on")
    p.add_argument("--target-mode", choices=["absolute", "relative", "baseline_median"], default="baseline_median")
    p.add_argument("--target-value", type=float, default=0.90, help="absolute threshold or relative ratio.")
    p.add_argument("--target-eps", type=float, default=1e-6)
    p.add_argument("--target-k", type=int, default=3)
    return p.parse_args()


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


def build_baseline_targets(
    ns,
    seeds: List[int],
    dz_scales: List[float],
    epochs: int,
    tv_weight: float,
    lac_alpha: float,
    needed_planes: List[str],
) -> pd.DataFrame:
    default_dz = float(ns["dz"])
    rows = []
    plane_to_case = {"single": "S-base", "dual": "D-base"}
    lookup = {c.case_id: c for c in CASE_DEFS}
    for pl in sorted(set(needed_planes)):
        case_def = lookup[plane_to_case[pl]]
        for sc in dz_scales:
            dz_used = default_dz * sc
            vals = []
            for sd in seeds:
                res = train_one(
                    ns=ns,
                    case_def=case_def,
                    seed=sd,
                    epochs=epochs,
                    dz_used=dz_used,
                    tv_weight=tv_weight,
                    lac_alpha=lac_alpha,
                    early_exit=False,
                    target_mode="absolute",
                    target_value=-np.inf,
                    target_abs=None,
                    target_eps=0.0,
                    target_k=1,
                )
                vals.append(float(res["l_data_best"]))
            rows.append({
                "plane": pl,
                "dz_scale": float(sc),
                "target_l_data": float(np.median(vals)),
                "n": int(len(vals)),
            })
            print(f"[target] plane={pl} dz_scale={sc:g} baseline_median_l_data={np.median(vals):.6g}")
    return pd.DataFrame(rows)


def write_report(args, outdir, df_summary, best_df, paired_df, fig_path, target_df):
    path = os.path.join(outdir, "fair_ldata_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Fair Shared-L_data dz Scan Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Setup\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- dz_scales: `{args.dz_scales}`\n")
        f.write(f"- early_exit: `{args.early_exit}`\n")
        f.write(f"- target_mode: `{args.target_mode}`\n")
        f.write(f"- target_value: `{args.target_value}`\n")
        f.write(f"- target_eps: `{args.target_eps}`\n")
        f.write(f"- target_k: `{args.target_k}`\n\n")

        if target_df is not None and not target_df.empty:
            f.write("## Baseline-Median Target Table\n\n```text\n")
            f.write(target_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
            f.write("\n```\n\n")

        f.write("## Best dz by Case (phase RMSE)\n\n```text\n")
        f.write(best_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        f.write("## Summary by Case and dz\n\n```text\n")
        f.write(df_summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        if paired_df is not None and not paired_df.empty:
            f.write("## Paired-Seed Stats\n\n")
            f.write("Positive `mean_improvement_b_over_a` favors case_b.\n\n```text\n")
            f.write(paired_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
            f.write("\n```\n\n")

        f.write("## Outputs\n")
        f.write(f"- figure: `{fig_path}`\n")
        f.write(f"- report: `{path}`\n")
    return path


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    case_defs = select_cases(args.cases)
    if ns.get("_und_arr") is None and any(c.plane == "dual" for c in case_defs):
        raise RuntimeError("Dual-plane cases requested but UndZ data is missing. Check notebook variable `name4`.")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dz_scales = [float(x.strip()) for x in args.dz_scales.split(",") if x.strip()]
    default_dz = float(ns["dz"])

    target_df = pd.DataFrame()
    target_lookup: Dict[Tuple[str, float], float] = {}
    if args.target_mode == "baseline_median":
        needed_planes = sorted({c.plane for c in case_defs})
        target_df = build_baseline_targets(
            ns=ns,
            seeds=seeds,
            dz_scales=dz_scales,
            epochs=args.epochs,
            tv_weight=args.tv_weight,
            lac_alpha=args.lac_alpha,
            needed_planes=needed_planes,
        )
        for _, r in target_df.iterrows():
            target_lookup[(str(r["plane"]), float(r["dz_scale"]))] = float(r["target_l_data"])
        target_df.to_csv(os.path.join(args.outdir, "baseline_median_targets.csv"), index=False)

    rows = []
    total = len(case_defs) * len(dz_scales) * len(seeds)
    done = 0
    for c in case_defs:
        for sc in dz_scales:
            dz_used = default_dz * sc
            for sd in seeds:
                target_abs = None
                if args.target_mode == "baseline_median":
                    target_abs = target_lookup.get((c.plane, float(sc)))
                res = train_one(
                    ns=ns,
                    case_def=c,
                    seed=sd,
                    epochs=args.epochs,
                    dz_used=dz_used,
                    tv_weight=args.tv_weight,
                    lac_alpha=args.lac_alpha,
                    early_exit=(args.early_exit == "on"),
                    target_mode=args.target_mode,
                    target_value=args.target_value,
                    target_abs=target_abs,
                    target_eps=args.target_eps,
                    target_k=args.target_k,
                )
                rows.append(res)
                done += 1
                print(f"[{done}/{total}] case={c.case_id} seed={sd} dz_scale={sc:g} done")

    df_runs = pd.DataFrame(rows)
    df_runs["epoch_to_target_capped"] = df_runs["epoch_to_target"].where(
        df_runs["reached_target"] == 1, df_runs["configured_epochs"]
    )
    df_summary = summarize_by_case_dz(df_runs)
    best_df = pick_best_dz(df_summary)

    paired_frames = []
    for metric, hib in [("phase_rmse_full", False), ("epoch_to_target_capped", False)]:
        paired_frames.append(paired_seed_stats(df_runs[df_runs["dz_scale"] == 1.0], metric, hib, int(args.bootstrap_samples)))
    paired_df = pd.concat([x for x in paired_frames if not x.empty], ignore_index=True) if paired_frames else pd.DataFrame()

    all_runs_csv = os.path.join(args.outdir, "all_runs.csv")
    summary_csv = os.path.join(args.outdir, "summary_by_case_dz.csv")
    best_csv = os.path.join(args.outdir, "best_dz_by_case.csv")
    paired_csv = os.path.join(args.outdir, "paired_seed_stats.csv")
    df_runs.to_csv(all_runs_csv, index=False)
    df_summary.to_csv(summary_csv, index=False)
    best_df.to_csv(best_csv, index=False)
    paired_df.to_csv(paired_csv, index=False)

    fig_path = make_figures(df_summary, args.outdir)
    report_path = write_report(args, args.outdir, df_summary, best_df, paired_df, fig_path, target_df)

    print("Completed fair shared-L_data dz scan.")
    print("all runs:", all_runs_csv)
    print("summary:", summary_csv)
    print("best dz:", best_csv)
    print("paired stats:", paired_csv)
    if args.target_mode == "baseline_median":
        print("targets:", os.path.join(args.outdir, "baseline_median_targets.csv"))
    print("figure:", fig_path)
    print("report:", report_path)


if __name__ == "__main__":
    main()
