#!/usr/bin/env python3
import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import List

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

# Ensure project root import works when called as script.
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.arch_compare.run_arch_loss_dz_scan import (
    build_cases,
    build_model,
    invert_tensor,
    load_notebook_runtime,
    maybe_reduce_lr,
    evaluate_phase,
)
from tools.arch_compare.run_dz_only_calibration import calibrate_one as dzonly_calibrate_one


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_single_nm_loss_bundle(ns):
    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)

    def phase_from_output(model_output):
        return tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0

    def _angular_spectrum_with_dz(ph, amp, dz_signed):
        cls = ns["Class"]
        dx = tf.cast(cls.dx, tf.float32)
        lamb = tf.cast(cls.lamb, tf.float32)
        na = tf.cast(ns["NA"], tf.float32)

        m = tf.shape(ph)[0]
        idx = tf.range(-m // 2, m // 2, dtype=tf.float32)
        lpad = tf.cast(m, tf.float32) * dx
        fx = idx / lpad
        fxg, fyg = tf.meshgrid(fx, fx, indexing="xy")

        uph = tf.cast(ph, tf.complex64) * tf.complex(tf.zeros_like(ph, dtype=tf.float32), tf.ones_like(ph, dtype=tf.float32))
        a = tf.sqrt(tf.cast(amp, tf.complex64))
        u_in = a * tf.exp(uph)

        f_max = na / lamb
        pupil = tf.cast((fxg * fxg + fyg * fyg) <= (f_max * f_max), tf.complex64)

        root = 1.0 - (lamb * lamb) * (fxg * fxg + fyg * fyg)
        root_c = tf.complex(tf.nn.relu(root), tf.zeros_like(root))
        k = tf.cast(2.0 * np.pi, tf.float32) / lamb
        phase = tf.cast(k, tf.complex64) * tf.cast(dz_signed, tf.complex64) * tf.sqrt(root_c)
        h = tf.exp(tf.complex(tf.zeros_like(tf.math.real(phase)), tf.math.real(phase)))
        h = h * pupil

        u_ft = tf.signal.ifftshift(tf.signal.fft2d(tf.signal.fftshift(u_in)))
        u_ft = u_ft * tf.cast(h, tf.complex64)
        u_out = tf.signal.ifftshift(tf.signal.ifft2d(tf.signal.fftshift(u_ft)))
        return tf.abs(u_out) ** 2

    def forward_plus(ph, dz_signed):
        if str(ns.get("Phys_model_type", "")).lower() == "angular_spectrum":
            return tf.cast(_angular_spectrum_with_dz(ph, tf.cast(ns["amp"], tf.float32), tf.cast(dz_signed, tf.float32)), tf.float32)
        # Fallback (non-differentiable w.r.t dz): keep legacy behavior.
        ns["Class"].Z = float(dz_signed.numpy()) if tf.is_tensor(dz_signed) else float(dz_signed)
        y = getattr(ns["Class"], ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
        return tf.math.real(tf.cast(y, tf.complex64))

    def zscore(x):
        x = tf.cast(x, tf.float32)
        mu = tf.reduce_mean(x)
        sd = tf.math.reduce_std(x)
        return (x - mu) / (sd + 1e-6)

    def nm_loss(ph, dz_signed):
        return tf.reduce_mean(tf.math.squared_difference(zscore(forward_plus(ph, dz_signed)), zscore(up)))

    def l_data(ph, dz_signed):
        return tf.reduce_mean(tf.math.squared_difference(forward_plus(ph, dz_signed), up))

    return phase_from_output, nm_loss, l_data


def train_single_run(
    ns,
    seed: int,
    epochs: int,
    lambda_inv: float,
    lambda_dz: float,
    dz_prior_mode: str,
    dz_prior_center: float,
    dz_prior_abs: float,
    dz_init_scale: float,
    dz_min_scale: float,
    dz_max_scale: float,
    dz_update_every: int,
    dz_search_step: float,
    dz_search_radius: int,
    dz_warmup_epochs: int,
    dz_accept_margin: float,
    dz_accept_rel: float,
    dz_tie_tol: float,
    dz_update_metric: str,
    dz_update_mix_beta: float,
    dz_norm_ema_beta: float,
    dz_norm_eps: float,
    dz_update_method: str,
    dz_lr: float,
    dz_grad_scale: float,
    dz_grad_clip: float,
):
    set_seed(seed)
    # IMPORTANT: treat this as prior/approximate dz, not exact truth.
    base_dz = float(dz_prior_abs)
    use_dz_prior = str(dz_prior_mode).lower() in {"anchor", "on", "true", "yes", "1"}
    dz_center = float(dz_prior_center)
    y = tf.cast(ns["Ground_truth"], tf.float32)
    x = tf.cast(ns["inputCNN"], tf.float32)

    case = [c for c in build_cases(["single"], ["IN"], ["Nm"]) if c.case_id == "S-IN-Nm"][0]
    model = build_model(ns, case.arch_key, 32, 4, 64, 2, 32, 0.0)
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(ns["LR"]))

    phase_from_output, nm_loss, l_data = build_single_nm_loss_bundle(ns)

    ema_l_data = None

    def dz_update_obj_tensor(ph, dz_signed, ema_scale=None):
        metric = str(dz_update_metric).lower()
        ldata_t = tf.cast(l_data(ph, dz_signed), tf.float32)
        denom = tf.constant(float(max(dz_norm_eps, ema_scale if ema_scale is not None else float(ldata_t.numpy()))), dtype=tf.float32)
        if metric == "nm":
            return tf.cast(nm_loss(ph, dz_signed), tf.float32)
        if metric == "ldata":
            return ldata_t
        if metric == "ldata_norm":
            return ldata_t / denom
        if metric == "mixed":
            return tf.cast(nm_loss(ph, dz_signed), tf.float32) + float(dz_update_mix_beta) * ldata_t
        if metric == "mixed_norm":
            return tf.cast(nm_loss(ph, dz_signed), tf.float32) + float(dz_update_mix_beta) * (ldata_t / denom)
        return ldata_t

    def dz_update_obj_float(ph, dz_signed, ema_scale=None):
        return float(dz_update_obj_tensor(ph, dz_signed, ema_scale=ema_scale).numpy())

    # dz parameterization: dz_scale = dz_min + (dz_max-dz_min) * sigmoid(dz_u)
    lo = float(dz_min_scale)
    hi = float(dz_max_scale)
    init = float(np.clip(float(dz_init_scale), lo + 1e-6, hi - 1e-6))
    p = (init - lo) / max(1e-12, (hi - lo))
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    dz_u = tf.Variable(np.log(p / (1.0 - p)), dtype=tf.float32, trainable=True, name="dz_u")
    dz_opt = tf.keras.optimizers.Adam(learning_rate=float(dz_lr))
    dz_scale_cur = init

    best_total = np.inf
    best_epoch = -1
    best_weights = None
    best_dz_scale = float(dz_scale_cur)
    bad_epochs = 0

    hist = {
        "epoch": [],
        "train_total": [],
        "train_obj_nm": [],
        "l_data": [],
        "dz_scale": [],
        "dz_used": [],
        "lr": [],
        "dz_update_accepted": [],
    }
    dz_accept_count = 0
    dz_reject_count = 0

    t0 = time.perf_counter()
    for ep in range(int(epochs)):
        do_dz = int(dz_update_every) > 0 and (ep + 1) >= int(max(0, dz_warmup_epochs)) and ((ep + 1) % int(dz_update_every) == 0)
        use_grad_joint = str(dz_update_method).lower() == "gradient"
        ema_for_obj = ema_l_data

        with tf.GradientTape(persistent=(use_grad_joint and do_dz)) as tape_theta:
            dz_scale_t = tf.cast(lo, tf.float32) + (tf.cast(hi - lo, tf.float32) * tf.sigmoid(dz_u))
            dz_used_t = tf.cast(base_dz, tf.float32) * dz_scale_t
            ns["Class"].Z = dz_used_t
            ns["Class2"].Z = -dz_used_t
            pred = model(x, training=True)
            ph = phase_from_output(pred)
            obj_nm = tf.cast(nm_loss(ph, dz_used_t), tf.float32)
            x_inv = invert_tensor(x)
            pred_inv = model(x_inv, training=True)
            pred_inv_back = invert_tensor(pred_inv)
            inv_cons = tf.reduce_mean(tf.math.squared_difference(pred, pred_inv_back))
            dz_reg = tf.constant(0.0, dtype=tf.float32)
            if use_dz_prior and float(lambda_dz) > 0.0:
                dz_reg = tf.math.squared_difference(
                    dz_scale_t,
                    tf.constant(float(dz_center), dtype=tf.float32),
                )
            # Joint objective: same loss is used for CNN and dz updates.
            total = obj_nm + float(lambda_inv) * inv_cons + float(lambda_dz) * dz_reg
            dz_obj_for_update_tape = dz_update_obj_tensor(ph, dz_used_t, ema_scale=ema_for_obj)
            if use_dz_prior and float(lambda_dz) > 0.0:
                dz_obj_for_update_tape = dz_obj_for_update_tape + float(lambda_dz) * tf.math.squared_difference(
                    dz_scale_t, tf.constant(float(dz_center), dtype=tf.float32)
                )

        train_vars = list(model.trainable_variables)
        grads = tape_theta.gradient(total, train_vars)
        optimizer.apply_gradients(zip(grads, train_vars))

        l_data_t = tf.cast(l_data(ph, dz_used_t), tf.float32)
        l_data_t_v = float(l_data_t.numpy())
        if ema_l_data is None:
            ema_l_data = l_data_t_v
        else:
            b = float(dz_norm_ema_beta)
            ema_l_data = b * ema_l_data + (1.0 - b) * l_data_t_v

        dz_updated = 0
        dz_grad_v = np.nan
        dz_obj_v = np.nan
        dz_fd_plus = np.nan
        dz_fd_minus = np.nan
        if use_grad_joint and do_dz:
            dz_grad = tape_theta.gradient(dz_obj_for_update_tape, dz_u)
            if dz_grad is not None:
                dz_grad_v = float(dz_grad.numpy())
                if np.isfinite(dz_grad_v):
                    dz_g = tf.clip_by_value(tf.cast(dz_grad_scale, tf.float32) * dz_grad, -float(dz_grad_clip), float(dz_grad_clip))
                    dz_opt.apply_gradients([(dz_g, dz_u)])
                    dz_accept_count += 1
                    dz_updated = 1
                else:
                    dz_reject_count += 1
            else:
                dz_reject_count += 1
            dz_obj_v = float(dz_obj_for_update_tape.numpy())
        elif (not use_grad_joint) and do_dz:
            cand = []
            for k in range(-int(dz_search_radius), int(dz_search_radius) + 1):
                s = float(dz_scale_cur) + float(k) * float(dz_search_step)
                s = float(np.clip(s, float(dz_min_scale), float(dz_max_scale)))
                cand.append(s)
            cand = sorted(set(cand))

            # Evaluate current dz first.
            ns["Class"].Z = float(base_dz * float(dz_scale_cur))
            ns["Class2"].Z = -float(base_dz * float(dz_scale_cur))
            pred_cur = model(x, training=False)
            ph_cur = phase_from_output(pred_cur)
            cur_obj = dz_update_obj_float(ph_cur, tf.cast(base_dz * float(dz_scale_cur), tf.float32), ema_scale=ema_l_data)
            if use_dz_prior and float(lambda_dz) > 0.0:
                cur_obj += float(lambda_dz) * (float(dz_scale_cur) - float(dz_center)) ** 2

            evals = [(float(dz_scale_cur), float(cur_obj))]
            for s in cand:
                ns["Class"].Z = float(base_dz * s)
                ns["Class2"].Z = -float(base_dz * s)
                pred_eval = model(x, training=False)
                ph_eval = phase_from_output(pred_eval)
                obj_eval = dz_update_obj_float(ph_eval, tf.cast(base_dz * s, tf.float32), ema_scale=ema_l_data)
                if use_dz_prior and float(lambda_dz) > 0.0:
                    obj_eval += float(lambda_dz) * (float(s) - float(dz_center)) ** 2
                evals.append((float(s), float(obj_eval)))

            # Avoid directional bias from candidate iteration order:
            # pick minimal objective; if near-tie, prefer dz closest to current value.
            min_obj = min(v for _, v in evals)
            tie = [(s, v) for s, v in evals if v <= (min_obj + float(dz_tie_tol))]

            # If multiple nearest candidates tie (e.g., symmetric +/- step) and current is not one
            # of them, treat as ambiguous and keep dz unchanged to avoid directional drift.
            dists = [abs(s - float(dz_scale_cur)) for s, _ in tie]
            min_dist = min(dists) if dists else 0.0
            nearest = [(s, v) for (s, v), d in zip(tie, dists) if abs(d - min_dist) <= 1e-15]
            nearest_has_current = any(abs(s - float(dz_scale_cur)) <= 1e-15 for s, _ in nearest)
            ambiguous = (len(nearest) > 1 and not nearest_has_current)

            if ambiguous:
                dz_reject_count += 1
            else:
                tie.sort(key=lambda t: (t[1], abs(t[0] - float(dz_scale_cur))))
                best_s, best_obj = tie[0]
                improve_need = float(dz_accept_margin) + float(dz_accept_rel) * abs(float(cur_obj))
                if best_obj <= (cur_obj - improve_need):
                    dz_scale_cur = float(best_s)
                    dz_accept_count += 1
                    dz_updated = 1
                else:
                    dz_reject_count += 1

        if use_grad_joint and do_dz:
            s0 = float((tf.cast(lo, tf.float32) + (tf.cast(hi - lo, tf.float32) * tf.sigmoid(dz_u))).numpy())
            eps = float(max(1e-6, dz_search_step))
            for name, sval in [("plus", min(hi, s0 + eps)), ("minus", max(lo, s0 - eps))]:
                ns["Class"].Z = float(base_dz * float(sval))
                ns["Class2"].Z = -float(base_dz * float(sval))
                pred_fd = model(x, training=False)
                ph_fd = phase_from_output(pred_fd)
                v = dz_update_obj_float(ph_fd, tf.cast(base_dz * float(sval), tf.float32), ema_scale=ema_l_data)
                if name == "plus":
                    dz_fd_plus = v
                else:
                    dz_fd_minus = v

        total_v = float(total.numpy())
        obj_v = float(obj_nm.numpy())
        dz_scale_cur = float((tf.cast(lo, tf.float32) + (tf.cast(hi - lo, tf.float32) * tf.sigmoid(dz_u))).numpy())
        dz_used_cur = float(base_dz * dz_scale_cur)
        ns["Class"].Z = float(dz_used_cur)
        ns["Class2"].Z = -float(dz_used_cur)
        pred_eval = model(x, training=False)
        ph_eval = phase_from_output(pred_eval)
        l_data_v = float(l_data(ph_eval, tf.cast(dz_used_cur, tf.float32)).numpy())
        lr_v = float(tf.keras.backend.get_value(optimizer.learning_rate))

        hist["epoch"].append(ep + 1)
        hist["train_total"].append(total_v)
        hist["train_obj_nm"].append(obj_v)
        hist["l_data"].append(l_data_v)
        hist["dz_scale"].append(float(dz_scale_cur))
        hist["dz_used"].append(float(dz_used_cur))
        hist["lr"].append(lr_v)
        hist["dz_update_accepted"].append(int(dz_updated))
        hist.setdefault("dz_grad", []).append(float(dz_grad_v))
        hist.setdefault("dz_obj", []).append(float(dz_obj_v))
        hist.setdefault("dz_ema_l_data", []).append(float(ema_l_data if ema_l_data is not None else np.nan))
        hist.setdefault("dz_fd_plus", []).append(float(dz_fd_plus))
        hist.setdefault("dz_fd_minus", []).append(float(dz_fd_minus))

        if total_v < best_total:
            best_total = total_v
            best_epoch = ep + 1
            best_weights = model.get_weights()
            best_dz_scale = float(dz_scale_cur)

        best_total, bad_epochs, _ = maybe_reduce_lr(
            optimizer=optimizer,
            best_loss=best_total,
            bad_epochs=bad_epochs,
            current_loss=total_v,
            factor=float(ns["LR_reduce_fac"]),
            patience=int(ns["LR_patiece"]),
        )

        if use_grad_joint and do_dz:
            del tape_theta

    observed_epochs = len(hist["epoch"])
    if best_weights is not None:
        model.set_weights(best_weights)
        dz_scale_cur = float(best_dz_scale)

    dz_scale_final = float(dz_scale_cur)
    dz_used_final = base_dz * dz_scale_final
    ns["Class"].Z = float(dz_used_final)
    ns["Class2"].Z = -float(dz_used_final)

    pred = model(x, training=False)
    dphase = tf.squeeze(pred, axis=[0, -1]).numpy()
    ph0 = tf.squeeze(x, axis=[0, -1]).numpy()
    pred_phase = dphase + ph0
    metrics = evaluate_phase(ns, pred_phase)

    out = {
        "case_id": "S-IN-Nm",
        "seed": int(seed),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "selected_epoch": int(best_epoch if best_epoch > 0 else observed_epochs),
        "dz_prior_abs": float(base_dz),
        "dz_prior_mode": str(dz_prior_mode),
        "dz_prior_center": float(dz_center),
        "dz_update_metric": str(dz_update_metric),
        "dz_update_mix_beta": float(dz_update_mix_beta),
        "dz_scale_init": float(dz_init_scale),
        "dz_scale_final": float(dz_scale_final),
        "dz_used_final": float(dz_used_final),
        "best_train_total": float(np.min(hist["train_total"])) if hist["train_total"] else np.nan,
        "final_train_total": float(hist["train_total"][-1]) if hist["train_total"] else np.nan,
        "best_nm_obj": float(np.min(hist["train_obj_nm"])) if hist["train_obj_nm"] else np.nan,
        "best_l_data": float(np.min(hist["l_data"])) if hist["l_data"] else np.nan,
        "dz_accept_count": int(dz_accept_count),
        "dz_reject_count": int(dz_reject_count),
        "time_sec_total": float(time.perf_counter() - t0),
    }
    out.update(metrics)
    return out, pd.DataFrame(hist), pred_phase, np.array(ns["true_phase"])


def plot_history(df_hist: pd.DataFrame, out_png: str):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(df_hist["epoch"], df_hist["train_total"], label="total")
    ax[0].plot(df_hist["epoch"], df_hist["train_obj_nm"], label="nm_obj")
    ax[0].plot(df_hist["epoch"], df_hist["l_data"], label="l_data")
    ax[0].set_title("Loss History")
    ax[0].set_xlabel("epoch")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)

    ax[1].plot(df_hist["epoch"], df_hist["dz_scale"], color="tab:green")
    ax[1].set_title("Learned dz_scale")
    ax[1].set_xlabel("epoch")
    ax[1].grid(alpha=0.3)

    ax[2].plot(df_hist["epoch"], df_hist["dz_used"], color="tab:purple")
    ax[2].set_title("Learned dz_used")
    ax[2].set_xlabel("epoch")
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_phase_pair(true_phase: np.ndarray, pred_phase: np.ndarray, out_png: str, title: str):
    vmin = float(min(np.min(true_phase), np.min(pred_phase)))
    vmax = float(max(np.max(true_phase), np.max(pred_phase)))
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.8))
    im0 = ax[0].imshow(true_phase, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[0].set_title("Truth phase")
    ax[0].axis("off")
    fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)
    im1 = ax[1].imshow(pred_phase, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[1].set_title("Predicted phase (learnable dz)")
    ax[1].axis("off")
    fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def compute_convergence_metrics(df_hist: pd.DataFrame, target_scale: float, tol: float, stable_k: int):
    vals = df_hist["dz_scale"].astype(float).values
    epochs = df_hist["epoch"].astype(int).values
    err = np.abs(vals - float(target_scale))
    hit_mask = err <= float(tol)
    first_hit_epoch = int(epochs[np.argmax(hit_mask)]) if np.any(hit_mask) else np.nan
    if np.any(hit_mask):
        idx = np.where(hit_mask)[0]
        last_hit_epoch = int(epochs[idx[-1]])
    else:
        last_hit_epoch = np.nan
    k = int(max(1, stable_k))
    tail = vals[-k:] if len(vals) >= k else vals
    stable_tail = bool(np.max(np.abs(tail - float(target_scale))) <= float(tol))
    return {
        "target_scale": float(target_scale),
        "tol": float(tol),
        "stable_k": int(k),
        "first_hit_epoch": first_hit_epoch,
        "last_hit_epoch": last_hit_epoch,
        "hit_epochs_count": int(np.sum(hit_mask)),
        "final_abs_err_to_target": float(abs(vals[-1] - float(target_scale))),
        "stable_in_tail": int(stable_tail),
        "converged_to_target": int(stable_tail and (abs(vals[-1] - float(target_scale)) <= float(tol))),
    }


def main():
    ap = argparse.ArgumentParser(description="Learnable-dz pilot on one case (S-IN-Nm).")
    ap.add_argument("--notebook", default="Zero CNN.ipynb")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--outdir", default="comparison/learnable_dz_single_case")
    ap.add_argument("--lambda-inv", type=float, default=0.03)
    ap.add_argument("--lambda-dz", type=float, default=0.0, help="Regularization weight on dz-scale prior anchor.")
    ap.add_argument("--dz-prior-mode", choices=["none", "anchor"], default="none", help="none: no dz prior attraction; anchor: penalize deviation from dz_prior_center.")
    ap.add_argument("--dz-prior-center", type=float, default=1.0, help="Prior center used only when dz-prior-mode=anchor.")
    ap.add_argument("--dz-prior-abs", type=float, default=None, help="Approximate prior dz value. If omitted, use notebook dz.")
    ap.add_argument("--dz-offset-ratio", type=float, default=0.3, help="Default physical offset ratio around dz_prior_abs (e.g., 0.3 => +/-30%).")
    ap.add_argument("--dz-offset-abs-max", type=float, default=None, help="Optional absolute max offset around dz_prior_abs (meters). Overrides dz-offset-ratio if set.")
    ap.add_argument("--dz-min-abs", type=float, default=None, help="Optional explicit min absolute dz (meters).")
    ap.add_argument("--dz-max-abs", type=float, default=None, help="Optional explicit max absolute dz (meters).")
    ap.add_argument("--dz-init-scale", type=float, default=1.0)
    ap.add_argument("--dz-init-scales", type=str, default="", help="Optional CSV list of per-seed dz init scales; length 1 or = number of seeds.")
    ap.add_argument("--dz-min-scale", type=float, default=0.05)
    ap.add_argument("--dz-max-scale", type=float, default=3.0)
    ap.add_argument("--dz-update-every", type=int, default=1, help="Update dz scale every N epochs.")
    ap.add_argument("--dz-search-step", type=float, default=0.02, help="Local dz scale search step.")
    ap.add_argument("--dz-search-radius", type=int, default=2, help="Search +/- radius around current dz scale.")
    ap.add_argument("--dz-warmup-epochs", type=int, default=0, help="Do not update dz before this epoch.")
    ap.add_argument("--dz-accept-margin", type=float, default=1e-6, help="Absolute improvement required for dz update.")
    ap.add_argument("--dz-accept-rel", type=float, default=1e-3, help="Relative improvement fraction required for dz update.")
    ap.add_argument("--dz-tie-tol", type=float, default=1e-6, help="Treat near-equal dz objectives as ties; choose dz closest to current.")
    ap.add_argument("--dz-update-metric", choices=["nm", "ldata", "ldata_norm", "mixed", "mixed_norm"], default="ldata", help="Metric used only for dz-coordinate update.")
    ap.add_argument("--dz-update-mix-beta", type=float, default=1.0, help="Weight of l_data in mixed dz update metric.")
    ap.add_argument("--dz-norm-ema-beta", type=float, default=0.95, help="EMA beta for normalized dz metrics (ldata_norm/mixed_norm).")
    ap.add_argument("--dz-norm-eps", type=float, default=1e-8, help="Numerical epsilon for normalized dz metrics.")
    ap.add_argument("--dz-update-method", choices=["gradient", "search"], default="gradient", help="How dz is updated.")
    ap.add_argument("--dz-lr", type=float, default=5e-2, help="Learning rate for dz in gradient mode.")
    ap.add_argument("--dz-grad-scale", type=float, default=200.0, help="Scale multiplier for dz gradient in gradient mode.")
    ap.add_argument("--dz-grad-clip", type=float, default=20.0, help="Clip threshold for scaled dz gradient.")
    ap.add_argument("--conv-target-scale", type=float, default=1.0, help="Target dz scale for convergence diagnostics.")
    ap.add_argument("--conv-tol", type=float, default=0.02, help="Tolerance around target dz scale for convergence diagnostics.")
    ap.add_argument("--conv-stable-k", type=int, default=20, help="Last-K epochs used to define stable convergence.")
    ap.add_argument("--run-gt-sanity", action="store_true", help="Also run dz-only GT sanity calibration for same initial scales.")
    ap.add_argument("--gt-sanity-iters", type=int, default=200)
    ap.add_argument("--gt-sanity-lr", type=float, default=1e-2)
    ap.add_argument("--gt-sanity-fd-eps", type=float, default=1e-3)
    ap.add_argument("--gt-sanity-objective", choices=["ldata_plus", "ldata_dual"], default="ldata_dual")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    dz_prior_abs = float(args.dz_prior_abs) if args.dz_prior_abs is not None else float(ns["dz"])
    print(f"Using approximate dz prior: {dz_prior_abs} (not exact truth)")
    # Prefer physically bounded dz range around prior value.
    eps_abs = 1e-12
    if args.dz_min_abs is not None and args.dz_max_abs is not None:
        dz_min_abs = max(float(args.dz_min_abs), eps_abs)
        dz_max_abs = max(float(args.dz_max_abs), dz_min_abs + eps_abs)
    else:
        if args.dz_offset_abs_max is not None:
            off = max(float(args.dz_offset_abs_max), 0.0)
        else:
            off = max(float(args.dz_offset_ratio), 0.0) * float(dz_prior_abs)
        dz_min_abs = max(float(dz_prior_abs) - off, eps_abs)
        dz_max_abs = max(float(dz_prior_abs) + off, dz_min_abs + eps_abs)
    dz_min_scale_eff = float(dz_min_abs / float(dz_prior_abs))
    dz_max_scale_eff = float(dz_max_abs / float(dz_prior_abs))
    # Keep explicit CLI scale bounds as hard clamps for safety.
    dz_min_scale_eff = max(dz_min_scale_eff, float(args.dz_min_scale))
    dz_max_scale_eff = min(dz_max_scale_eff, float(args.dz_max_scale))
    if dz_max_scale_eff <= dz_min_scale_eff:
        dz_min_scale_eff = float(args.dz_min_scale)
        dz_max_scale_eff = float(args.dz_max_scale)
    print(
        f"Effective dz bounds: abs=[{dz_min_abs:.6g}, {dz_max_abs:.6g}] m, "
        f"scale=[{dz_min_scale_eff:.4f}, {dz_max_scale_eff:.4f}]"
    )
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    init_scales = [float(x.strip()) for x in str(args.dz_init_scales).split(",") if x.strip()]
    if init_scales:
        if len(init_scales) == 1:
            init_scales = init_scales * len(seeds)
        elif len(init_scales) != len(seeds):
            raise ValueError(
                f"--dz-init-scales length must be 1 or equal to number of seeds ({len(seeds)}), got {len(init_scales)}"
            )
    else:
        init_scales = [float(args.dz_init_scale)] * len(seeds)
    rows = []
    conv_rows = []

    for i, (sd, init_scale) in enumerate(zip(seeds, init_scales), 1):
        run_out, hist_df, pred_phase, true_phase = train_single_run(
            ns=ns,
            seed=sd,
            epochs=int(args.epochs),
            lambda_inv=float(args.lambda_inv),
            lambda_dz=float(args.lambda_dz),
            dz_prior_mode=str(args.dz_prior_mode),
            dz_prior_center=float(args.dz_prior_center),
            dz_prior_abs=float(dz_prior_abs),
            dz_init_scale=float(init_scale),
            dz_min_scale=float(dz_min_scale_eff),
            dz_max_scale=float(dz_max_scale_eff),
            dz_update_every=int(args.dz_update_every),
            dz_search_step=float(args.dz_search_step),
            dz_search_radius=int(args.dz_search_radius),
            dz_warmup_epochs=int(args.dz_warmup_epochs),
            dz_accept_margin=float(args.dz_accept_margin),
            dz_accept_rel=float(args.dz_accept_rel),
            dz_tie_tol=float(args.dz_tie_tol),
            dz_update_metric=str(args.dz_update_metric),
            dz_update_mix_beta=float(args.dz_update_mix_beta),
            dz_norm_ema_beta=float(args.dz_norm_ema_beta),
            dz_norm_eps=float(args.dz_norm_eps),
            dz_update_method=str(args.dz_update_method),
            dz_lr=float(args.dz_lr),
            dz_grad_scale=float(args.dz_grad_scale),
            dz_grad_clip=float(args.dz_grad_clip),
        )
        rows.append(run_out)
        hist_csv = outdir / f"seed{sd}_history.csv"
        hist_png = outdir / f"seed{sd}_history.png"
        phase_png = outdir / f"seed{sd}_phase_compare.png"
        hist_df.to_csv(hist_csv, index=False)
        conv = compute_convergence_metrics(
            df_hist=hist_df,
            target_scale=float(args.conv_target_scale),
            tol=float(args.conv_tol),
            stable_k=int(args.conv_stable_k),
        )
        conv_rows.append(
            {
                "mode": "joint",
                "seed": int(sd),
                "dz_scale_init": float(init_scale),
                "dz_scale_final": float(run_out["dz_scale_final"]),
                **conv,
            }
        )
        plot_history(hist_df, str(hist_png))
        plot_phase_pair(
            true_phase=true_phase,
            pred_phase=pred_phase,
            out_png=str(phase_png),
            title=f"S-IN-Nm learnable dz | seed={sd} | dz_scale_final={run_out['dz_scale_final']:.4f}",
        )
        print(f"[{i}/{len(seeds)}] seed={sd} dz_scale_final={run_out['dz_scale_final']:.4f} rmse={run_out['phase_rmse_full']:.5f}")

    df = pd.DataFrame(rows).sort_values("phase_rmse_full").reset_index(drop=True)
    all_csv = outdir / "learnable_dz_all_runs.csv"
    sum_csv = outdir / "learnable_dz_summary.csv"
    df.to_csv(all_csv, index=False)

    summary = {
        "n": int(len(df)),
        "phase_rmse_mean": float(df["phase_rmse_full"].mean()),
        "phase_rmse_std": float(df["phase_rmse_full"].std(ddof=1)) if len(df) > 1 else 0.0,
        "phase_rmse_best": float(df["phase_rmse_full"].min()),
        "phase_ssim_mean": float(df["phase_ssim_full"].mean()),
        "dz_scale_final_mean": float(df["dz_scale_final"].mean()),
        "dz_scale_final_std": float(df["dz_scale_final"].std(ddof=1)) if len(df) > 1 else 0.0,
        "dz_scale_final_min": float(df["dz_scale_final"].min()),
        "dz_scale_final_max": float(df["dz_scale_final"].max()),
        "best_seed": int(df.iloc[0]["seed"]),
        "best_seed_dz_scale_final": float(df.iloc[0]["dz_scale_final"]),
    }
    pd.DataFrame([summary]).to_csv(sum_csv, index=False)

    conv_csv = outdir / "learnable_dz_convergence.csv"
    df_conv = pd.DataFrame(conv_rows).sort_values(["seed"]).reset_index(drop=True)
    df_conv.to_csv(conv_csv, index=False)

    mode_rows = list(conv_rows)
    if bool(args.run_gt_sanity):
        phase_gt = np.array(ns["true_phase"], dtype=np.float32)
        for sd, init_scale in zip(seeds, init_scales):
            gt_row, gt_hist = dzonly_calibrate_one(
                ns=ns,
                phase=phase_gt,
                source="gt",
                init_scale=float(init_scale),
                dz_prior_abs=float(dz_prior_abs),
                objective=str(args.gt_sanity_objective),
                dz_min_scale=float(dz_min_scale_eff),
                dz_max_scale=float(dz_max_scale_eff),
                iters=int(args.gt_sanity_iters),
                lr=float(args.gt_sanity_lr),
                fd_eps=float(args.gt_sanity_fd_eps),
                tol=1e-10,
            )
            gt_conv = compute_convergence_metrics(
                df_hist=gt_hist.rename(columns={"iter": "epoch"}),
                target_scale=float(args.conv_target_scale),
                tol=float(args.conv_tol),
                stable_k=int(args.conv_stable_k),
            )
            mode_rows.append(
                {
                    "mode": "gt_sanity",
                    "seed": int(sd),
                    "dz_scale_init": float(init_scale),
                    "dz_scale_final": float(gt_row["final_scale"]),
                    "gt_final_obj": float(gt_row["final_obj"]),
                    **gt_conv,
                }
            )

    mode_csv = outdir / "learnable_dz_mode_compare.csv"
    pd.DataFrame(mode_rows).sort_values(["mode", "seed"]).to_csv(mode_csv, index=False)

    md = outdir / "report.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Learnable-dz pilot (single case: S-IN-Nm)\n\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- lambda_inv: `{args.lambda_inv}`\n")
        f.write(f"- lambda_dz: `{args.lambda_dz}`\n")
        f.write(f"- dz prior mode: `{args.dz_prior_mode}`\n")
        f.write(f"- dz prior center: `{args.dz_prior_center}`\n")
        f.write(f"- dz prior abs (approx): `{dz_prior_abs}`\n")
        f.write(f"- dz offset ratio: `{args.dz_offset_ratio}`\n")
        f.write(f"- dz offset abs max: `{args.dz_offset_abs_max}`\n")
        f.write(f"- dz abs range: `[{dz_min_abs}, {dz_max_abs}]`\n")
        f.write(f"- dz scale range (effective): `[{dz_min_scale_eff}, {dz_max_scale_eff}]`\n")
        if args.dz_init_scales.strip():
            f.write(f"- dz init scales (per-seed): `{args.dz_init_scales}`\n\n")
        else:
            f.write(f"- dz init scale: `{args.dz_init_scale}`\n\n")
        f.write(f"- dz update: every `{args.dz_update_every}` epochs, step `{args.dz_search_step}`, radius `{args.dz_search_radius}`\n\n")
        f.write(f"- dz warmup epochs: `{args.dz_warmup_epochs}`\n")
        f.write(f"- dz accept margin: `{args.dz_accept_margin}`\n\n")
        f.write(f"- dz accept relative: `{args.dz_accept_rel}`\n\n")
        f.write(f"- dz tie tolerance: `{args.dz_tie_tol}`\n\n")
        f.write(f"- dz update metric: `{args.dz_update_metric}`\n")
        f.write(f"- dz update mix beta: `{args.dz_update_mix_beta}`\n\n")
        f.write(f"- dz norm ema beta: `{args.dz_norm_ema_beta}`\n")
        f.write(f"- dz norm eps: `{args.dz_norm_eps}`\n\n")
        f.write(f"- dz update method: `{args.dz_update_method}`\n")
        f.write(f"- dz learning rate: `{args.dz_lr}`\n\n")
        f.write(f"- dz grad scale: `{args.dz_grad_scale}`\n")
        f.write(f"- dz grad clip: `{args.dz_grad_clip}`\n\n")
        f.write(f"- convergence target scale: `{args.conv_target_scale}`\n")
        f.write(f"- convergence tol: `{args.conv_tol}`\n")
        f.write(f"- convergence stable_k: `{args.conv_stable_k}`\n")
        f.write(f"- run gt sanity: `{args.run_gt_sanity}`\n\n")
        f.write("## Summary\n\n")
        for k, v in summary.items():
            f.write(f"- {k}: `{v}`\n")
        f.write("\n## Files\n\n")
        f.write(f"- all runs: `{all_csv}`\n")
        f.write(f"- summary: `{sum_csv}`\n")
        f.write(f"- convergence: `{conv_csv}`\n")
        f.write(f"- mode compare: `{mode_csv}`\n")
        f.write(f"- markdown: `{md}`\n")
        f.write("- per-seed history CSV/PNG and phase comparison PNG in same folder\n")

    print("wrote:", all_csv)
    print("wrote:", sum_csv)
    print("wrote:", md)


if __name__ == "__main__":
    main()
