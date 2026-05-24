#!/usr/bin/env python3
import argparse
import os
import random
import time
from pathlib import Path
from typing import List

os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".matplotlib"))
os.environ.setdefault("IPYTHONDIR", os.path.abspath(".ipython"))

import numpy as np
import pandas as pd
import tensorflow as tf

import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.arch_compare.run_arch_loss_dz_scan import (
    ARCH_ORDER,
    LOSS_ORDER,
    PLANE_ORDER,
    build_cases,
    build_model,
    evaluate_phase,
    invert_tensor,
    load_notebook_runtime,
    maybe_reduce_lr,
    normalize_arches,
    normalize_losses,
    parse_list,
)
from tools.arch_compare.run_arch_loss_dz_scan_gs import gs_refine_phase


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _parse_bool(s: str) -> bool:
    return str(s).strip().lower() in {"1", "true", "yes", "on", "y"}


def _canonical_case_ids(cases: List[str]) -> List[str]:
    out = []
    for c in cases:
        s = str(c).strip()
        if not s:
            continue
        p = s.split("-")
        if len(p) != 3:
            out.append(s)
            continue
        plane = p[0].upper()
        arch = p[1]
        loss = p[2]
        arch_map = {"ICN": "IN", "TEnh": "TE"}
        loss_map = {"Data": "Dt", "Norm": "Nm", "TV": "Tv", "Hybrid": "Hy"}
        out.append(f"{plane}-{arch_map.get(arch, arch)}-{loss_map.get(loss, loss)}")
    return out


def _forward_with_dz(ns, ph, dz_signed, use_minus=False):
    # Differentiable dz path for Angular Spectrum.
    if str(ns.get("Phys_model_type", "")).lower() == "angular_spectrum":
        cls = ns["Class2"] if use_minus else ns["Class"]
        dx = tf.cast(cls.dx, tf.float32)
        lamb = tf.cast(cls.lamb, tf.float32)
        na = tf.cast(ns["NA"], tf.float32)
        amp = tf.cast(ns["amp"], tf.float32)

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
        return tf.cast(tf.abs(u_out) ** 2, tf.float32)

    # Non-angular-spectrum fallback: not differentiable in dz.
    cls = ns["Class2"] if use_minus else ns["Class"]
    cls.Z = float(dz_signed.numpy()) if tf.is_tensor(dz_signed) else float(dz_signed)
    y = getattr(cls, ns["Phys_model_type"])(ph, ns["amp"], NA=ns["NA"])
    return tf.math.real(tf.cast(y, tf.complex64))


def make_loss_bundle_with_dz(ns, case, tv_weight: float, hybrid_alpha: float):
    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32) if ns.get("_und_arr") is not None else None

    def phase_from_output(model_output):
        return tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0

    def zscore(x):
        x = tf.cast(x, tf.float32)
        mu = tf.reduce_mean(x)
        sd = tf.math.reduce_std(x)
        return (x - mu) / (sd + 1e-6)

    def data_plus(ph, dz_signed):
        return tf.reduce_mean(tf.math.squared_difference(_forward_with_dz(ns, ph, dz_signed, use_minus=False), up))

    def data_minus(ph, dz_signed):
        if und is None:
            raise RuntimeError("Dual-plane case requires UndZ input (name4).")
        return tf.reduce_mean(tf.math.squared_difference(_forward_with_dz(ns, ph, -dz_signed, use_minus=True), und))

    def norm_plus(ph, dz_signed):
        return tf.reduce_mean(
            tf.math.squared_difference(
                zscore(_forward_with_dz(ns, ph, dz_signed, use_minus=False)),
                zscore(up),
            )
        )

    def norm_minus(ph, dz_signed):
        if und is None:
            raise RuntimeError("Dual-plane case requires UndZ input (name4).")
        return tf.reduce_mean(
            tf.math.squared_difference(
                zscore(_forward_with_dz(ns, ph, -dz_signed, use_minus=True)),
                zscore(und),
            )
        )

    def tv_term(ph):
        return tf.reduce_mean(tf.image.total_variation(ph[tf.newaxis, ..., tf.newaxis]))

    def shared_l_data(ph, dz_signed):
        if case.plane == "single":
            return data_plus(ph, dz_signed)
        return data_plus(ph, dz_signed) + data_minus(ph, dz_signed)

    def objective_loss(gt, model_output, ph, dz_signed):
        if case.plane == "single":
            if case.loss == "Dt":
                return data_plus(ph, dz_signed)
            if case.loss == "Tv":
                return data_plus(ph, dz_signed) + float(tv_weight) * tv_term(ph)
            if case.loss == "Nm":
                return norm_plus(ph, dz_signed)
            if case.loss == "Hy":
                return data_plus(ph, dz_signed) + float(hybrid_alpha) * norm_plus(ph, dz_signed)
        if case.plane == "dual":
            if case.loss == "Dt":
                return data_plus(ph, dz_signed) + data_minus(ph, dz_signed)
            if case.loss == "Tv":
                return data_plus(ph, dz_signed) + data_minus(ph, dz_signed) + float(tv_weight) * tv_term(ph)
            if case.loss == "Nm":
                return norm_plus(ph, dz_signed) + norm_minus(ph, dz_signed)
            if case.loss == "Hy":
                data = data_plus(ph, dz_signed) + data_minus(ph, dz_signed)
                norm = norm_plus(ph, dz_signed) + norm_minus(ph, dz_signed)
                return data + float(hybrid_alpha) * norm
        raise ValueError(f"Unsupported case: {case}")

    return objective_loss, phase_from_output, shared_l_data


def train_one_case_seed(
    ns,
    case,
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
    tv_weight: float,
    hybrid_alpha: float,
    t_embed: int,
    t_heads: int,
    t_ff: int,
    t_depth: int,
    t_patch: int,
    t_dropout: float,
    gs_steps: int,
    joint_early_exit: bool,
    joint_ee_warmup_epochs: int,
    joint_ee_patience: int,
    joint_ee_rmse_abs: float,
    joint_ee_rmse_rel: float,
    joint_ee_dz_tol: float,
    joint_ee_enable_rmse_gate: bool,
    joint_ee_rmse_gate_abs: float,
):
    set_seed(seed)
    x = tf.cast(ns["inputCNN"], tf.float32)
    y = tf.cast(ns["Ground_truth"], tf.float32)

    model = build_model(ns, case.arch_key, t_embed, t_heads, t_ff, t_depth, t_patch, t_dropout)
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(ns["LR"]))
    objective_loss, phase_from_output, shared_l_data_fn = make_loss_bundle_with_dz(ns, case, tv_weight, hybrid_alpha)
    use_dz_prior = str(dz_prior_mode).lower() in {"anchor", "on", "true", "yes", "1"}
    dz_center = float(dz_prior_center)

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
    dz_accept_count = 0
    dz_reject_count = 0
    ee_stagnation_count = 0
    ee_stop_epoch = np.nan
    ee_stop_reason = ""

    hist = {
        "epoch": [],
        "train_total": [],
        "train_obj": [],
        "l_data": [],
        "phase_rmse_epoch": [],
        "dz_scale": [],
        "dz_used": [],
        "lr": [],
        "dz_update_accepted": [],
        "joint_ee_stagnation_count": [],
        "joint_ee_stagnant": [],
    }
    ema_l_data = None

    def dz_update_obj_tensor(pred, ph, dz_used, ema_scale=None):
        metric = str(dz_update_metric).lower()
        ldata_t = tf.cast(shared_l_data_fn(ph, dz_used), tf.float32)
        if ema_scale is None:
            denom_v = max(float(dz_norm_eps), float(ldata_t.numpy()))
        else:
            denom_v = max(float(dz_norm_eps), float(ema_scale))
        denom = tf.constant(denom_v, dtype=tf.float32)
        norm_ldata_t = ldata_t / denom
        if metric == "ldata":
            return ldata_t
        if metric == "ldata_norm":
            return norm_ldata_t
        if metric == "mixed":
            base_obj = tf.cast(objective_loss(y, pred, ph, dz_used), tf.float32)
            return base_obj + float(dz_update_mix_beta) * ldata_t
        if metric == "mixed_norm":
            base_obj = tf.cast(objective_loss(y, pred, ph, dz_used), tf.float32)
            return base_obj + float(dz_update_mix_beta) * norm_ldata_t
        return tf.cast(objective_loss(y, pred, ph, dz_used), tf.float32)

    def dz_update_obj_float(pred, ph, dz_used, ema_scale=None):
        return float(dz_update_obj_tensor(pred, ph, dz_used, ema_scale=ema_scale).numpy())

    t0 = time.perf_counter()
    true_phase_np = np.asarray(ns["true_phase"], dtype=np.float32)
    for ep in range(int(epochs)):
        do_dz = int(dz_update_every) > 0 and (ep + 1) >= int(max(0, dz_warmup_epochs)) and ((ep + 1) % int(dz_update_every) == 0)
        use_grad_joint = str(dz_update_method).lower() == "gradient"
        ema_for_obj = ema_l_data

        # Step A: update network at current dz.
        with tf.GradientTape(persistent=(use_grad_joint and do_dz)) as tape_theta:
            dz_scale_t = tf.cast(lo, tf.float32) + (tf.cast(hi - lo, tf.float32) * tf.sigmoid(dz_u))
            dz_used_t = tf.cast(dz_prior_abs, tf.float32) * dz_scale_t
            ns["Class"].Z = dz_used_t
            ns["Class2"].Z = -dz_used_t
            pred = model(x, training=True)
            ph = phase_from_output(pred)
            obj = tf.cast(objective_loss(y, pred, ph, dz_used_t), tf.float32)
            inv_cons = tf.constant(0.0, dtype=tf.float32)
            if case.arch_key == "inverse_consistency_unet":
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
            total = obj + float(lambda_inv) * inv_cons + float(lambda_dz) * dz_reg
            dz_obj_for_update_tape = dz_update_obj_tensor(pred, ph, dz_used_t, ema_scale=ema_for_obj)
            if use_dz_prior and float(lambda_dz) > 0.0:
                dz_obj_for_update_tape = dz_obj_for_update_tape + float(lambda_dz) * tf.math.squared_difference(
                    dz_scale_t, tf.constant(float(dz_center), dtype=tf.float32)
                )

        train_vars = list(model.trainable_variables)
        grads = tape_theta.gradient(total, train_vars)
        optimizer.apply_gradients(zip(grads, train_vars))

        total_v = float(total.numpy())
        obj_v = float(obj.numpy())

        pred_eval = model(x, training=False)
        ph_eval = phase_from_output(pred_eval)
        l_data_v = float(shared_l_data_fn(ph_eval, dz_used_t).numpy())
        ph_eval_np = ph_eval.numpy()
        ph_rmse_v = float(np.sqrt(np.mean((ph_eval_np - true_phase_np) ** 2)))
        if ema_l_data is None:
            ema_l_data = l_data_v
        else:
            b = float(dz_norm_ema_beta)
            ema_l_data = b * ema_l_data + (1.0 - b) * l_data_v
        lr_v = float(tf.keras.backend.get_value(optimizer.learning_rate))

        hist["epoch"].append(ep + 1)
        hist["train_total"].append(total_v)
        hist["train_obj"].append(obj_v)
        hist["l_data"].append(l_data_v)
        hist["phase_rmse_epoch"].append(ph_rmse_v)
        dz_scale_cur = float(dz_scale_t.numpy())
        hist["dz_scale"].append(float(dz_scale_cur))
        hist["dz_used"].append(float(float(dz_prior_abs) * dz_scale_cur))
        hist["lr"].append(lr_v)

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

        dz_updated = 0
        dz_grad_v = np.nan
        dz_obj_v = np.nan
        if use_grad_joint:
            if do_dz:
                dz_grad = tape_theta.gradient(dz_obj_for_update_tape, dz_u)
                if dz_grad is not None:
                    dz_grad_v = float(dz_grad.numpy())
                if dz_grad is not None and np.isfinite(float(dz_grad_v)):
                    dz_g = tf.clip_by_value(tf.cast(dz_grad_scale, tf.float32) * dz_grad, -float(dz_grad_clip), float(dz_grad_clip))
                    dz_opt.apply_gradients([(dz_g, dz_u)])
                    dz_accept_count += 1
                    dz_updated = 1
                else:
                    dz_reject_count += 1
                dz_obj_v = float(dz_obj_for_update_tape.numpy())
        elif do_dz:
            cand = []
            for k in range(-int(dz_search_radius), int(dz_search_radius) + 1):
                s = float(dz_scale_cur) + float(k) * float(dz_search_step)
                s = float(np.clip(s, float(dz_min_scale), float(dz_max_scale)))
                cand.append(s)
            cand = sorted(set(cand))

            ns["Class"].Z = float(dz_prior_abs * float(dz_scale_cur))
            ns["Class2"].Z = -float(dz_prior_abs * float(dz_scale_cur))
            pred_cur = model(x, training=False)
            ph_cur = phase_from_output(pred_cur)
            cur_obj = dz_update_obj_float(pred_cur, ph_cur, tf.cast(dz_prior_abs * float(dz_scale_cur), tf.float32), ema_scale=ema_l_data)
            if use_dz_prior and float(lambda_dz) > 0.0:
                cur_obj += float(lambda_dz) * (float(dz_scale_cur) - float(dz_center)) ** 2

            evals = [(float(dz_scale_cur), float(cur_obj))]
            for s in cand:
                ns["Class"].Z = float(dz_prior_abs * s)
                ns["Class2"].Z = -float(dz_prior_abs * s)
                pred_s = model(x, training=False)
                ph_s = phase_from_output(pred_s)
                obj_s = dz_update_obj_float(pred_s, ph_s, tf.cast(dz_prior_abs * s, tf.float32), ema_scale=ema_l_data)
                if use_dz_prior and float(lambda_dz) > 0.0:
                    obj_s += float(lambda_dz) * (float(s) - float(dz_center)) ** 2
                evals.append((float(s), float(obj_s)))

            min_obj = min(v for _, v in evals)
            tie = [(s, v) for s, v in evals if v <= (min_obj + float(dz_tie_tol))]

            # Avoid directional drift from symmetric near-ties.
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

        hist["dz_update_accepted"].append(int(dz_updated))
        hist.setdefault("dz_grad", []).append(float(dz_grad_v))
        hist.setdefault("dz_obj", []).append(float(dz_obj_v))
        hist.setdefault("dz_ema_l_data", []).append(float(ema_l_data if ema_l_data is not None else np.nan))

        # Joint early-exit: stop only when both phase-RMSE and dz are stagnant for K consecutive epochs.
        # "No progress" in RMSE means the current epoch does not improve over the previous-best RMSE
        # by more than the configured absolute/relative tolerance.
        if bool(joint_early_exit):
            stagnant = 0
            if (ep + 1) > int(max(0, joint_ee_warmup_epochs)) and len(hist["phase_rmse_epoch"]) >= 2 and len(hist["dz_scale"]) >= 2:
                rmse_best_sofar = float(np.min(hist["phase_rmse_epoch"]))
                gate_ok = (not bool(joint_ee_enable_rmse_gate)) or (rmse_best_sofar <= float(joint_ee_rmse_gate_abs))
                rmse_cur = float(hist["phase_rmse_epoch"][-1])
                rmse_prev_best = float(np.min(hist["phase_rmse_epoch"][:-1]))
                rmse_need = float(joint_ee_rmse_abs) + float(joint_ee_rmse_rel) * abs(rmse_prev_best)
                rmse_improved = (rmse_prev_best - rmse_cur) > rmse_need
                rmse_stagnant = not rmse_improved
                dz_stagnant = abs(float(hist["dz_scale"][-1]) - float(hist["dz_scale"][-2])) <= float(joint_ee_dz_tol)
                stagnant = int(gate_ok and rmse_stagnant and dz_stagnant)
            if stagnant:
                ee_stagnation_count += 1
            else:
                ee_stagnation_count = 0
            hist["joint_ee_stagnation_count"].append(int(ee_stagnation_count))
            hist["joint_ee_stagnant"].append(int(stagnant))
            if ee_stagnation_count >= int(max(1, joint_ee_patience)):
                ee_stop_epoch = int(ep + 1)
                ee_stop_reason = "joint_stagnation_phase_rmse_and_dz"
                if use_grad_joint and do_dz:
                    del tape_theta
                break
        else:
            hist["joint_ee_stagnation_count"].append(int(0))
            hist["joint_ee_stagnant"].append(int(0))

        if use_grad_joint and do_dz:
            del tape_theta

    observed_epochs = len(hist["epoch"])
    if best_weights is not None:
        model.set_weights(best_weights)
        dz_scale_cur = float(best_dz_scale)

    dz_scale_final = float(dz_scale_cur)
    dz_used_final = float(dz_prior_abs) * float(dz_scale_final)
    ns["Class"].Z = float(dz_used_final)
    ns["Class2"].Z = -float(dz_used_final)

    pred = model(x, training=False)
    dphase = tf.squeeze(pred, axis=[0, -1]).numpy()
    ph0 = tf.squeeze(x, axis=[0, -1]).numpy()
    pred_phase = dphase + ph0
    metrics_pre = evaluate_phase(ns, pred_phase)
    if int(gs_steps) > 0:
        pred_phase_gs = gs_refine_phase(ns, pred_phase, case.plane, int(gs_steps))
        metrics_post = evaluate_phase(ns, pred_phase_gs)
        metrics_main = metrics_post
    else:
        metrics_post = metrics_pre
        metrics_main = metrics_pre

    row = {
        "case_id": case.case_id,
        "plane": case.plane,
        "arch": case.arch,
        "loss": case.loss,
        "seed": int(seed),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "selected_epoch": int(best_epoch if best_epoch > 0 else observed_epochs),
        "dz_prior_abs": float(dz_prior_abs),
        "dz_prior_mode": str(dz_prior_mode),
        "dz_prior_center": float(dz_center),
        "dz_update_metric": str(dz_update_metric),
        "dz_update_mix_beta": float(dz_update_mix_beta),
        "dz_norm_ema_beta": float(dz_norm_ema_beta),
        "dz_norm_eps": float(dz_norm_eps),
        "dz_update_method": str(dz_update_method),
        "dz_lr": float(dz_lr),
        "dz_grad_scale": float(dz_grad_scale),
        "dz_grad_clip": float(dz_grad_clip),
        "dz_scale_init": float(dz_init_scale),
        "dz_scale_final": float(dz_scale_final),
        "dz_used_final": float(dz_used_final),
        "best_train_total": float(np.min(hist["train_total"])) if hist["train_total"] else np.nan,
        "final_train_total": float(hist["train_total"][-1]) if hist["train_total"] else np.nan,
        "best_train_obj": float(np.min(hist["train_obj"])) if hist["train_obj"] else np.nan,
        "best_l_data": float(np.min(hist["l_data"])) if hist["l_data"] else np.nan,
        "dz_accept_count": int(dz_accept_count),
        "dz_reject_count": int(dz_reject_count),
        "time_sec_total": float(time.perf_counter() - t0),
        "gs_steps": int(gs_steps),
        "joint_early_exit": int(bool(joint_early_exit)),
        "joint_ee_warmup_epochs": int(joint_ee_warmup_epochs),
        "joint_ee_patience": int(joint_ee_patience),
        "joint_ee_rmse_abs": float(joint_ee_rmse_abs),
        "joint_ee_rmse_rel": float(joint_ee_rmse_rel),
        "joint_ee_dz_tol": float(joint_ee_dz_tol),
        "joint_ee_enable_rmse_gate": int(bool(joint_ee_enable_rmse_gate)),
        "joint_ee_rmse_gate_abs": float(joint_ee_rmse_gate_abs),
        # Backward-compatible aliases for older analysis scripts.
        "joint_ee_l_data_abs": float(joint_ee_rmse_abs),
        "joint_ee_l_data_rel": float(joint_ee_rmse_rel),
        "stopped_early": int(np.isfinite(ee_stop_epoch)),
        "stop_epoch": int(ee_stop_epoch) if np.isfinite(ee_stop_epoch) else np.nan,
        "stop_reason": ee_stop_reason if ee_stop_reason else "max_epochs",
    }
    row.update(metrics_main)
    row["phase_rmse_full_pre_gs"] = float(metrics_pre["phase_rmse_full"])
    row["phase_ssim_full_pre_gs"] = float(metrics_pre["phase_ssim_full"])
    row["physics_rmse_full_pre_gs"] = float(metrics_pre["physics_rmse_full"])
    row["physics_rmse_minus_full_pre_gs"] = float(metrics_pre["physics_rmse_minus_full"])
    row["phase_rmse_full_post_gs"] = float(metrics_post["phase_rmse_full"])
    row["phase_ssim_full_post_gs"] = float(metrics_post["phase_ssim_full"])
    row["physics_rmse_full_post_gs"] = float(metrics_post["physics_rmse_full"])
    row["physics_rmse_minus_full_post_gs"] = float(metrics_post["physics_rmse_minus_full"])
    row["delta_rmse_gs"] = float(row["phase_rmse_full_pre_gs"] - row["phase_rmse_full_post_gs"])
    return row, pd.DataFrame(hist)


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = (
        df.groupby(["case_id", "plane", "arch", "loss"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_mean=("phase_rmse_full", "mean"),
            phase_rmse_std=("phase_rmse_full", "std"),
            phase_rmse_best=("phase_rmse_full", "min"),
            phase_ssim_mean=("phase_ssim_full", "mean"),
            physics_rmse_mean=("physics_rmse_full", "mean"),
            dz_scale_final_mean=("dz_scale_final", "mean"),
            dz_scale_final_std=("dz_scale_final", "std"),
            dz_scale_final_min=("dz_scale_final", "min"),
            dz_scale_final_max=("dz_scale_final", "max"),
            dz_accept_count_mean=("dz_accept_count", "mean"),
            dz_reject_count_mean=("dz_reject_count", "mean"),
        )
    )
    out = out.sort_values("phase_rmse_mean").reset_index(drop=True)
    return out


def _summarize_by_init(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = (
        df.groupby(["case_id", "plane", "arch", "loss", "dz_scale_init"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_mean=("phase_rmse_full", "mean"),
            phase_rmse_std=("phase_rmse_full", "std"),
            phase_rmse_best=("phase_rmse_full", "min"),
            phase_ssim_mean=("phase_ssim_full", "mean"),
            physics_rmse_mean=("physics_rmse_full", "mean"),
            dz_scale_final_mean=("dz_scale_final", "mean"),
            dz_scale_final_std=("dz_scale_final", "std"),
            dz_scale_final_min=("dz_scale_final", "min"),
            dz_scale_final_max=("dz_scale_final", "max"),
            dz_accept_count_mean=("dz_accept_count", "mean"),
            dz_reject_count_mean=("dz_reject_count", "mean"),
        )
    )
    out = out.sort_values(["case_id", "dz_scale_init"]).reset_index(drop=True)
    return out


def _convergence_metrics(df_hist: pd.DataFrame, target_scale: float, tol: float, stable_k: int):
    vals = df_hist["dz_scale"].astype(float).values
    epochs = df_hist["epoch"].astype(int).values
    err = np.abs(vals - float(target_scale))
    hit = err <= float(tol)
    first_hit = int(epochs[np.argmax(hit)]) if np.any(hit) else np.nan
    k = int(max(1, stable_k))
    tail = vals[-k:] if len(vals) >= k else vals
    stable_tail = bool(np.max(np.abs(tail - float(target_scale))) <= float(tol))
    return {
        "target_scale": float(target_scale),
        "tol": float(tol),
        "stable_k": int(k),
        "first_hit_epoch": first_hit,
        "hit_epochs_count": int(np.sum(hit)),
        "final_abs_err_to_target": float(abs(vals[-1] - float(target_scale))),
        "stable_in_tail": int(stable_tail),
        "converged_to_target": int(stable_tail and (abs(vals[-1] - float(target_scale)) <= float(tol))),
    }


def _pick_cases(args) -> List:
    planes = parse_list(args.planes)
    arches = normalize_arches(parse_list(args.architectures))
    losses = normalize_losses(parse_list(args.losses))

    for p in planes:
        if p not in PLANE_ORDER:
            raise ValueError(f"Unknown plane '{p}', expected one of {PLANE_ORDER}")
    for a in arches:
        if a not in ARCH_ORDER:
            raise ValueError(f"Unknown architecture '{a}', expected one of {ARCH_ORDER}")
    for l in losses:
        if l not in LOSS_ORDER:
            raise ValueError(f"Unknown loss '{l}', expected one of {LOSS_ORDER}")

    all_cases = build_cases(planes, arches, losses)

    if args.cases.strip().lower() != "all":
        selected = set(_canonical_case_ids(parse_list(args.cases)))
        all_cases = [c for c in all_cases if c.case_id in selected]

    all_cases = sorted(all_cases, key=lambda c: c.case_id)
    total = int(args.total_shards)
    sid = int(args.shard_id)
    if total > 1:
        all_cases = [c for i, c in enumerate(all_cases) if i % total == sid]
    return all_cases


def main():
    ap = argparse.ArgumentParser(description="Learnable-dz benchmark across all 24 cases.")
    ap.add_argument("--notebook", default="Zero CNN.ipynb")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--outdir", default="comparison/learnable_dz_24cases")
    ap.add_argument("--planes", default="single,dual")
    ap.add_argument("--architectures", default="BN,IN,TE")
    ap.add_argument("--losses", default="Dt,Nm,Tv,Hy")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--total-shards", type=int, default=1)

    ap.add_argument("--lambda-inv", type=float, default=0.03)
    ap.add_argument("--lambda-dz", type=float, default=0.0)
    ap.add_argument("--tv-weight", type=float, default=1e-4)
    ap.add_argument("--hybrid-alpha", type=float, default=0.5)

    ap.add_argument("--dz-prior-mode", choices=["none", "anchor"], default="none")
    ap.add_argument("--dz-prior-center", type=float, default=1.0)
    ap.add_argument("--dz-prior-abs", type=float, default=None)
    ap.add_argument("--dz-offset-ratio", type=float, default=0.3)
    ap.add_argument("--dz-offset-abs-max", type=float, default=None)
    ap.add_argument("--dz-min-abs", type=float, default=None)
    ap.add_argument("--dz-max-abs", type=float, default=None)
    ap.add_argument("--dz-init-scale", type=float, default=1.0)
    ap.add_argument("--dz-init-scales", type=str, default="", help="CSV list of initial dz scales. For each (case,seed), all values are run.")
    ap.add_argument("--dz-init-count", type=int, default=5, help="When --dz-init-scales is empty, use this many equally spaced initial scales over effective dz range.")
    ap.add_argument("--dz-min-scale", type=float, default=0.05)
    ap.add_argument("--dz-max-scale", type=float, default=3.0)
    ap.add_argument("--dz-update-every", type=int, default=1)
    ap.add_argument("--dz-search-step", type=float, default=0.005)
    ap.add_argument("--dz-search-radius", type=int, default=1)
    ap.add_argument("--dz-warmup-epochs", type=int, default=0)
    ap.add_argument("--dz-accept-margin", type=float, default=1e-6)
    ap.add_argument("--dz-accept-rel", type=float, default=1e-3)
    ap.add_argument("--dz-tie-tol", type=float, default=1e-6)
    ap.add_argument("--dz-update-metric", choices=["objective", "ldata", "ldata_norm", "mixed", "mixed_norm"], default="ldata_norm")
    ap.add_argument("--dz-update-mix-beta", type=float, default=1.0)
    ap.add_argument("--dz-norm-ema-beta", type=float, default=0.95)
    ap.add_argument("--dz-norm-eps", type=float, default=1e-8)
    ap.add_argument("--dz-update-method", choices=["gradient", "search"], default="gradient")
    ap.add_argument("--dz-lr", type=float, default=5e-2)
    ap.add_argument("--dz-grad-scale", type=float, default=200.0)
    ap.add_argument("--dz-grad-clip", type=float, default=20.0)
    ap.add_argument("--save-history", default="on")
    ap.add_argument("--conv-target-scale", type=float, default=1.0)
    ap.add_argument("--conv-tol", type=float, default=0.02)
    ap.add_argument("--conv-stable-k", type=int, default=20)
    ap.add_argument("--joint-early-exit", default="on")
    ap.add_argument("--joint-ee-warmup-epochs", type=int, default=20)
    ap.add_argument("--joint-ee-patience", type=int, default=20)
    ap.add_argument("--joint-ee-rmse-abs", type=float, default=1e-6)
    ap.add_argument("--joint-ee-rmse-rel", type=float, default=1e-3)
    # Backward compatibility with older wrappers; values are mapped to RMSE thresholds.
    ap.add_argument("--joint-ee-l-data-abs", type=float, default=None)
    ap.add_argument("--joint-ee-l-data-rel", type=float, default=None)
    ap.add_argument("--joint-ee-dz-tol", type=float, default=1e-4)
    ap.add_argument("--joint-ee-enable-rmse-gate", default="on")
    ap.add_argument("--joint-ee-rmse-gate-abs", type=float, default=0.2)
    ap.add_argument("--gs-steps", type=int, default=0)

    ap.add_argument("--t-embed", type=int, default=32)
    ap.add_argument("--t-heads", type=int, default=4)
    ap.add_argument("--t-ff", type=int, default=64)
    ap.add_argument("--t-depth", type=int, default=2)
    ap.add_argument("--t-patch", type=int, default=32)
    ap.add_argument("--t-dropout", type=float, default=0.0)

    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    histdir = outdir / "histories"
    if _parse_bool(args.save_history):
        histdir.mkdir(parents=True, exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    dz_prior_abs = float(args.dz_prior_abs) if args.dz_prior_abs is not None else float(ns["dz"])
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
    dz_min_scale_eff = max(dz_min_scale_eff, float(args.dz_min_scale))
    dz_max_scale_eff = min(dz_max_scale_eff, float(args.dz_max_scale))
    if dz_max_scale_eff <= dz_min_scale_eff:
        dz_min_scale_eff = float(args.dz_min_scale)
        dz_max_scale_eff = float(args.dz_max_scale)
    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    init_scales_raw = [float(x.strip()) for x in str(args.dz_init_scales).split(",") if x.strip()]
    if init_scales_raw:
        init_scales = init_scales_raw
    else:
        n_init = max(int(args.dz_init_count), 1)
        if n_init == 1:
            init_scales = [float(args.dz_init_scale)]
        else:
            init_scales = np.linspace(float(dz_min_scale_eff), float(dz_max_scale_eff), n_init).astype(float).tolist()
    # Keep initial scales inside effective bounds to avoid hidden clipping differences.
    init_scales_eff = [float(np.clip(v, dz_min_scale_eff, dz_max_scale_eff)) for v in init_scales]
    init_scales_eff = sorted(set(init_scales_eff))
    if not init_scales_eff:
        init_scales_eff = [float(np.clip(float(args.dz_init_scale), dz_min_scale_eff, dz_max_scale_eff))]
    ee_rmse_abs = float(args.joint_ee_rmse_abs if args.joint_ee_l_data_abs is None else args.joint_ee_l_data_abs)
    ee_rmse_rel = float(args.joint_ee_rmse_rel if args.joint_ee_l_data_rel is None else args.joint_ee_l_data_rel)
    ee_enable_rmse_gate = _parse_bool(args.joint_ee_enable_rmse_gate)
    ee_rmse_gate_abs = float(args.joint_ee_rmse_gate_abs)
    cases = _pick_cases(args)
    if not cases:
        print("No cases selected after filters/sharding.")
        pd.DataFrame([]).to_csv(outdir / "all_runs.csv", index=False)
        pd.DataFrame([]).to_csv(outdir / "summary_by_case.csv", index=False)
        return

    print("Using approximate dz prior:", dz_prior_abs)
    print(f"Effective dz bounds: abs=[{dz_min_abs:.6g}, {dz_max_abs:.6g}] m, scale=[{dz_min_scale_eff:.4f}, {dz_max_scale_eff:.4f}]")
    print("Selected cases:", ",".join(c.case_id for c in cases))
    print("Seeds:", ",".join(str(s) for s in seeds))
    print("Initial dz scales:", ",".join(f"{v:.4f}" for v in init_scales_eff))

    rows = []
    conv_rows = []
    total = len(cases) * len(seeds) * len(init_scales_eff)
    done = 0
    for case in cases:
        for seed in seeds:
            for init_scale in init_scales_eff:
                row, hist_df = train_one_case_seed(
                    ns=ns,
                    case=case,
                    seed=seed,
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
                    tv_weight=float(args.tv_weight),
                    hybrid_alpha=float(args.hybrid_alpha),
                    t_embed=int(args.t_embed),
                    t_heads=int(args.t_heads),
                    t_ff=int(args.t_ff),
                    t_depth=int(args.t_depth),
                    t_patch=int(args.t_patch),
                    t_dropout=float(args.t_dropout),
                    gs_steps=int(args.gs_steps),
                    joint_early_exit=_parse_bool(args.joint_early_exit),
                    joint_ee_warmup_epochs=int(args.joint_ee_warmup_epochs),
                    joint_ee_patience=int(args.joint_ee_patience),
                    joint_ee_rmse_abs=float(ee_rmse_abs),
                    joint_ee_rmse_rel=float(ee_rmse_rel),
                    joint_ee_dz_tol=float(args.joint_ee_dz_tol),
                    joint_ee_enable_rmse_gate=bool(ee_enable_rmse_gate),
                    joint_ee_rmse_gate_abs=float(ee_rmse_gate_abs),
                )
                rows.append(row)
                if _parse_bool(args.save_history):
                    init_tag = f"{float(init_scale):.4f}".replace("-", "m").replace(".", "p")
                    hist_path = histdir / f"{case.case_id}_seed{seed}_init{init_tag}_history.csv"
                    hist_df.to_csv(hist_path, index=False)
                conv = _convergence_metrics(
                    df_hist=hist_df,
                    target_scale=float(args.conv_target_scale),
                    tol=float(args.conv_tol),
                    stable_k=int(args.conv_stable_k),
                )
                conv_rows.append(
                    {
                        "case_id": case.case_id,
                        "seed": int(seed),
                        "dz_scale_init": float(init_scale),
                        "dz_scale_final": float(row["dz_scale_final"]),
                        **conv,
                    }
                )
                done += 1
                print(
                    f"[{done}/{total}] {case.case_id} seed={seed} init={init_scale:.4f} "
                    f"dz_final={row['dz_scale_final']:.4f} rmse={row['phase_rmse_full']:.5f}"
                )

    df = pd.DataFrame(rows).sort_values(["case_id", "seed", "dz_scale_init"]).reset_index(drop=True)
    summary = _summarize(df)
    summary_ranked = summary.sort_values("phase_rmse_mean").reset_index(drop=True)
    summary_init = _summarize_by_init(df)
    summary_init_ranked = summary_init.sort_values("phase_rmse_mean").reset_index(drop=True)
    conv_df = pd.DataFrame(conv_rows).sort_values(["case_id", "seed", "dz_scale_init"]).reset_index(drop=True)

    df.to_csv(outdir / "all_runs.csv", index=False)
    summary.to_csv(outdir / "summary_by_case.csv", index=False)
    summary_ranked.to_csv(outdir / "summary_ranked.csv", index=False)
    summary_init.to_csv(outdir / "summary_by_case_init.csv", index=False)
    summary_init_ranked.to_csv(outdir / "summary_by_case_init_ranked.csv", index=False)
    conv_df.to_csv(outdir / "dz_convergence_by_run.csv", index=False)

    md = outdir / "report.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Learnable-dz benchmark (24 cases)\n\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- dz init scales: `{','.join(f'{v:.4f}' for v in init_scales_eff)}`\n")
        f.write(f"- dz prior abs (approx): `{dz_prior_abs}`\n")
        f.write(f"- cases: `{','.join(c.case_id for c in cases)}`\n")
        f.write(f"- lambda_inv: `{args.lambda_inv}`\n")
        f.write(f"- lambda_dz: `{args.lambda_dz}`\n")
        f.write(f"- dz prior mode: `{args.dz_prior_mode}`\n")
        f.write(f"- dz prior center: `{args.dz_prior_center}`\n")
        f.write(f"- dz offset ratio: `{args.dz_offset_ratio}`\n")
        f.write(f"- dz offset abs max: `{args.dz_offset_abs_max}`\n")
        f.write(f"- dz abs range: `[{dz_min_abs}, {dz_max_abs}]`\n")
        f.write(f"- dz scale range (effective): `[{dz_min_scale_eff}, {dz_max_scale_eff}]`\n")
        f.write(f"- dz update: every `{args.dz_update_every}` epochs, step `{args.dz_search_step}`, radius `{args.dz_search_radius}`\n")
        f.write(f"- dz warmup epochs: `{args.dz_warmup_epochs}`\n")
        f.write(f"- dz accept margin: `{args.dz_accept_margin}`\n\n")
        f.write(f"- dz accept relative: `{args.dz_accept_rel}`\n")
        f.write(f"- dz tie tolerance: `{args.dz_tie_tol}`\n")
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
        f.write(f"- convergence stable_k: `{args.conv_stable_k}`\n\n")
        f.write(f"- joint early exit: `{args.joint_early_exit}`\n")
        f.write(f"- joint EE warmup epochs: `{args.joint_ee_warmup_epochs}`\n")
        f.write(f"- joint EE patience: `{args.joint_ee_patience}`\n")
        f.write(f"- joint EE RMSE abs: `{ee_rmse_abs}`\n")
        f.write(f"- joint EE RMSE rel: `{ee_rmse_rel}`\n")
        f.write(f"- joint EE dz tol: `{args.joint_ee_dz_tol}`\n\n")
        f.write(f"- joint EE RMSE gate enabled: `{ee_enable_rmse_gate}`\n")
        f.write(f"- joint EE RMSE gate abs: `{ee_rmse_gate_abs}`\n\n")
        f.write(f"- gs steps: `{args.gs_steps}`\n\n")
        f.write("## Files\n\n")
        f.write(f"- all runs: `{outdir / 'all_runs.csv'}`\n")
        f.write(f"- summary by case: `{outdir / 'summary_by_case.csv'}`\n")
        f.write(f"- ranked summary: `{outdir / 'summary_ranked.csv'}`\n")
        f.write(f"- summary by case/init: `{outdir / 'summary_by_case_init.csv'}`\n")
        f.write(f"- ranked summary by case/init: `{outdir / 'summary_by_case_init_ranked.csv'}`\n")
        f.write(f"- dz convergence by run: `{outdir / 'dz_convergence_by_run.csv'}`\n")
        if _parse_bool(args.save_history):
            f.write(f"- per-run history CSV: `{histdir}`\n")

    print("wrote:", outdir / "all_runs.csv")
    print("wrote:", outdir / "summary_by_case.csv")
    print("wrote:", outdir / "summary_ranked.csv")
    print("wrote:", outdir / "summary_by_case_init.csv")
    print("wrote:", outdir / "summary_by_case_init_ranked.csv")
    print("wrote:", outdir / "dz_convergence_by_run.csv")
    print("wrote:", md)


if __name__ == "__main__":
    main()
