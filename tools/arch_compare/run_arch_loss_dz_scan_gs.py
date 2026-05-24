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
    arch: str
    arch_key: str
    loss: str


LOSS_ORDER = ["Dt", "Nm", "Tv", "Hy"]
ARCH_ORDER = ["BN", "IN", "TE"]
PLANE_ORDER = ["single", "dual"]

ARCH_ALIAS = {
    "BN": "BN",
    "IN": "IN",
    "TE": "TE",
    "ICN": "IN",
    "TEnh": "TE",
}

LOSS_ALIAS = {
    "Dt": "Dt",
    "Nm": "Nm",
    "Tv": "Tv",
    "Hy": "Hy",
    "Data": "Dt",
    "Norm": "Nm",
    "TV": "Tv",
    "Hybrid": "Hy",
}


def parse_list(arg: str) -> List[str]:
    return [x.strip() for x in arg.split(",") if x.strip()]


def normalize_arches(arches: List[str]) -> List[str]:
    return [ARCH_ALIAS.get(a, a) for a in arches]


def normalize_losses(losses: List[str]) -> List[str]:
    return [LOSS_ALIAS.get(l, l) for l in losses]


def build_cases(planes: List[str], arches: List[str], losses: List[str]) -> List[CaseDef]:
    plane_short = {"single": "S", "dual": "D"}
    arch_key = {"BN": "baseline_unet", "IN": "inverse_consistency_unet", "TE": "transformer_unet"}
    out = []
    for pl in planes:
        for ar in arches:
            for lo in losses:
                cid = f"{plane_short[pl]}-{ar}-{lo}"
                out.append(CaseDef(case_id=cid, plane=pl, arch=ar, arch_key=arch_key[ar], loss=lo))
    return out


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


def _fft2c(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x)))


def _ifft2c(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(x)))


def _angular_spectrum_transfer(m: int, dx: float, lamb: float, z: float, na: float) -> np.ndarray:
    fx = np.fft.fftshift(np.fft.fftfreq(m, d=float(dx)))
    fx2, fy2 = np.meshgrid(fx, fx, indexing="xy")
    k = 2.0 * np.pi / float(lamb)
    root = 1.0 - (float(lamb) ** 2) * (fx2 ** 2 + fy2 ** 2)
    root_clip = np.maximum(root, 0.0)
    h = np.exp(1j * k * float(z) * np.sqrt(root_clip)).astype(np.complex64)
    fmax = float(na) / float(lamb)
    pupil = (fx2 ** 2 + fy2 ** 2) <= (fmax ** 2)
    h *= pupil.astype(np.complex64)
    return h


def _propagate_field(u: np.ndarray, h: np.ndarray) -> np.ndarray:
    return _ifft2c(_fft2c(u) * h)


def gs_refine_phase(ns, init_phase: np.ndarray, plane: str, steps: int) -> np.ndarray:
    if int(steps) <= 0:
        return init_phase.astype(np.float32)

    amp_obj = np.sqrt(np.clip(np.asarray(ns["amp"], dtype=np.float32), 0.0, None)).astype(np.float32)
    amp_plus = np.sqrt(np.clip(np.asarray(ns["up"], dtype=np.float32), 0.0, None)).astype(np.float32)
    amp_minus = None
    if plane == "dual":
        if ns.get("_und_arr") is None:
            raise RuntimeError("GS dual-plane refinement requires UndZ intensity (name4).")
        amp_minus = np.sqrt(np.clip(np.asarray(ns["_und_arr"], dtype=np.float32), 0.0, None)).astype(np.float32)

    dx = float(ns["Class"].dx)
    lamb = float(ns["Class"].lamb)
    z_plus = float(ns["Class"].Z)
    z_minus = -z_plus
    na = float(ns["NA"])
    m = int(init_phase.shape[0])
    h_plus = _angular_spectrum_transfer(m, dx, lamb, z_plus, na)
    h_minus = _angular_spectrum_transfer(m, dx, lamb, z_minus, na)

    u0 = amp_obj.astype(np.complex64) * np.exp(1j * init_phase.astype(np.float32))
    for _ in range(int(steps)):
        u_plus = _propagate_field(u0, h_plus)
        u_plus = amp_plus.astype(np.complex64) * np.exp(1j * np.angle(u_plus))
        u0 = _propagate_field(u_plus, h_minus)
        u0 = amp_obj.astype(np.complex64) * np.exp(1j * np.angle(u0))

        if plane == "dual" and amp_minus is not None:
            u_minus = _propagate_field(u0, h_minus)
            u_minus = amp_minus.astype(np.complex64) * np.exp(1j * np.angle(u_minus))
            u0 = _propagate_field(u_minus, h_plus)
            u0 = amp_obj.astype(np.complex64) * np.exp(1j * np.angle(u0))

    return np.angle(u0).astype(np.float32)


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
    def __init__(self, ns, embed_dim=32, num_heads=4, ff_dim=64, depth=2, patch_size=32, dropout=0.0):
        super().__init__()
        in_ch = int(ns["inputCNN"].shape[-1])
        self.patch_size = int(max(1, patch_size))
        self.to_embed = tf.keras.layers.Conv2D(embed_dim, kernel_size=self.patch_size, strides=self.patch_size, padding="same")
        self.blocks = [TransformerBlock(embed_dim, num_heads, ff_dim, dropout=dropout) for _ in range(depth)]
        self.post_attn = tf.keras.layers.Conv2D(embed_dim, 1, padding="same")
        self.to_unet = tf.keras.layers.Conv2D(in_ch, 1, padding="same")
        self.unet = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)

    def call(self, x, training=False):
        h = self.to_embed(x, training=training)
        shp = tf.shape(h)
        b, hh, ww, cc = shp[0], shp[1], shp[2], shp[3]
        t = tf.reshape(h, [b, hh * ww, cc])
        for blk in self.blocks:
            t = blk(t, training=training)
        h2 = tf.reshape(t, [b, hh, ww, cc])
        h2 = self.post_attn(h2, training=training)
        target_hw = tf.shape(x)[1:3]
        h2 = tf.image.resize(h2, size=target_hw, method="bilinear")
        x2 = self.to_unet(h2, training=training)
        return self.unet(x2, training=training)


def build_model(ns, arch_key: str, t_embed: int, t_heads: int, t_ff: int, t_depth: int, t_patch: int, t_dropout: float):
    if arch_key in {"baseline_unet", "inverse_consistency_unet"}:
        model = ns["UNetArbitrary"](mean=ns.get("mean", 0.0), std=ns.get("std", 0.0), out_channels=1)
        _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
        return model
    if arch_key == "transformer_unet":
        model = TransformerPreUNet(
            ns,
            embed_dim=t_embed,
            num_heads=t_heads,
            ff_dim=t_ff,
            depth=t_depth,
            patch_size=t_patch,
            dropout=t_dropout,
        )
        _ = model(tf.keras.Input(shape=(None, None, int(ns["inputCNN"].shape[-1]))))
        return model
    raise ValueError(f"Unknown architecture key: {arch_key}")


def invert_tensor(x: tf.Tensor) -> tf.Tensor:
    xmin = tf.reduce_min(x, axis=[1, 2, 3], keepdims=True)
    xmax = tf.reduce_max(x, axis=[1, 2, 3], keepdims=True)
    return xmax + xmin - x


def make_loss_bundle(ns, case: CaseDef, tv_weight: float, hybrid_alpha: float):
    ph0 = tf.stop_gradient(tf.cast(tf.squeeze(ns["inputCNN"], axis=[0, 3]), tf.float32))
    up = tf.cast(ns["up"], tf.float32)
    und = tf.convert_to_tensor(ns["_und_arr"], dtype=tf.float32) if ns.get("_und_arr") is not None else None

    def phase_from_output(model_output):
        return tf.cast(tf.squeeze(model_output, axis=[0, 3]), tf.float32) + ph0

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

    def shared_l_data(ph):
        if case.plane == "single":
            return data_plus(ph)
        return data_plus(ph) + data_minus(ph)

    def components_from_phase(ph):
        out = {
            "l_plus": float(data_plus(ph).numpy()),
            "l_minus": float(data_minus(ph).numpy()) if case.plane == "dual" else np.nan,
            "l_tv": float(tv_term(ph).numpy()),
            "l_norm_plus": float(norm_plus(ph).numpy()),
            "l_norm_minus": float(norm_minus(ph).numpy()) if case.plane == "dual" else np.nan,
        }
        out["l_data"] = float((out["l_plus"] if np.isfinite(out["l_plus"]) else 0.0) + (out["l_minus"] if np.isfinite(out["l_minus"]) else 0.0))
        return out

    def objective_loss(gt, model_output, ph):
        if case.plane == "single":
            if case.loss == "Dt":
                return tf.cast(ns["custom_loss_function"](gt, model_output), tf.float32)
            if case.loss == "Tv":
                return data_plus(ph) + float(tv_weight) * tv_term(ph)
            if case.loss == "Nm":
                return norm_plus(ph)
            if case.loss == "Hy":
                return data_plus(ph) + float(hybrid_alpha) * norm_plus(ph)
        if case.plane == "dual":
            if case.loss == "Dt":
                return tf.cast(ns["custom_loss_function"](gt, model_output), tf.float32) + data_minus(ph)
            if case.loss == "Tv":
                return data_plus(ph) + data_minus(ph) + float(tv_weight) * tv_term(ph)
            if case.loss == "Nm":
                return norm_plus(ph) + norm_minus(ph)
            if case.loss == "Hy":
                data = data_plus(ph) + data_minus(ph)
                norm = norm_plus(ph) + norm_minus(ph)
                return data + float(hybrid_alpha) * norm
        raise ValueError(f"Unsupported case: {case}")

    return objective_loss, phase_from_output, shared_l_data, components_from_phase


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
    case: CaseDef,
    seed: int,
    epochs: int,
    dz_used: float,
    tv_weight: float,
    hybrid_alpha: float,
    lambda_inv: float,
    early_exit: bool,
    target_mode: str,
    target_value: float,
    target_abs: Optional[float],
    target_eps: float,
    target_k: int,
    selection_alignment: bool,
    t_embed: int,
    t_heads: int,
    t_ff: int,
    t_depth: int,
    t_patch: int,
    t_dropout: float,
    gs_steps: int,
):
    set_seed(seed)
    ns["Class"].Z = float(dz_used)
    ns["Class2"].Z = -float(dz_used)

    objective_loss, phase_from_output, shared_l_data_fn, components_fn = make_loss_bundle(ns, case, tv_weight, hybrid_alpha)

    model = build_model(ns, case.arch_key, t_embed, t_heads, t_ff, t_depth, t_patch, t_dropout)
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(ns["LR"]))

    x = tf.cast(ns["inputCNN"], tf.float32)
    y = tf.cast(ns["Ground_truth"], tf.float32)

    best_total = np.inf
    best_epoch = -1
    best_weights = None
    bad_epochs = 0
    total_hist = []
    obj_hist = []
    l_data_hist = []
    comp_hist = []
    oracle_rmse_hist = []

    target_used = np.nan
    consecutive = 0
    reached_target = 0
    epoch_to_target = np.nan
    time_to_target_sec = np.nan

    run_t0 = time.perf_counter()
    lr_hist = []

    for ep in range(int(epochs)):
        ep_t0 = time.perf_counter()
        with tf.GradientTape() as tape:
            pred = model(x, training=True)
            ph = phase_from_output(pred)
            obj = tf.cast(objective_loss(y, pred, ph), tf.float32)
            inv_cons = tf.constant(0.0, dtype=tf.float32)
            if case.arch_key == "inverse_consistency_unet":
                x_inv = invert_tensor(x)
                pred_inv = model(x_inv, training=True)
                pred_inv_back = invert_tensor(pred_inv)
                inv_cons = tf.reduce_mean(tf.math.squared_difference(pred, pred_inv_back))
            total = obj + float(lambda_inv) * inv_cons

        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        total_v = float(total.numpy())
        total_hist.append(total_v)
        obj_hist.append(float(obj.numpy()))
        lr_hist.append(float(tf.keras.backend.get_value(optimizer.learning_rate)))

        pred_eval = model(x, training=False)
        ph_eval = phase_from_output(pred_eval)
        l_data_v = float(shared_l_data_fn(ph_eval).numpy())
        comps = components_fn(ph_eval)
        l_data_hist.append(l_data_v)
        comp_hist.append(comps)

        if selection_alignment:
            pred_phase_ep = ph_eval.numpy()
            oracle_rmse_hist.append(_rmse(pred_phase_ep, np.array(ns["true_phase"])))

        if total_v < best_total:
            best_total = total_v
            best_epoch = ep + 1
            best_weights = model.get_weights()

        best_total, bad_epochs, _ = maybe_reduce_lr(
            optimizer=optimizer,
            best_loss=best_total,
            bad_epochs=bad_epochs,
            current_loss=total_v,
            factor=float(ns["LR_reduce_fac"]),
            patience=int(ns["LR_patiece"]),
        )

        if target_mode == "absolute":
            target_used = float(target_value)
        elif target_mode == "relative":
            if np.isnan(target_used):
                target_used = float(l_data_v) * float(target_value)
        elif target_mode == "bn_data_median":
            target_used = float(target_abs) if target_abs is not None else np.nan

        if np.isfinite(target_used):
            hit = l_data_v <= (target_used + float(target_eps))
            if hit:
                consecutive += 1
                if reached_target == 0:
                    reached_target = 1
                    epoch_to_target = ep + 1
                    time_to_target_sec = float(time.perf_counter() - run_t0)
            else:
                consecutive = 0
            if early_exit and consecutive >= int(max(1, target_k)):
                break

        _ = time.perf_counter() - ep_t0

    observed_epochs = len(total_hist)
    if best_weights is not None:
        model.set_weights(best_weights)
    selected_epoch = int(best_epoch if best_epoch > 0 else observed_epochs)

    pred = model(x, training=False)
    dphase = tf.squeeze(pred, axis=[0, -1]).numpy()
    ph0 = tf.squeeze(x, axis=[0, -1]).numpy()
    pred_phase = dphase + ph0
    metrics_pre = evaluate_phase(ns, pred_phase)
    pred_phase_gs = gs_refine_phase(ns, pred_phase, case.plane, int(gs_steps)) if int(gs_steps) > 0 else pred_phase
    metrics_post = evaluate_phase(ns, pred_phase_gs)

    l_data_best = float(np.min(l_data_hist)) if l_data_hist else np.nan
    l_data_last = float(l_data_hist[-1]) if l_data_hist else np.nan
    comp_last = comp_hist[-1] if comp_hist else {}

    out = {
        "case_id": case.case_id,
        "plane": case.plane,
        "arch": case.arch,
        "loss": case.loss,
        "seed": int(seed),
        "dz_used": float(dz_used),
        "dz_scale": float(dz_used) / float(ns["dz"]),
        "configured_epochs": int(epochs),
        "observed_epochs": int(observed_epochs),
        "selected_epoch": int(selected_epoch),
        "best_train_loss": float(np.min(total_hist)) if total_hist else np.nan,
        "final_train_loss": float(total_hist[-1]) if total_hist else np.nan,
        "objective_loss_best": float(np.min(obj_hist)) if obj_hist else np.nan,
        "l_data_best": l_data_best,
        "l_data_last": l_data_last,
        "l_plus_last": float(comp_last.get("l_plus", np.nan)),
        "l_minus_last": float(comp_last.get("l_minus", np.nan)),
        "l_tv_last": float(comp_last.get("l_tv", np.nan)),
        "l_norm_plus_last": float(comp_last.get("l_norm_plus", np.nan)),
        "l_norm_minus_last": float(comp_last.get("l_norm_minus", np.nan)),
        "target_mode": target_mode,
        "target_used": float(target_used) if np.isfinite(target_used) else np.nan,
        "reached_target": int(reached_target),
        "epoch_to_target": float(epoch_to_target),
        "time_to_target_sec": float(time_to_target_sec),
        "time_sec_total": float(time.perf_counter() - run_t0),
        "lambda_inv": float(lambda_inv),
        "hybrid_alpha": float(hybrid_alpha),
        "tv_weight": float(tv_weight),
        "t_embed": int(t_embed),
        "t_heads": int(t_heads),
        "t_ff": int(t_ff),
        "t_depth": int(t_depth),
        "t_patch": int(t_patch),
        "t_dropout": float(t_dropout),
        "gs_steps": int(gs_steps),
    }
    out.update(metrics_post)
    out["phase_rmse_full_pre_gs"] = float(metrics_pre["phase_rmse_full"])
    out["phase_ssim_full_pre_gs"] = float(metrics_pre["phase_ssim_full"])
    out["physics_rmse_full_pre_gs"] = float(metrics_pre["physics_rmse_full"])
    out["physics_rmse_minus_full_pre_gs"] = float(metrics_pre["physics_rmse_minus_full"])
    out["phase_rmse_full_post_gs"] = float(metrics_post["phase_rmse_full"])
    out["phase_ssim_full_post_gs"] = float(metrics_post["phase_ssim_full"])
    out["physics_rmse_full_post_gs"] = float(metrics_post["physics_rmse_full"])
    out["physics_rmse_minus_full_post_gs"] = float(metrics_post["physics_rmse_minus_full"])

    if selection_alignment and oracle_rmse_hist:
        e_truth = int(np.argmin(np.asarray(oracle_rmse_hist)) + 1)
        rmse_loss_sel = float(oracle_rmse_hist[selected_epoch - 1]) if selected_epoch - 1 < len(oracle_rmse_hist) else np.nan
        rmse_truth_sel = float(np.min(oracle_rmse_hist))
        out["oracle_epoch_truth_best"] = float(e_truth)
        out["oracle_rmse_loss_selected_epoch"] = float(rmse_loss_sel)
        out["oracle_rmse_truth_best_epoch"] = float(rmse_truth_sel)
        out["oracle_epoch_gap"] = float(abs(selected_epoch - e_truth))
        out["oracle_rmse_gap"] = float(rmse_loss_sel - rmse_truth_sel)
    else:
        out["oracle_epoch_truth_best"] = np.nan
        out["oracle_rmse_loss_selected_epoch"] = np.nan
        out["oracle_rmse_truth_best_epoch"] = np.nan
        out["oracle_epoch_gap"] = np.nan
        out["oracle_rmse_gap"] = np.nan

    return out


def summarize_by_case_dz(df_runs: pd.DataFrame) -> pd.DataFrame:
    d = df_runs.copy()
    d["epoch_to_target_capped"] = d["epoch_to_target"].where(d["reached_target"] == 1, d["configured_epochs"])
    return (
        d.groupby(["case_id", "plane", "arch", "loss", "dz_scale"], as_index=False)
        .agg(
            n=("seed", "count"),
            phase_rmse_full_mean=("phase_rmse_full", "mean"),
            phase_rmse_full_std=("phase_rmse_full", "std"),
            phase_ssim_full_mean=("phase_ssim_full", "mean"),
            phase_ssim_full_std=("phase_ssim_full", "std"),
            physics_rmse_full_mean=("physics_rmse_full", "mean"),
            l_data_best_mean=("l_data_best", "mean"),
            l_data_best_std=("l_data_best", "std"),
            reached_target_rate=("reached_target", "mean"),
            epoch_to_target_mean=("epoch_to_target", "mean"),
            epoch_to_target_capped_mean=("epoch_to_target_capped", "mean"),
            observed_epochs_mean=("observed_epochs", "mean"),
        )
    )


def robust_by_case_dz(df_runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, sub in df_runs.groupby(["case_id", "plane", "arch", "loss", "dz_scale"]):
        vals = np.asarray(sub["phase_rmse_full"], dtype=np.float64)
        q1 = float(np.quantile(vals, 0.25))
        q3 = float(np.quantile(vals, 0.75))
        rows.append({
            "case_id": keys[0],
            "plane": keys[1],
            "arch": keys[2],
            "loss": keys[3],
            "dz_scale": keys[4],
            "n": int(vals.size),
            "phase_rmse_median": float(np.median(vals)),
            "phase_rmse_iqr": float(q3 - q1),
            "phase_ssim_median": float(np.median(np.asarray(sub["phase_ssim_full"], dtype=np.float64))),
        })
    return pd.DataFrame(rows)


def pick_best_dz(df_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case_id, sub in df_summary.groupby("case_id"):
        rows.append(sub.loc[sub["phase_rmse_full_mean"].idxmin()].to_dict())
    return pd.DataFrame(rows).sort_values("phase_rmse_full_mean").reset_index(drop=True)


def seed_sensitivity_bestdz(df_runs: pd.DataFrame, best_df: pd.DataFrame) -> pd.DataFrame:
    keys = best_df[["case_id", "dz_scale"]].copy()
    merged = df_runs.merge(keys, on=["case_id", "dz_scale"], how="inner")
    rows = []
    for case_id, sub in merged.groupby("case_id"):
        vals = np.asarray(sub["phase_rmse_full"], dtype=np.float64)
        q1 = float(np.quantile(vals, 0.25))
        q3 = float(np.quantile(vals, 0.75))
        iqr = q3 - q1
        high_thr = q3 + 3.0 * iqr
        rows.append({
            "case_id": case_id,
            "n": int(vals.size),
            "phase_rmse_mean": float(np.mean(vals)),
            "phase_rmse_std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "phase_rmse_median": float(np.median(vals)),
            "phase_rmse_iqr": float(iqr),
            "phase_rmse_min": float(np.min(vals)),
            "phase_rmse_max": float(np.max(vals)),
            "catastrophic_seed_count": int(np.sum(vals > high_thr)),
            "catastrophic_threshold": float(high_thr),
        })
    return pd.DataFrame(rows).sort_values("phase_rmse_mean").reset_index(drop=True)


def _bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 123):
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


def summarize_selection_alignment(df_runs: pd.DataFrame) -> pd.DataFrame:
    d = df_runs[np.isfinite(df_runs["oracle_epoch_gap"])].copy()
    if d.empty:
        return pd.DataFrame(columns=["case_id", "n", "epoch_gap_mean", "rmse_gap_mean"])
    return (
        d.groupby("case_id", as_index=False)
        .agg(
            n=("seed", "count"),
            epoch_gap_mean=("oracle_epoch_gap", "mean"),
            epoch_gap_std=("oracle_epoch_gap", "std"),
            rmse_gap_mean=("oracle_rmse_gap", "mean"),
            rmse_gap_std=("oracle_rmse_gap", "std"),
        )
        .sort_values("rmse_gap_mean")
        .reset_index(drop=True)
    )


def make_figure(df_summary: pd.DataFrame, out_png: str):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    lines = []
    labels = []
    for cid, sub in df_summary.sort_values("case_id").groupby("case_id"):
        s = sub.sort_values("dz_scale")
        ln, = axes[0].plot(s["dz_scale"], s["phase_rmse_full_mean"], marker="o", linewidth=1.2, alpha=0.85)
        axes[1].plot(s["dz_scale"], s["l_data_best_mean"], marker="o", linewidth=1.2, alpha=0.85, color=ln.get_color())
        lines.append(ln)
        labels.append(cid)
    axes[0].set_title("Phase RMSE vs dz scale")
    axes[1].set_title("Best shared L_data vs dz scale")
    axes[0].set_xlabel("dz scale")
    axes[1].set_xlabel("dz scale")
    axes[0].set_ylabel("RMSE")
    axes[1].set_ylabel("L_data")
    axes[0].grid(alpha=0.3)
    axes[1].grid(alpha=0.3)
    fig.legend(
        lines,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=6,
        fontsize=8,
        frameon=False,
        title="Case ID",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="GS-enhanced full matrix dz scan: Plane x Arch(BN/IN/TE) x Loss(Dt/Nm/Tv/Hy) with fair shared-L_data analysis.")
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--dz-scales", default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3")
    p.add_argument("--planes", default="single,dual")
    p.add_argument("--architectures", default="BN,IN,TE")
    p.add_argument("--losses", default="Dt,Nm,Tv,Hy")
    p.add_argument("--tv-weight", type=float, default=1e-4)
    p.add_argument("--hybrid-alpha", type=float, default=0.5)
    p.add_argument("--lambda-inv", type=float, default=0.03)
    p.add_argument("--outdir", default="comparison/arch_loss_dz_scan_gs")
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--gs-steps", type=int, default=10)
    p.add_argument("--early-exit", choices=["off", "on"], default="on")
    p.add_argument("--target-mode", choices=["absolute", "relative", "bn_data_median"], default="bn_data_median")
    p.add_argument("--target-value", type=float, default=0.90)
    p.add_argument("--target-eps", type=float, default=1e-6)
    p.add_argument("--target-k", type=int, default=3)
    p.add_argument("--selection-alignment", choices=["off", "on"], default="off")
    p.add_argument("--t-embed", type=int, default=32)
    p.add_argument("--t-heads", type=int, default=4)
    p.add_argument("--t-ff", type=int, default=64)
    p.add_argument("--t-depth", type=int, default=2)
    p.add_argument("--t-patch", type=int, default=32)
    p.add_argument("--t-dropout", type=float, default=0.0)
    return p.parse_args()


def write_report(args, outdir, df_summary, best_df, robust_df, sens_df, paired_df, align_df, fig_path, target_df):
    path = os.path.join(outdir, "arch_loss_dz_scan_report_gs.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Architecture x Loss x Plane dz Scan Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Naming\n")
        f.write("- Architecture: BN (Baseline U-Net), IN (Inversion-Consistency U-Net), TE (Transformer-Enhanced U-Net)\n")
        f.write("- Case ID format: `S|D-Arch-Loss` (e.g., `D-IN-Hy`)\n")
        f.write("- Loss families: Dt, Nm, Tv, Hy\n\n")

        f.write("## Setup\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- dz_scales: `{args.dz_scales}`\n")
        f.write(f"- planes: `{args.planes}`\n")
        f.write(f"- architectures: `{args.architectures}`\n")
        f.write(f"- losses: `{args.losses}`\n")
        f.write(f"- tv_weight: `{args.tv_weight}`\n")
        f.write(f"- hybrid_alpha: `{args.hybrid_alpha}`\n")
        f.write(f"- lambda_inv: `{args.lambda_inv}`\n")
        f.write(f"- early_exit: `{args.early_exit}`\n")
        f.write(f"- target_mode/value/eps/k: `{args.target_mode}/{args.target_value}/{args.target_eps}/{args.target_k}`\n")
        f.write(f"- selection_alignment: `{args.selection_alignment}`\n")
        f.write(f"- gs_steps: `{args.gs_steps}`\n\n")

        if target_df is not None and not target_df.empty:
            f.write("## BN-Dt Median Target Table\n\n```text\n")
            f.write(target_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
            f.write("\n```\n\n")

        f.write("## Best dz by Case (phase RMSE)\n\n```text\n")
        f.write(best_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        f.write("## Seed Sensitivity at Best dz\n\n```text\n")
        f.write(sens_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        f.write("\n```\n\n")

        if paired_df is not None and not paired_df.empty:
            f.write("## Paired-Seed Stats\n\n")
            f.write("Positive `mean_improvement_b_over_a` favors case_b.\n\n```text\n")
            f.write(paired_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
            f.write("\n```\n\n")

        if align_df is not None and not align_df.empty:
            f.write("## Selection Alignment Summary\n\n```text\n")
            f.write(align_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
            f.write("\n```\n\n")

        f.write("## Outputs\n")
        f.write(f"- figure: `{fig_path}`\n")
        f.write(f"- report: `{path}`\n")
    return path


def build_bn_data_targets(
    ns,
    seeds: List[int],
    dz_scales: List[float],
    epochs: int,
    tv_weight: float,
    hybrid_alpha: float,
    lambda_inv: float,
    target_args,
    targs,
    gs_steps: int,
) -> pd.DataFrame:
    rows = []
    default_dz = float(ns["dz"])
    base_cases = [CaseDef("S-BN-Dt", "single", "BN", "baseline_unet", "Dt"), CaseDef("D-BN-Dt", "dual", "BN", "baseline_unet", "Dt")]
    for case in base_cases:
        for sc in dz_scales:
            dz_used = default_dz * sc
            vals = []
            for sd in seeds:
                res = train_one(
                    ns=ns,
                    case=case,
                    seed=sd,
                    epochs=epochs,
                    dz_used=dz_used,
                    tv_weight=tv_weight,
                    hybrid_alpha=hybrid_alpha,
                    lambda_inv=lambda_inv,
                    early_exit=False,
                    target_mode="absolute",
                    target_value=-np.inf,
                    target_abs=None,
                    target_eps=0.0,
                    target_k=1,
                    selection_alignment=False,
                    t_embed=targs["t_embed"],
                    t_heads=targs["t_heads"],
                    t_ff=targs["t_ff"],
                    t_depth=targs["t_depth"],
                    t_patch=targs["t_patch"],
                    t_dropout=targs["t_dropout"],
                    gs_steps=int(gs_steps),
                )
                vals.append(float(res["l_data_best"]))
            med = float(np.median(vals))
            rows.append({"plane": case.plane, "dz_scale": float(sc), "target_l_data": med, "n": int(len(vals))})
            print(f"[target] plane={case.plane} dz_scale={sc:g} bn_data_median_l_data={med:.6g}")
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    if ns.get("_und_arr") is None and "dual" in parse_list(args.planes):
        raise RuntimeError("Dual-plane requested but UndZ input is missing.")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dz_scales = [float(x.strip()) for x in args.dz_scales.split(",") if x.strip()]

    planes = parse_list(args.planes)
    arches = normalize_arches(parse_list(args.architectures))
    losses = normalize_losses(parse_list(args.losses))
    for p in planes:
        if p not in PLANE_ORDER:
            raise ValueError(f"Unknown plane: {p}")
    for a in arches:
        if a not in ARCH_ORDER:
            raise ValueError(f"Unknown architecture: {a}")
    for l in losses:
        if l not in LOSS_ORDER:
            raise ValueError(f"Unknown loss: {l}")

    cases = build_cases(planes, arches, losses)
    default_dz = float(ns["dz"])

    target_df = pd.DataFrame()
    target_lookup: Dict[Tuple[str, float], float] = {}
    targs = {
        "t_embed": int(args.t_embed),
        "t_heads": int(args.t_heads),
        "t_ff": int(args.t_ff),
        "t_depth": int(args.t_depth),
        "t_patch": int(args.t_patch),
        "t_dropout": float(args.t_dropout),
    }
    if args.target_mode == "bn_data_median":
        target_df = build_bn_data_targets(
            ns=ns,
            seeds=seeds,
            dz_scales=dz_scales,
            epochs=args.epochs,
            tv_weight=args.tv_weight,
            hybrid_alpha=args.hybrid_alpha,
            lambda_inv=args.lambda_inv,
            target_args=args,
            targs=targs,
            gs_steps=int(args.gs_steps),
        )
        for _, r in target_df.iterrows():
            target_lookup[(str(r["plane"]), float(r["dz_scale"]))] = float(r["target_l_data"])
        target_df.to_csv(os.path.join(args.outdir, "bn_data_median_targets_gs.csv"), index=False)

    rows = []
    total = len(cases) * len(dz_scales) * len(seeds)
    done = 0
    for c in cases:
        for sc in dz_scales:
            dz_used = default_dz * sc
            for sd in seeds:
                target_abs = None
                if args.target_mode == "bn_data_median":
                    target_abs = target_lookup.get((c.plane, float(sc)))
                res = train_one(
                    ns=ns,
                    case=c,
                    seed=sd,
                    epochs=args.epochs,
                    dz_used=dz_used,
                    tv_weight=args.tv_weight,
                    hybrid_alpha=args.hybrid_alpha,
                    lambda_inv=(args.lambda_inv if c.arch == "IN" else 0.0),
                    early_exit=(args.early_exit == "on"),
                    target_mode=args.target_mode,
                    target_value=args.target_value,
                    target_abs=target_abs,
                    target_eps=args.target_eps,
                    target_k=args.target_k,
                    selection_alignment=(args.selection_alignment == "on"),
                    t_embed=targs["t_embed"],
                    t_heads=targs["t_heads"],
                    t_ff=targs["t_ff"],
                    t_depth=targs["t_depth"],
                    t_patch=targs["t_patch"],
                    t_dropout=targs["t_dropout"],
                    gs_steps=int(args.gs_steps),
                )
                rows.append(res)
                done += 1
                print(f"[{done}/{total}] case={c.case_id} seed={sd} dz_scale={sc:g} done")

    df_runs = pd.DataFrame(rows)
    df_runs["epoch_to_target_capped"] = df_runs["epoch_to_target"].where(df_runs["reached_target"] == 1, df_runs["configured_epochs"])
    df_summary = summarize_by_case_dz(df_runs)
    best_df = pick_best_dz(df_summary)
    robust_df = robust_by_case_dz(df_runs)
    sens_df = seed_sensitivity_bestdz(df_runs, best_df)

    best_keys = best_df[["case_id", "dz_scale"]].copy()
    best_runs = df_runs.merge(best_keys, on=["case_id", "dz_scale"], how="inner")

    paired_frames = []
    for metric, hib in [("phase_rmse_full", False), ("epoch_to_target_capped", False)]:
        paired = paired_seed_stats(best_runs, metric, hib, int(args.bootstrap_samples))
        if not paired.empty:
            paired_frames.append(paired)
    paired_df = pd.concat(paired_frames, ignore_index=True) if paired_frames else pd.DataFrame()

    align_df = summarize_selection_alignment(best_runs)

    all_runs_csv = os.path.join(args.outdir, "all_runs_gs.csv")
    summary_csv = os.path.join(args.outdir, "summary_by_case_dz_gs.csv")
    best_csv = os.path.join(args.outdir, "best_dz_by_case_gs.csv")
    robust_csv = os.path.join(args.outdir, "robust_by_case_dz_gs.csv")
    sens_csv = os.path.join(args.outdir, "seed_sensitivity_bestdz_gs.csv")
    paired_csv = os.path.join(args.outdir, "paired_seed_stats_gs.csv")
    align_csv = os.path.join(args.outdir, "selection_alignment_summary_gs.csv")

    df_runs.to_csv(all_runs_csv, index=False)
    df_summary.to_csv(summary_csv, index=False)
    best_df.to_csv(best_csv, index=False)
    robust_df.to_csv(robust_csv, index=False)
    sens_df.to_csv(sens_csv, index=False)
    paired_df.to_csv(paired_csv, index=False)
    align_df.to_csv(align_csv, index=False)

    fig_path = os.path.join(args.outdir, "arch_loss_dz_curves_gs.png")
    make_figure(df_summary, fig_path)
    report_path = write_report(args, args.outdir, df_summary, best_df, robust_df, sens_df, paired_df, align_df, fig_path, target_df)

    print("Completed architecture-loss-plane dz scan.")
    print("all runs:", all_runs_csv)
    print("summary:", summary_csv)
    print("best dz:", best_csv)
    print("robust:", robust_csv)
    print("seed sensitivity:", sens_csv)
    print("paired stats:", paired_csv)
    print("selection alignment:", align_csv)
    if args.target_mode == "bn_data_median":
        print("targets:", os.path.join(args.outdir, "bn_data_median_targets_gs.csv"))
    print("figure:", fig_path)
    print("report:", report_path)


if __name__ == "__main__":
    main()
