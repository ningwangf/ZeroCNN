#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

# Ensure project root is on PYTHONPATH when launched from scripts/containers.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.arch_compare.run_arch_loss_dz_scan import (
    ARCH_ALIAS,
    LOSS_ALIAS,
    build_cases,
    build_model,
    invert_tensor,
    load_notebook_runtime,
    make_loss_bundle,
    maybe_reduce_lr,
    set_seed,
    _simulate_intensity,
)


def canonical_case_id(case_id: str) -> str:
    parts = case_id.strip().split("-")
    if len(parts) != 3:
        return case_id.strip()
    p, a, l = parts
    a = ARCH_ALIAS.get(a, a)
    l = LOSS_ALIAS.get(l, l)
    return f"{p}-{a}-{l}"


def select_seed(all_runs_csv: str, case_id: str, dz_scale: float) -> int:
    df = pd.read_csv(all_runs_csv)
    if "case_id" not in df.columns:
        raise RuntimeError(f"Missing case_id in {all_runs_csv}")
    df = df.copy()
    df["case_id_canon"] = df["case_id"].astype(str).map(canonical_case_id)
    target = canonical_case_id(case_id)

    sub = df[df["case_id_canon"] == target].copy()
    if sub.empty:
        raise RuntimeError(f"Case {case_id} not found in {all_runs_csv}")

    sub["dz_diff"] = (sub["dz_scale"].astype(float) - float(dz_scale)).abs()
    sub = sub[sub["dz_diff"] < 1e-6]
    if sub.empty:
        raise RuntimeError(f"Case {case_id} with dz_scale={dz_scale} not found in {all_runs_csv}")

    pick = sub.sort_values("phase_rmse_full", ascending=True).iloc[0]
    return int(pick["seed"])


def train_and_export(ns, case, seed: int, epochs: int, dz_scale: float, tv_weight: float, hybrid_alpha: float, lambda_inv: float):
    set_seed(seed)
    dz_used = float(ns["dz"]) * float(dz_scale)
    ns["Class"].Z = dz_used
    ns["Class2"].Z = -dz_used

    objective_loss, phase_from_output, _, _ = make_loss_bundle(ns, case, tv_weight, hybrid_alpha)

    model = build_model(ns, case.arch_key, 32, 4, 64, 2, 32, 0.0)
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(ns["LR"]))

    x = tf.cast(ns["inputCNN"], tf.float32)
    y = tf.cast(ns["Ground_truth"], tf.float32)

    best_total = np.inf
    best_weights = None
    bad_epochs = 0

    for _ in range(int(epochs)):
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
        if total_v < best_total:
            best_total = total_v
            best_weights = model.get_weights()

        best_total, bad_epochs, _ = maybe_reduce_lr(
            optimizer=optimizer,
            best_loss=best_total,
            bad_epochs=bad_epochs,
            current_loss=total_v,
            factor=float(ns["LR_reduce_fac"]),
            patience=int(ns["LR_patiece"]),
        )

    if best_weights is not None:
        model.set_weights(best_weights)

    pred = model(x, training=False)
    dphase = tf.squeeze(pred, axis=[0, -1]).numpy()
    ph0 = tf.squeeze(x, axis=[0, -1]).numpy()
    pred_phase = dphase + ph0

    true_phase = np.array(ns["true_phase"]) 
    measured_plus = np.array(ns["up"]) 
    pred_plus = _simulate_intensity(ns, pred_phase, use_minus=False)

    return {
        "pred_phase": pred_phase,
        "true_phase": true_phase,
        "measured_plus": measured_plus,
        "pred_plus": np.array(pred_plus),
        "dz_used": dz_used,
    }


def save_comparison_figure(true_phase, baseline_payload, best_payload, out_png: str, title: str):
    baseline_phase = baseline_payload["pred_phase"]
    best_phase = best_payload["pred_phase"]

    ph_vmin = float(np.min([true_phase.min(), baseline_phase.min(), best_phase.min()]))
    ph_vmax = float(np.max([true_phase.max(), baseline_phase.max(), best_phase.max()]))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
    im0 = ax[0].imshow(true_phase, cmap="viridis", vmin=ph_vmin, vmax=ph_vmax)
    ax[0].set_title("True phase")
    ax[0].axis("off")
    fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)

    im1 = ax[1].imshow(baseline_phase, cmap="viridis", vmin=ph_vmin, vmax=ph_vmax)
    ax[1].set_title("Baseline predicted phase")
    ax[1].axis("off")
    fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)

    im2 = ax[2].imshow(best_phase, cmap="viridis", vmin=ph_vmin, vmax=ph_vmax)
    ax[2].set_title("Best-case predicted phase")
    ax[2].axis("off")
    fig.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Export visual comparison for a selected case.")
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--all-runs", default="comparison/arch_loss_dz_scan/all_runs.csv")
    p.add_argument("--baseline-case-id", default="S-BN-Dt")
    p.add_argument("--baseline-dz-scale", type=float, default=1.0)
    p.add_argument("--case-id", default="S-IN-Nm")
    p.add_argument("--dz-scale", type=float, default=0.8)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--tv-weight", type=float, default=1e-4)
    p.add_argument("--hybrid-alpha", type=float, default=0.5)
    p.add_argument("--lambda-inv", type=float, default=0.03)
    p.add_argument("--outdir", default="comparison/case_visuals")
    p.add_argument("--outname", default="s_in_nm_dz08_comparison.png")
    p.add_argument("--copy-to-paper", action="store_true")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    seed = select_seed(args.all_runs, args.case_id, args.dz_scale)
    baseline_seed = select_seed(args.all_runs, args.baseline_case_id, args.baseline_dz_scale)
    print(f"Selected best-case seed from CSV: {seed}")
    print(f"Selected baseline seed from CSV: {baseline_seed}")

    ns = load_notebook_runtime(args.notebook)

    cases = build_cases(["single", "dual"], ["BN", "IN", "TE"], ["Dt", "Nm", "Tv", "Hy"])
    case_map = {c.case_id: c for c in cases}
    cid = canonical_case_id(args.case_id)
    bcid = canonical_case_id(args.baseline_case_id)
    if cid not in case_map:
        raise RuntimeError(f"Unknown case id: {args.case_id} -> {cid}")
    if bcid not in case_map:
        raise RuntimeError(f"Unknown baseline case id: {args.baseline_case_id} -> {bcid}")
    case = case_map[cid]
    baseline_case = case_map[bcid]

    baseline_payload = train_and_export(
        ns=ns,
        case=baseline_case,
        seed=baseline_seed,
        epochs=args.epochs,
        dz_scale=args.baseline_dz_scale,
        tv_weight=args.tv_weight,
        hybrid_alpha=args.hybrid_alpha,
        lambda_inv=(args.lambda_inv if baseline_case.arch == "IN" else 0.0),
    )

    best_payload = train_and_export(
        ns=ns,
        case=case,
        seed=seed,
        epochs=args.epochs,
        dz_scale=args.dz_scale,
        tv_weight=args.tv_weight,
        hybrid_alpha=args.hybrid_alpha,
        lambda_inv=(args.lambda_inv if case.arch == "IN" else 0.0),
    )

    out_png = os.path.join(args.outdir, args.outname)
    title = (
        f"Truth vs baseline ({bcid}, dz={args.baseline_dz_scale:g}, seed={baseline_seed}) "
        f"vs best ({cid}, dz={args.dz_scale:g}, seed={seed})"
    )
    save_comparison_figure(best_payload["true_phase"], baseline_payload, best_payload, out_png, title)
    print(f"wrote: {out_png}")

    if args.copy_to_paper:
        paper_path = "paper/fig/s_in_nm_case_visual_comparison.png"
        Path(paper_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_png, "rb") as src, open(paper_path, "wb") as dst:
            dst.write(src.read())
        print(f"copied: {paper_path}")


if __name__ == "__main__":
    main()
