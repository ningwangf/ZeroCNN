#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import tensorflow as tf

# Ensure project root is on PYTHONPATH when launched as a script.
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
)


def canonical_case_id(case_id: str) -> str:
    parts = str(case_id).strip().split("-")
    if len(parts) != 3:
        return str(case_id).strip()
    p, a, l = parts
    a = ARCH_ALIAS.get(a, a)
    l = LOSS_ALIAS.get(l, l)
    return f"{p}-{a}-{l}"


def train_and_predict_phase(
    ns,
    case,
    seed: int,
    epochs: int,
    dz_scale: float,
    tv_weight: float,
    hybrid_alpha: float,
    lambda_inv: float,
) -> np.ndarray:
    set_seed(int(seed))
    dz_used = float(ns["dz"]) * float(dz_scale)
    ns["Class"].Z = dz_used
    ns["Class2"].Z = -dz_used

    objective_loss, phase_from_output, _, _ = make_loss_bundle(ns, case, tv_weight, hybrid_alpha)

    # Keep transformer settings aligned with benchmark default.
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
    return dphase + ph0


def load_or_predict(
    ns,
    case,
    seed: int,
    epochs: int,
    dz_scale: float,
    tv_weight: float,
    hybrid_alpha: float,
    lambda_inv: float,
    cache_dir: Path,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{case.case_id}_dz{dz_scale:g}_seed{int(seed)}.npz".replace(".", "p")
    cache_path = cache_dir / key
    if cache_path.exists():
        return np.load(cache_path)["pred_phase"]

    pred_phase = train_and_predict_phase(
        ns=ns,
        case=case,
        seed=seed,
        epochs=epochs,
        dz_scale=dz_scale,
        tv_weight=tv_weight,
        hybrid_alpha=hybrid_alpha,
        lambda_inv=lambda_inv,
    )
    np.savez_compressed(cache_path, pred_phase=pred_phase)
    return pred_phase


def render_case_page(
    pdf: PdfPages,
    case_id: str,
    dz_curve: pd.DataFrame,
    picks: pd.DataFrame,
    truth_phase: np.ndarray,
    pred_by_dz: Dict[float, np.ndarray],
):
    dz_sorted = sorted(dz_curve["dz_scale"].astype(float).tolist())
    mean_by_dz = dz_curve.set_index("dz_scale")["rmse_mean"].to_dict()
    best_by_dz = dz_curve.set_index("dz_scale")["rmse_best_seed"].to_dict()

    all_images = [truth_phase] + [pred_by_dz[dz] for dz in dz_sorted]
    vmin = float(min(np.min(a) for a in all_images))
    vmax = float(max(np.max(a) for a in all_images))

    fig = plt.figure(figsize=(11.0, 14.0))
    gs = fig.add_gridspec(nrows=4, ncols=3, height_ratios=[1.15, 1.0, 1.0, 1.0], hspace=0.34, wspace=0.26)

    ax = fig.add_subplot(gs[0, :])
    xs = np.array(dz_sorted, dtype=np.float64)
    ys_best = np.array([best_by_dz[v] for v in dz_sorted], dtype=np.float64)
    ys_mean = np.array([mean_by_dz[v] for v in dz_sorted], dtype=np.float64)
    ax.plot(xs, ys_best, marker="o", linewidth=2.0, label="Best seed RMSE")
    ax.plot(xs, ys_mean, marker="s", linewidth=2.0, label="Mean RMSE")
    ax.set_xlabel("dz scale")
    ax.set_ylabel("Phase RMSE")
    ax.set_title(f"{case_id}: RMSE vs dz")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")

    # 8 predicted images first, truth image last.
    slots: List[Tuple[int, int]] = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)]
    last_im = None
    for idx, dz in enumerate(dz_sorted):
        r, c = slots[idx]
        axi = fig.add_subplot(gs[r, c])
        im = axi.imshow(pred_by_dz[dz], cmap="viridis", vmin=vmin, vmax=vmax)
        row = picks.loc[np.isclose(picks["dz_scale"].astype(float), dz)].iloc[0]
        seed = int(row["seed"])
        rmse = float(row["phase_rmse_full"])
        axi.set_title(f"dz={dz:g}, seed={seed}\nRMSE={rmse:.5f}", fontsize=9)
        axi.axis("off")
        last_im = im

    r, c = slots[-1]
    ax_truth = fig.add_subplot(gs[r, c])
    im_truth = ax_truth.imshow(truth_phase, cmap="viridis", vmin=vmin, vmax=vmax)
    ax_truth.set_title("Truth phase", fontsize=9)
    ax_truth.axis("off")
    last_im = im_truth if last_im is None else last_im

    if last_im is not None:
        fig.colorbar(last_im, ax=fig.axes, fraction=0.013, pad=0.01)

    fig.suptitle(f"Case report: {case_id}", fontsize=14)
    pdf.savefig(fig, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Build 24-page casewise dz report (best-seed phase per dz + truth).")
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--all-runs", default="comparison/arch_loss_dz_scan/all_runs.csv")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--outdir", default="comparison/casewise_dz_phase_report")
    p.add_argument("--outpdf", default="casewise_dz_phase_report.pdf")
    p.add_argument("--cases", default="all", help="Comma list of canonical case IDs or 'all'")
    p.add_argument("--copy-to-paper", action="store_true")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = outdir / "phase_cache"

    df = pd.read_csv(args.all_runs)
    if "case_id" not in df.columns:
        raise RuntimeError(f"Missing 'case_id' in {args.all_runs}")
    df = df.copy()
    df["case_id"] = df["case_id"].astype(str).map(canonical_case_id)

    if args.cases.strip().lower() != "all":
        keep = [canonical_case_id(x.strip()) for x in args.cases.split(",") if x.strip()]
        df = df[df["case_id"].isin(keep)].copy()
        if df.empty:
            raise RuntimeError("No matching cases after --cases filter.")

    # Stable case order by canonical ID.
    case_ids = sorted(df["case_id"].unique().tolist())

    ns = load_notebook_runtime(args.notebook)
    truth_phase = np.array(ns["true_phase"])

    cases = build_cases(["single", "dual"], ["BN", "IN", "TE"], ["Dt", "Nm", "Tv", "Hy"])
    case_map = {c.case_id: c for c in cases}

    pdf_path = outdir / args.outpdf
    with PdfPages(pdf_path) as pdf:
        for i, cid in enumerate(case_ids, 1):
            if cid not in case_map:
                print(f"[{i}/{len(case_ids)}] skip unknown case: {cid}")
                continue
            case = case_map[cid]
            sub = df[df["case_id"] == cid].copy()
            if sub.empty:
                continue

            # Per-dz curves:
            dz_curve = (
                sub.groupby("dz_scale", as_index=False)
                .agg(
                    rmse_mean=("phase_rmse_full", "mean"),
                    rmse_best_seed=("phase_rmse_full", "min"),
                )
                .sort_values("dz_scale")
                .reset_index(drop=True)
            )

            # For each dz, pick best seed by RMSE.
            picks = (
                sub.sort_values(["dz_scale", "phase_rmse_full", "seed"], ascending=[True, True, True])
                .groupby("dz_scale", as_index=False)
                .head(1)
                .sort_values("dz_scale")
                .reset_index(drop=True)
            )

            pred_by_dz: Dict[float, np.ndarray] = {}
            for _, row in picks.iterrows():
                dz_scale = float(row["dz_scale"])
                seed = int(row["seed"])
                tv_weight = float(row["tv_weight"]) if "tv_weight" in row and np.isfinite(row["tv_weight"]) else 1e-4
                hybrid_alpha = float(row["hybrid_alpha"]) if "hybrid_alpha" in row and np.isfinite(row["hybrid_alpha"]) else 0.5
                lambda_inv = float(row["lambda_inv"]) if "lambda_inv" in row and np.isfinite(row["lambda_inv"]) else 0.03
                if case.arch != "IN":
                    lambda_inv = 0.0

                pred = load_or_predict(
                    ns=ns,
                    case=case,
                    seed=seed,
                    epochs=int(args.epochs),
                    dz_scale=dz_scale,
                    tv_weight=tv_weight,
                    hybrid_alpha=hybrid_alpha,
                    lambda_inv=lambda_inv,
                    cache_dir=cache_dir,
                )
                pred_by_dz[dz_scale] = pred

            render_case_page(
                pdf=pdf,
                case_id=cid,
                dz_curve=dz_curve,
                picks=picks,
                truth_phase=truth_phase,
                pred_by_dz=pred_by_dz,
            )
            print(f"[{i}/{len(case_ids)}] wrote page for {cid}")

    print("wrote:", str(pdf_path))

    if args.copy_to_paper:
        dst = Path("paper/fig/casewise_dz_phase_report.pdf")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(pdf_path.read_bytes())
        print("copied:", str(dst))


if __name__ == "__main__":
    main()
