#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

# Ensure project root is on PYTHONPATH when launched from scripts/containers.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.arch_compare.run_arch_loss_dz_scan import (  # noqa: E402
    _simulate_intensity,
    build_cases,
    load_notebook_runtime,
)
from tools.arch_compare.export_case_visuals import (  # noqa: E402
    canonical_case_id,
    train_and_export,
)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _p95_abs(a: np.ndarray) -> float:
    return float(np.quantile(np.abs(a), 0.95))


def _save_phase_intensity_2x3(
    true_phase: np.ndarray,
    baseline_phase: np.ndarray,
    best_phase: np.ndarray,
    measured_intensity: np.ndarray,
    baseline_intensity: np.ndarray,
    best_intensity: np.ndarray,
    baseline_label: str,
    title: str,
    out_png: str,
) -> None:
    ph_vmin = float(np.min([true_phase.min(), baseline_phase.min(), best_phase.min()]))
    ph_vmax = float(np.max([true_phase.max(), baseline_phase.max(), best_phase.max()]))
    it_vmin = float(np.min([measured_intensity.min(), baseline_intensity.min(), best_intensity.min()]))
    it_vmax = float(np.max([measured_intensity.max(), baseline_intensity.max(), best_intensity.max()]))

    fig, ax = plt.subplots(2, 3, figsize=(13, 8))

    im00 = ax[0, 0].imshow(true_phase, cmap="viridis", vmin=ph_vmin, vmax=ph_vmax)
    ax[0, 0].set_title("Truth phase")
    ax[0, 0].axis("off")
    fig.colorbar(im00, ax=ax[0, 0], fraction=0.046, pad=0.04)

    im01 = ax[0, 1].imshow(baseline_phase, cmap="viridis", vmin=ph_vmin, vmax=ph_vmax)
    ax[0, 1].set_title(f"{baseline_label} phase")
    ax[0, 1].axis("off")
    fig.colorbar(im01, ax=ax[0, 1], fraction=0.046, pad=0.04)

    im02 = ax[0, 2].imshow(best_phase, cmap="viridis", vmin=ph_vmin, vmax=ph_vmax)
    ax[0, 2].set_title("Best-case phase")
    ax[0, 2].axis("off")
    fig.colorbar(im02, ax=ax[0, 2], fraction=0.046, pad=0.04)

    im10 = ax[1, 0].imshow(measured_intensity, cmap="magma", vmin=it_vmin, vmax=it_vmax)
    ax[1, 0].set_title("Measured intensity (+dz)")
    ax[1, 0].axis("off")
    fig.colorbar(im10, ax=ax[1, 0], fraction=0.046, pad=0.04)

    im11 = ax[1, 1].imshow(baseline_intensity, cmap="magma", vmin=it_vmin, vmax=it_vmax)
    ax[1, 1].set_title(f"{baseline_label} intensity (+dz)")
    ax[1, 1].axis("off")
    fig.colorbar(im11, ax=ax[1, 1], fraction=0.046, pad=0.04)

    im12 = ax[1, 2].imshow(best_intensity, cmap="magma", vmin=it_vmin, vmax=it_vmax)
    ax[1, 2].set_title("Best-case intensity (+dz)")
    ax[1, 2].axis("off")
    fig.colorbar(im12, ax=ax[1, 2], fraction=0.046, pad=0.04)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _save_didz_residual_1x3(
    residual_baseline: np.ndarray,
    residual_best: np.ndarray,
    baseline_label: str,
    didz_ref_label: str,
    title: str,
    out_png: str,
) -> None:
    diff_abs = np.abs(residual_baseline) - np.abs(residual_best)
    vmax = float(
        np.max(
            [
                np.abs(residual_baseline).max(),
                np.abs(residual_best).max(),
            ]
        )
    )
    vmax = max(vmax, 1e-12)
    dmax = float(np.max(np.abs(diff_abs)))
    dmax = max(dmax, 1e-12)

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.5))

    im0 = ax[0].imshow(residual_baseline, cmap="seismic", vmin=-vmax, vmax=vmax)
    ax[0].set_title(f"dIdz residual: {baseline_label}\n({didz_ref_label})")
    ax[0].axis("off")
    fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)

    im1 = ax[1].imshow(residual_best, cmap="seismic", vmin=-vmax, vmax=vmax)
    ax[1].set_title(f"dIdz residual: best-case\n({didz_ref_label})")
    ax[1].axis("off")
    fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)

    im2 = ax[2].imshow(diff_abs, cmap="coolwarm", vmin=-dmax, vmax=dmax)
    ax[2].set_title("|residual baseline| - |residual best|")
    ax[2].axis("off")
    fig.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _write_metrics_csv(path: str, rows):
    cols = [
        "comparison",
        "method",
        "didz_ref_dz_scale",
        "phase_rmse",
        "intensity_rmse",
        "didz_residual_rmse",
        "didz_residual_mae",
        "didz_residual_p95_abs",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _copy(src: str, dst: str):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(fi.read())


def _select_seed_flexible(all_runs_csv: str, case_id: str, dz_scale: float) -> int:
    import pandas as pd
    df = pd.read_csv(all_runs_csv)
    if "case_id" not in df.columns:
        raise RuntimeError(f"Missing case_id in {all_runs_csv}")
    df = df.copy()
    df["case_id_canon"] = df["case_id"].astype(str).map(canonical_case_id)
    target = canonical_case_id(case_id)
    sub = df[df["case_id_canon"] == target].copy()
    if sub.empty:
        raise RuntimeError(f"Case {case_id} not found in {all_runs_csv}")

    # Compatibility: old outputs use dz_scale; learnable-dz outputs use dz_scale_init.
    if "dz_scale" in sub.columns:
        dz_col = "dz_scale"
    elif "dz_scale_init" in sub.columns:
        dz_col = "dz_scale_init"
    else:
        raise RuntimeError(f"Neither dz_scale nor dz_scale_init found in {all_runs_csv}")

    sub["dz_diff"] = (sub[dz_col].astype(float) - float(dz_scale)).abs()
    sub = sub[sub["dz_diff"] < 1e-6]
    if sub.empty:
        raise RuntimeError(f"Case {case_id} with {dz_col}={dz_scale} not found in {all_runs_csv}")
    pick = sub.sort_values("phase_rmse_full", ascending=True).iloc[0]
    return int(pick["seed"])


def main():
    p = argparse.ArgumentParser(
        description="Export qualitative phase/intensity and dIdz-residual comparisons for baseline vs best-case."
    )
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--all-runs", default="comparison/arch_loss_dz_scan/all_runs.csv")
    p.add_argument("--best-case-id", default="S-IN-Nm")
    p.add_argument("--best-dz-scale", type=float, default=0.8)
    p.add_argument("--baseline-case-id", default="S-BN-Dt")
    p.add_argument("--baseline-dz-scale", type=float, default=1.0)
    p.add_argument("--tie-dz-scale", type=float, default=1.0)
    p.add_argument("--didz-ref-dz-scale", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--tv-weight", type=float, default=1e-4)
    p.add_argument("--hybrid-alpha", type=float, default=0.5)
    p.add_argument("--lambda-inv", type=float, default=0.03)
    p.add_argument("--outdir", default="comparison/qualitative_didz")
    p.add_argument("--name-tag", default="", help="Optional suffix tag for output filenames (e.g., learnable_20260316).")
    p.add_argument("--copy-to-paper", action="store_true")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    ns = load_notebook_runtime(args.notebook)

    cases = build_cases(["single", "dual"], ["BN", "IN", "TE"], ["Dt", "Nm", "Tv", "Hy"])
    case_map = {c.case_id: c for c in cases}

    best_cid = canonical_case_id(args.best_case_id)
    base_cid = canonical_case_id(args.baseline_case_id)
    if best_cid not in case_map:
        raise RuntimeError(f"Unknown best case id: {args.best_case_id} -> {best_cid}")
    if base_cid not in case_map:
        raise RuntimeError(f"Unknown baseline case id: {args.baseline_case_id} -> {base_cid}")
    best_case = case_map[best_cid]
    base_case = case_map[base_cid]

    best_seed = _select_seed_flexible(args.all_runs, best_cid, args.best_dz_scale)
    base_seed = _select_seed_flexible(args.all_runs, base_cid, args.baseline_dz_scale)
    print(f"Selected best-case seed: {best_seed}")
    print(f"Selected notebook-baseline seed: {base_seed}")

    baseline_payload = train_and_export(
        ns=ns,
        case=base_case,
        seed=base_seed,
        epochs=args.epochs,
        dz_scale=args.baseline_dz_scale,
        tv_weight=args.tv_weight,
        hybrid_alpha=args.hybrid_alpha,
        lambda_inv=(args.lambda_inv if base_case.arch == "IN" else 0.0),
    )
    best_payload = train_and_export(
        ns=ns,
        case=best_case,
        seed=best_seed,
        epochs=args.epochs,
        dz_scale=args.best_dz_scale,
        tv_weight=args.tv_weight,
        hybrid_alpha=args.hybrid_alpha,
        lambda_inv=(args.lambda_inv if best_case.arch == "IN" else 0.0),
    )

    true_phase = np.asarray(best_payload["true_phase"], dtype=np.float32)
    measured_intensity = np.asarray(best_payload["measured_plus"], dtype=np.float32)

    tie_phase = np.asarray(tf.squeeze(ns["inputCNN"], axis=[0, -1]), dtype=np.float32)
    dz_base = float(ns["dz"])
    tie_dz_used = dz_base * float(args.tie_dz_scale)
    ns["Class"].Z = tie_dz_used
    ns["Class2"].Z = -tie_dz_used
    tie_intensity = np.asarray(_simulate_intensity(ns, tie_phase, use_minus=False), dtype=np.float32)

    didz_true = np.asarray(tf.squeeze(ns["Ground_truth"], axis=[0, -1]), dtype=np.float32)

    # Fair dIdz comparison: use one shared reference dz for all methods.
    didz_ref_dz_used = dz_base * float(args.didz_ref_dz_scale)
    ns["Class"].Z = didz_ref_dz_used
    ns["Class2"].Z = -didz_ref_dz_used
    tie_intensity_ref = np.asarray(_simulate_intensity(ns, tie_phase, use_minus=False), dtype=np.float32)
    baseline_intensity_ref = np.asarray(
        _simulate_intensity(ns, np.asarray(baseline_payload["pred_phase"], dtype=np.float32), use_minus=False),
        dtype=np.float32,
    )
    best_intensity_ref = np.asarray(
        _simulate_intensity(ns, np.asarray(best_payload["pred_phase"], dtype=np.float32), use_minus=False),
        dtype=np.float32,
    )

    didz_tie = tie_intensity_ref / float(didz_ref_dz_used)
    didz_base_model = baseline_intensity_ref / float(didz_ref_dz_used)
    didz_best = best_intensity_ref / float(didz_ref_dz_used)

    residual_tie = didz_true - didz_tie
    residual_base_model = didz_true - didz_base_model
    residual_best = didz_true - didz_best

    tag = str(args.name_tag).strip()
    suffix = f"_{tag}" if tag else ""

    # Figure 1: truth vs TIE baseline vs best (phase + intensity).
    fig1 = os.path.join(args.outdir, f"qual_tie_vs_best{suffix}.png")
    _save_phase_intensity_2x3(
        true_phase=true_phase,
        baseline_phase=tie_phase,
        best_phase=np.asarray(best_payload["pred_phase"], dtype=np.float32),
        measured_intensity=measured_intensity,
        baseline_intensity=tie_intensity,
        best_intensity=np.asarray(best_payload["pred_plus"], dtype=np.float32),
        baseline_label=f"TIE baseline (dz={args.tie_dz_scale:g})",
        title=f"Truth vs TIE baseline vs best ({best_cid}, dz={args.best_dz_scale:g}, seed={best_seed})",
        out_png=fig1,
    )

    # Figure 2: truth vs baseline model vs best (phase + intensity).
    fig2 = os.path.join(args.outdir, f"qual_notebook_baseline_vs_best{suffix}.png")
    _save_phase_intensity_2x3(
        true_phase=true_phase,
        baseline_phase=np.asarray(baseline_payload["pred_phase"], dtype=np.float32),
        best_phase=np.asarray(best_payload["pred_phase"], dtype=np.float32),
        measured_intensity=measured_intensity,
        baseline_intensity=np.asarray(baseline_payload["pred_plus"], dtype=np.float32),
        best_intensity=np.asarray(best_payload["pred_plus"], dtype=np.float32),
        baseline_label=f"Baseline ({base_cid}, dz={args.baseline_dz_scale:g})",
        title=(
            f"Truth vs baseline ({base_cid}, dz={args.baseline_dz_scale:g}, seed={base_seed}) "
            f"vs best ({best_cid}, dz={args.best_dz_scale:g}, seed={best_seed})"
        ),
        out_png=fig2,
    )

    # Residual comparisons.
    fig3 = os.path.join(args.outdir, f"didz_residual_tie_vs_best{suffix}.png")
    _save_didz_residual_1x3(
        residual_baseline=residual_tie,
        residual_best=residual_best,
        baseline_label="TIE baseline",
        didz_ref_label=f"ref dz_scale={args.didz_ref_dz_scale:g}",
        title=f"dIdz residual: TIE baseline vs best ({best_cid})",
        out_png=fig3,
    )

    fig4 = os.path.join(args.outdir, f"didz_residual_notebook_baseline_vs_best{suffix}.png")
    _save_didz_residual_1x3(
        residual_baseline=residual_base_model,
        residual_best=residual_best,
        baseline_label="Baseline",
        didz_ref_label=f"ref dz_scale={args.didz_ref_dz_scale:g}",
        title=f"dIdz residual: baseline vs best ({best_cid})",
        out_png=fig4,
    )

    rows = [
        {
            "comparison": "tie_vs_best",
            "method": "tie_baseline",
            "didz_ref_dz_scale": float(args.didz_ref_dz_scale),
            "phase_rmse": _rmse(tie_phase, true_phase),
            "intensity_rmse": _rmse(tie_intensity, measured_intensity),
            "didz_residual_rmse": _rmse(residual_tie, np.zeros_like(residual_tie)),
            "didz_residual_mae": _mae(residual_tie, np.zeros_like(residual_tie)),
            "didz_residual_p95_abs": _p95_abs(residual_tie),
        },
        {
            "comparison": "tie_vs_best",
            "method": "best_case",
            "didz_ref_dz_scale": float(args.didz_ref_dz_scale),
            "phase_rmse": _rmse(np.asarray(best_payload["pred_phase"], dtype=np.float32), true_phase),
            "intensity_rmse": _rmse(np.asarray(best_payload["pred_plus"], dtype=np.float32), measured_intensity),
            "didz_residual_rmse": _rmse(residual_best, np.zeros_like(residual_best)),
            "didz_residual_mae": _mae(residual_best, np.zeros_like(residual_best)),
            "didz_residual_p95_abs": _p95_abs(residual_best),
        },
        {
            "comparison": "notebook_baseline_vs_best",
            "method": "notebook_baseline_model",
            "didz_ref_dz_scale": float(args.didz_ref_dz_scale),
            "phase_rmse": _rmse(np.asarray(baseline_payload["pred_phase"], dtype=np.float32), true_phase),
            "intensity_rmse": _rmse(np.asarray(baseline_payload["pred_plus"], dtype=np.float32), measured_intensity),
            "didz_residual_rmse": _rmse(residual_base_model, np.zeros_like(residual_base_model)),
            "didz_residual_mae": _mae(residual_base_model, np.zeros_like(residual_base_model)),
            "didz_residual_p95_abs": _p95_abs(residual_base_model),
        },
        {
            "comparison": "notebook_baseline_vs_best",
            "method": "best_case",
            "didz_ref_dz_scale": float(args.didz_ref_dz_scale),
            "phase_rmse": _rmse(np.asarray(best_payload["pred_phase"], dtype=np.float32), true_phase),
            "intensity_rmse": _rmse(np.asarray(best_payload["pred_plus"], dtype=np.float32), measured_intensity),
            "didz_residual_rmse": _rmse(residual_best, np.zeros_like(residual_best)),
            "didz_residual_mae": _mae(residual_best, np.zeros_like(residual_best)),
            "didz_residual_p95_abs": _p95_abs(residual_best),
        },
    ]
    metrics_csv = os.path.join(args.outdir, f"qualitative_didz_metrics{suffix}.csv")
    _write_metrics_csv(metrics_csv, rows)

    print("wrote:", fig1)
    print("wrote:", fig2)
    print("wrote:", fig3)
    print("wrote:", fig4)
    print("wrote:", metrics_csv)

    if args.copy_to_paper:
        paper_map = {
            fig1: f"paper/fig/qual_tie_vs_best{suffix}.png",
            fig2: f"paper/fig/qual_notebook_baseline_vs_best{suffix}.png",
            fig3: f"paper/fig/didz_residual_tie_vs_best{suffix}.png",
            fig4: f"paper/fig/didz_residual_notebook_baseline_vs_best{suffix}.png",
            metrics_csv: f"paper/fig/qualitative_didz_metrics{suffix}.csv",
        }
        for src, dst in paper_map.items():
            _copy(src, dst)
            print("copied:", dst)


if __name__ == "__main__":
    main()
