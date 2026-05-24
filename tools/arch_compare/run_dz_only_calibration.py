#!/usr/bin/env python3
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.arch_compare.run_arch_loss_dz_scan import load_notebook_runtime


def _to_real(x):
    x = np.array(x)
    if np.iscomplexobj(x):
        x = np.real(x)
    return x.astype(np.float32)


def parse_csv_floats(s: str):
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def _phase_sources(ns, mode: str):
    mode = str(mode).lower()
    out = {}
    if mode in {"tie", "both"}:
        out["tie"] = _to_real(tf.squeeze(ns["inputCNN"], axis=[0, -1]).numpy())
    if mode in {"gt", "both"}:
        out["gt"] = _to_real(np.array(ns["true_phase"]))
    if not out:
        raise ValueError(f"Unsupported phase-source mode: {mode}")
    return out


def _forward(ns, phase: np.ndarray, dz_abs: float, minus: bool = False):
    if minus:
        ns["Class2"].Z = -float(dz_abs)
        y = getattr(ns["Class2"], ns["Phys_model_type"])(tf.convert_to_tensor(phase, dtype=tf.float32), ns["amp"], NA=ns["NA"])
    else:
        ns["Class"].Z = float(dz_abs)
        y = getattr(ns["Class"], ns["Phys_model_type"])(tf.convert_to_tensor(phase, dtype=tf.float32), ns["amp"], NA=ns["NA"])
    return _to_real(y)


def _obj(ns, phase: np.ndarray, dz_scale: float, dz_prior_abs: float, objective: str):
    dz_abs = float(dz_prior_abs) * float(dz_scale)
    sim_p = _forward(ns, phase, dz_abs, minus=False)
    up = _to_real(ns["up"])
    lp = float(np.mean((sim_p - up) ** 2))
    if objective == "ldata_plus":
        return lp, lp, np.nan
    und = ns.get("_und_arr")
    if und is None:
        return lp, lp, np.nan
    sim_m = _forward(ns, phase, dz_abs, minus=True)
    und = _to_real(und)
    lm = float(np.mean((sim_m - und) ** 2))
    return lp + lm, lp, lm


def calibrate_one(
    ns,
    phase: np.ndarray,
    source: str,
    init_scale: float,
    dz_prior_abs: float,
    objective: str,
    dz_min_scale: float,
    dz_max_scale: float,
    iters: int,
    lr: float,
    fd_eps: float,
    tol: float,
):
    s = float(np.clip(init_scale, dz_min_scale, dz_max_scale))
    best_s = float(s)
    best_obj, _, _ = _obj(ns, phase, s, dz_prior_abs, objective)
    hist = []
    t0 = time.perf_counter()

    for i in range(int(iters)):
        f0, lp0, lm0 = _obj(ns, phase, s, dz_prior_abs, objective)
        sp = float(np.clip(s + fd_eps, dz_min_scale, dz_max_scale))
        sm = float(np.clip(s - fd_eps, dz_min_scale, dz_max_scale))
        fp, _, _ = _obj(ns, phase, sp, dz_prior_abs, objective)
        fm, _, _ = _obj(ns, phase, sm, dz_prior_abs, objective)
        g = (fp - fm) / max(1e-12, (sp - sm))

        step = float(lr)
        accepted = 0
        s_new = s
        f_new = f0
        while step > 1e-9:
            cand = float(np.clip(s - step * g, dz_min_scale, dz_max_scale))
            fc, _, _ = _obj(ns, phase, cand, dz_prior_abs, objective)
            if fc <= f0:
                s_new = cand
                f_new = fc
                accepted = 1
                break
            step *= 0.5

        s = float(s_new)
        if f_new < best_obj:
            best_obj = float(f_new)
            best_s = float(s)

        hist.append(
            {
                "iter": i + 1,
                "obj": float(f0),
                "l_plus": float(lp0),
                "l_minus": float(lm0),
                "dz_scale": float(s),
                "grad_fd": float(g),
                "accepted": int(accepted),
                "step": float(step),
                "obj_fd_plus": float(fp),
                "obj_fd_minus": float(fm),
            }
        )

        if abs(fp - fm) < tol:
            break

    final_obj, final_lp, final_lm = _obj(ns, phase, s, dz_prior_abs, objective)
    row = {
        "phase_source": source,
        "init_scale": float(init_scale),
        "final_scale": float(s),
        "best_scale": float(best_s),
        "final_obj": float(final_obj),
        "best_obj": float(best_obj),
        "final_l_plus": float(final_lp),
        "final_l_minus": float(final_lm),
        "iters_done": int(len(hist)),
        "time_sec": float(time.perf_counter() - t0),
    }
    return row, pd.DataFrame(hist)


def main():
    ap = argparse.ArgumentParser(description="dz-only calibration with fixed phase source(s).")
    ap.add_argument("--notebook", default="Zero CNN.ipynb")
    ap.add_argument("--outdir", default="comparison/dz_only_calibration")
    ap.add_argument("--phase-source", choices=["tie", "gt", "both"], default="both")
    ap.add_argument("--objective", choices=["ldata_plus", "ldata_dual"], default="ldata_dual")
    ap.add_argument("--dz-prior-abs", type=float, default=None)
    ap.add_argument("--dz-init-scales", default="0.3,0.7,1.0,1.3,1.7")
    ap.add_argument("--dz-min-scale", type=float, default=0.2)
    ap.add_argument("--dz-max-scale", type=float, default=1.8)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--fd-eps", type=float, default=1e-3)
    ap.add_argument("--tol", type=float, default=1e-10)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    histdir = outdir / "histories"
    histdir.mkdir(parents=True, exist_ok=True)

    ns = load_notebook_runtime(args.notebook)
    dz_prior_abs = float(args.dz_prior_abs) if args.dz_prior_abs is not None else float(ns["dz"])
    init_scales = parse_csv_floats(args.dz_init_scales)
    psrc = _phase_sources(ns, args.phase_source)

    rows = []
    total = len(psrc) * len(init_scales)
    done = 0
    for src_name, phase in psrc.items():
        for s0 in init_scales:
            row, h = calibrate_one(
                ns=ns,
                phase=phase,
                source=src_name,
                init_scale=float(s0),
                dz_prior_abs=float(dz_prior_abs),
                objective=str(args.objective),
                dz_min_scale=float(args.dz_min_scale),
                dz_max_scale=float(args.dz_max_scale),
                iters=int(args.iters),
                lr=float(args.lr),
                fd_eps=float(args.fd_eps),
                tol=float(args.tol),
            )
            rows.append(row)
            h.to_csv(histdir / f"{src_name}_init{str(s0).replace('.', 'p')}.csv", index=False)
            done += 1
            print(f"[{done}/{total}] source={src_name} init={s0:.4f} final={row['final_scale']:.5f} best={row['best_scale']:.5f} obj={row['final_obj']:.6g}")

    df = pd.DataFrame(rows).sort_values(["phase_source", "init_scale"]).reset_index(drop=True)
    all_csv = outdir / "all_runs.csv"
    df.to_csv(all_csv, index=False)

    summary = (
        df.groupby("phase_source", as_index=False)
        .agg(
            n=("init_scale", "count"),
            final_scale_mean=("final_scale", "mean"),
            final_scale_std=("final_scale", "std"),
            final_scale_min=("final_scale", "min"),
            final_scale_max=("final_scale", "max"),
            final_obj_mean=("final_obj", "mean"),
            best_obj_mean=("best_obj", "mean"),
        )
    )
    sum_csv = outdir / "summary.csv"
    summary.to_csv(sum_csv, index=False)

    md = outdir / "report.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write("# dz-only calibration report\n\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        f.write(f"- phase_source: `{args.phase_source}`\n")
        f.write(f"- objective: `{args.objective}`\n")
        f.write(f"- dz_prior_abs: `{dz_prior_abs}`\n")
        f.write(f"- init_scales: `{args.dz_init_scales}`\n")
        f.write(f"- dz_range: `[{args.dz_min_scale}, {args.dz_max_scale}]`\n")
        f.write(f"- iters: `{args.iters}`\n")
        f.write(f"- lr: `{args.lr}`\n")
        f.write(f"- fd_eps: `{args.fd_eps}`\n")
        f.write("\n## Outputs\n\n")
        f.write(f"- all runs: `{all_csv}`\n")
        f.write(f"- summary: `{sum_csv}`\n")
        f.write(f"- histories: `{histdir}`\n")

    print("wrote:", all_csv)
    print("wrote:", sum_csv)
    print("wrote:", md)


if __name__ == "__main__":
    main()

