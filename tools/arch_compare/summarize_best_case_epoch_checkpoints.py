#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def _parse_checkpoints(s: str) -> List[int]:
    vals = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    if not vals:
        raise ValueError("No checkpoints provided.")
    return sorted(set(vals))


def _init_tag(v: float) -> str:
    return f"{float(v):.4f}".replace("-", "m").replace(".", "p")


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _snapshot_row(hist: pd.DataFrame, epoch: int) -> pd.Series:
    # If exact epoch is missing (unexpected), use last available <= epoch.
    cur = hist[hist["epoch"] <= int(epoch)]
    if cur.empty:
        return pd.Series(dtype=float)
    return cur.iloc[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize best-case long-run checkpoint behavior across seeds/inits.")
    ap.add_argument("--all-runs", required=True, help="Path to all_runs.csv from one best-case long run.")
    ap.add_argument("--histories", required=True, help="Path to histories directory.")
    ap.add_argument("--checkpoints", default="200,400,600,800")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    all_runs = _safe_read_csv(Path(args.all_runs))
    hist_dir = Path(args.histories)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    checkpoints = _parse_checkpoints(args.checkpoints)

    required = {"case_id", "seed", "dz_scale_init"}
    missing = required - set(all_runs.columns)
    if missing:
        raise RuntimeError(f"all_runs.csv missing required columns: {sorted(missing)}")

    rows = []
    for _, r in all_runs.iterrows():
        case_id = str(r["case_id"])
        seed = int(r["seed"])
        init = float(r["dz_scale_init"])
        hist_path = hist_dir / f"{case_id}_seed{seed}_init{_init_tag(init)}_history.csv"
        hist = _safe_read_csv(hist_path)
        if hist.empty:
            continue
        for ep in checkpoints:
            snap = _snapshot_row(hist, ep)
            if snap.empty:
                continue
            rows.append(
                {
                    "case_id": case_id,
                    "seed": seed,
                    "dz_scale_init": init,
                    "checkpoint_epoch": int(ep),
                    "epoch_used": int(snap["epoch"]),
                    "phase_rmse_epoch": float(snap["phase_rmse_epoch"]),
                    "l_data": float(snap["l_data"]),
                    "dz_scale": float(snap["dz_scale"]),
                    "train_total": float(snap["train_total"]),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No checkpoint rows collected. Check histories path and file naming.")

    df = df.sort_values(["checkpoint_epoch", "seed", "dz_scale_init"]).reset_index(drop=True)
    df.to_csv(outdir / "checkpoint_runs.csv", index=False)

    overall = (
        df.groupby("checkpoint_epoch", as_index=False)
        .agg(
            n=("phase_rmse_epoch", "count"),
            phase_rmse_mean=("phase_rmse_epoch", "mean"),
            phase_rmse_std=("phase_rmse_epoch", "std"),
            phase_rmse_median=("phase_rmse_epoch", "median"),
            phase_rmse_best=("phase_rmse_epoch", "min"),
            l_data_mean=("l_data", "mean"),
            l_data_std=("l_data", "std"),
            dz_scale_mean=("dz_scale", "mean"),
            dz_scale_std=("dz_scale", "std"),
        )
        .sort_values("checkpoint_epoch")
    )
    overall.to_csv(outdir / "checkpoint_overall_summary.csv", index=False)

    by_init = (
        df.groupby(["checkpoint_epoch", "dz_scale_init"], as_index=False)
        .agg(
            n=("phase_rmse_epoch", "count"),
            phase_rmse_mean=("phase_rmse_epoch", "mean"),
            phase_rmse_std=("phase_rmse_epoch", "std"),
            phase_rmse_best=("phase_rmse_epoch", "min"),
            l_data_mean=("l_data", "mean"),
            dz_scale_mean=("dz_scale", "mean"),
            dz_scale_std=("dz_scale", "std"),
        )
        .sort_values(["checkpoint_epoch", "dz_scale_init"])
    )
    by_init.to_csv(outdir / "checkpoint_by_init_summary.csv", index=False)

    # Sensitivity diagnostics:
    # 1) seed-sensitivity at each checkpoint/init = std across seeds.
    seed_sens = (
        df.groupby(["checkpoint_epoch", "dz_scale_init"], as_index=False)["phase_rmse_epoch"]
        .std()
        .rename(columns={"phase_rmse_epoch": "seed_std_rmse"})
    )
    seed_sens_agg = (
        seed_sens.groupby("checkpoint_epoch", as_index=False)
        .agg(
            seed_std_rmse_mean=("seed_std_rmse", "mean"),
            seed_std_rmse_max=("seed_std_rmse", "max"),
        )
        .sort_values("checkpoint_epoch")
    )
    seed_sens_agg.to_csv(outdir / "checkpoint_seed_sensitivity.csv", index=False)

    # 2) init-sensitivity at each checkpoint/seed = std across init scales.
    init_sens = (
        df.groupby(["checkpoint_epoch", "seed"], as_index=False)["phase_rmse_epoch"]
        .std()
        .rename(columns={"phase_rmse_epoch": "init_std_rmse"})
    )
    init_sens_agg = (
        init_sens.groupby("checkpoint_epoch", as_index=False)
        .agg(
            init_std_rmse_mean=("init_std_rmse", "mean"),
            init_std_rmse_max=("init_std_rmse", "max"),
        )
        .sort_values("checkpoint_epoch")
    )
    init_sens_agg.to_csv(outdir / "checkpoint_init_sensitivity.csv", index=False)

    merged = overall.merge(seed_sens_agg, on="checkpoint_epoch", how="left").merge(
        init_sens_agg, on="checkpoint_epoch", how="left"
    )
    merged.to_csv(outdir / "checkpoint_sensitivity_overview.csv", index=False)

    # Simple trend report
    def _pct(a: float, b: float) -> float:
        if not np.isfinite(a) or abs(a) < 1e-12:
            return np.nan
        return 100.0 * (a - b) / a

    e0 = int(min(checkpoints))
    e1 = int(max(checkpoints))
    m0 = merged[merged["checkpoint_epoch"] == e0].iloc[0]
    m1 = merged[merged["checkpoint_epoch"] == e1].iloc[0]
    rmse_drop = _pct(float(m0["phase_rmse_mean"]), float(m1["phase_rmse_mean"]))
    seed_drop = _pct(float(m0["seed_std_rmse_mean"]), float(m1["seed_std_rmse_mean"]))
    init_drop = _pct(float(m0["init_std_rmse_mean"]), float(m1["init_std_rmse_mean"]))

    with open(outdir / "checkpoint_report.md", "w", encoding="utf-8") as f:
        f.write("# Best-Case Checkpoint Sensitivity Report\n\n")
        f.write(f"- checkpoints: `{','.join(str(x) for x in checkpoints)}`\n")
        f.write(f"- runs analyzed: `{len(df)}` snapshots (`{df[['seed','dz_scale_init']].drop_duplicates().shape[0]}` runs)\n\n")
        f.write("## Main Trend (first vs last checkpoint)\n\n")
        f.write(f"- phase RMSE mean reduction: `{rmse_drop:.2f}%`\n")
        f.write(f"- seed-sensitivity reduction (mean std across inits): `{seed_drop:.2f}%`\n")
        f.write(f"- init-sensitivity reduction (mean std across seeds): `{init_drop:.2f}%`\n\n")
        f.write("## Files\n\n")
        f.write("- `checkpoint_runs.csv`\n")
        f.write("- `checkpoint_overall_summary.csv`\n")
        f.write("- `checkpoint_by_init_summary.csv`\n")
        f.write("- `checkpoint_seed_sensitivity.csv`\n")
        f.write("- `checkpoint_init_sensitivity.csv`\n")
        f.write("- `checkpoint_sensitivity_overview.csv`\n")

    print("wrote:", outdir / "checkpoint_runs.csv")
    print("wrote:", outdir / "checkpoint_overall_summary.csv")
    print("wrote:", outdir / "checkpoint_by_init_summary.csv")
    print("wrote:", outdir / "checkpoint_seed_sensitivity.csv")
    print("wrote:", outdir / "checkpoint_init_sensitivity.csv")
    print("wrote:", outdir / "checkpoint_sensitivity_overview.csv")
    print("wrote:", outdir / "checkpoint_report.md")


if __name__ == "__main__":
    main()

