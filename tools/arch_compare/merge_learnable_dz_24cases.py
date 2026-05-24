#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Merge learnable-dz 24-case shard outputs.")
    ap.add_argument("--indir", default="comparison/learnable_dz_24cases_parallel")
    ap.add_argument("--outdir", default="comparison/learnable_dz_24cases")
    ap.add_argument(
        "--expected-shards",
        type=int,
        default=None,
        help="If set, require shard_0..shard_{N-1}/all_runs.csv to exist before merging.",
    )
    ap.add_argument(
        "--strict-shards",
        type=int,
        default=1,
        help="1: fail on missing expected shards; 0: allow partial merge.",
    )
    args = ap.parse_args()

    indir = Path(args.indir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    parts = sorted(indir.glob("shard_*/all_runs.csv"))
    if not parts:
        raise FileNotFoundError(f"No shard all_runs.csv found under {indir}")

    # Optional guard: ensure a complete shard set is present.
    if args.expected_shards is not None and args.expected_shards > 0:
        missing = []
        for sid in range(args.expected_shards):
            p = indir / f"shard_{sid}" / "all_runs.csv"
            if not p.exists():
                missing.append(str(p))
        if missing and int(args.strict_shards) == 1:
            raise FileNotFoundError(
                "Missing expected shard outputs; refusing partial merge.\n"
                + "\n".join(missing)
            )

    dfs = [pd.read_csv(p) for p in parts if p.exists()]
    df = pd.concat(dfs, ignore_index=True)
    dedup_keys = ["case_id", "seed"]
    if "dz_scale_init" in df.columns:
        dedup_keys.append("dz_scale_init")
    df = df.drop_duplicates(subset=dedup_keys, keep="last")
    sort_keys = ["case_id", "seed"] + (["dz_scale_init"] if "dz_scale_init" in df.columns else [])
    df = df.sort_values(sort_keys).reset_index(drop=True)

    summary = (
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
        .sort_values("phase_rmse_mean")
        .reset_index(drop=True)
    )
    if "dz_scale_init" in df.columns:
        summary_init = (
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
            .sort_values(["case_id", "dz_scale_init"])
            .reset_index(drop=True)
        )
    else:
        summary_init = pd.DataFrame()

    all_csv = outdir / "all_runs.csv"
    sum_csv = outdir / "summary_by_case.csv"
    rank_csv = outdir / "summary_ranked.csv"
    sum_init_csv = outdir / "summary_by_case_init.csv"
    sum_init_rank_csv = outdir / "summary_by_case_init_ranked.csv"
    df.to_csv(all_csv, index=False)
    summary.to_csv(sum_csv, index=False)
    summary.to_csv(rank_csv, index=False)
    if not summary_init.empty:
        summary_init.to_csv(sum_init_csv, index=False)
        summary_init.sort_values("phase_rmse_mean").reset_index(drop=True).to_csv(sum_init_rank_csv, index=False)

    # Optional convergence outputs (present in newer shard runs).
    conv_parts = sorted(indir.glob("shard_*/dz_convergence_by_run.csv"))
    conv_csv = outdir / "dz_convergence_by_run.csv"
    conv_summary_csv = outdir / "dz_convergence_summary_by_case.csv"
    conv_written = False
    if conv_parts:
        cdfs = [pd.read_csv(p) for p in conv_parts if p.exists()]
        if cdfs:
            cdf = pd.concat(cdfs, ignore_index=True)
            ckeys = ["case_id", "seed"] + (["dz_scale_init"] if "dz_scale_init" in cdf.columns else [])
            cdf = cdf.drop_duplicates(subset=ckeys, keep="last")
            csort = ["case_id", "seed"] + (["dz_scale_init"] if "dz_scale_init" in cdf.columns else [])
            cdf = cdf.sort_values(csort).reset_index(drop=True)
            cdf.to_csv(conv_csv, index=False)

            if not cdf.empty:
                csum = (
                    cdf.groupby("case_id", as_index=False)
                    .agg(
                        n=("seed", "count"),
                        converged_count=("converged_to_target", "sum"),
                        converged_rate=("converged_to_target", "mean"),
                        final_abs_err_mean=("final_abs_err_to_target", "mean"),
                        first_hit_epoch_mean=("first_hit_epoch", "mean"),
                        stable_in_tail_rate=("stable_in_tail", "mean"),
                    )
                    .sort_values("case_id")
                    .reset_index(drop=True)
                )
                csum.to_csv(conv_summary_csv, index=False)
                conv_written = True

    with open(outdir / "merge_report.md", "w", encoding="utf-8") as f:
        f.write("# Merge Learnable-dz 24-case shards\n\n")
        f.write(f"- source shard root: `{indir}`\n")
        f.write(f"- shard files merged: `{len(parts)}`\n")
        if args.expected_shards is not None:
            f.write(f"- expected shard count: `{args.expected_shards}`\n")
            f.write(f"- strict shard check: `{int(args.strict_shards)}`\n")
        f.write(f"- total runs: `{len(df)}`\n")
        f.write(f"- cases covered: `{df['case_id'].nunique()}`\n")
        f.write("\n## Outputs\n\n")
        f.write(f"- all runs: `{all_csv}`\n")
        f.write(f"- summary by case: `{sum_csv}`\n")
        f.write(f"- ranked summary: `{rank_csv}`\n")
        if not summary_init.empty:
            f.write(f"- summary by case/init: `{sum_init_csv}`\n")
            f.write(f"- ranked summary by case/init: `{sum_init_rank_csv}`\n")
        if conv_parts:
            f.write(f"- dz convergence by run: `{conv_csv}`\n")
            if conv_written:
                f.write(f"- dz convergence summary by case: `{conv_summary_csv}`\n")
            else:
                f.write("- dz convergence summary by case: `not written (empty convergence inputs)`\n")
        else:
            f.write("- dz convergence by run: `not found in shard outputs`\n")

    print("wrote:", all_csv)
    print("wrote:", sum_csv)
    print("wrote:", rank_csv)
    if not summary_init.empty:
        print("wrote:", sum_init_csv)
        print("wrote:", sum_init_rank_csv)
    if conv_parts:
        print("wrote:", conv_csv)
        if conv_written:
            print("wrote:", conv_summary_csv)


if __name__ == "__main__":
    main()
