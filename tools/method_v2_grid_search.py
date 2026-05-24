#!/usr/bin/env python3
import argparse
import csv
import itertools
import os
import subprocess
from datetime import datetime

import pandas as pd


def parse_float_list(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Grid search for V2 method weights/dz scales.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--min-select-epoch", type=int, default=10)
    parser.add_argument("--dz-scales", default="0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3")

    parser.add_argument("--w-data-list", default="1.0")
    parser.add_argument("--w-tv-list", default="3e-5,1e-4,3e-4")
    parser.add_argument("--w-dual-list", default="0.2,0.5,1.0")
    parser.add_argument("--w-norm-list", default="0.0,0.1,0.2,0.4")

    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--base-outdir", default="comparison/method_v2_grid")
    parser.add_argument("--python", default="python")
    args = parser.parse_args()

    w_data_list = parse_float_list(args.w_data_list)
    w_tv_list = parse_float_list(args.w_tv_list)
    w_dual_list = parse_float_list(args.w_dual_list)
    w_norm_list = parse_float_list(args.w_norm_list)

    os.makedirs(args.base_outdir, exist_ok=True)

    configs = list(itertools.product(w_data_list, w_tv_list, w_dual_list, w_norm_list))

    summary_rows = []

    for idx, (w_data, w_tv, w_dual, w_norm) in enumerate(configs, start=1):
        tag = f"cfg_{idx:03d}_wd{w_data:g}_wtv{w_tv:g}_wdu{w_dual:g}_wn{w_norm:g}"
        outdir = os.path.join(args.base_outdir, tag)

        cmd = [
            args.python,
            "tools/method_v2_comparison.py",
            "--notebook",
            "Zero CNN.ipynb",
            "--epochs",
            str(args.epochs),
            "--seeds",
            args.seeds,
            "--min-select-epoch",
            str(args.min_select_epoch),
            "--dz-scales",
            args.dz_scales,
            "--w-data",
            str(w_data),
            "--w-tv",
            str(w_tv),
            "--w-dual",
            str(w_dual),
            "--w-norm",
            str(w_norm),
            "--outdir",
            outdir,
        ]

        print(f"[{idx}/{len(configs)}] Running {tag}")
        subprocess.run(cmd, check=True)

        metrics_csv = os.path.join(outdir, "method_v2_metrics_comparison.csv")
        if not os.path.exists(metrics_csv):
            raise RuntimeError(f"Missing metrics file: {metrics_csv}")

        df = pd.read_csv(metrics_csv)

        def row_of(name):
            r = df[df["method"] == name]
            return None if r.empty else r.iloc[0]

        v2 = row_of("v2_best")
        ob = row_of("original_best_val")
        of = row_of("original_final_epoch")
        tp = row_of("tie_prior")
        if v2 is None or ob is None:
            raise RuntimeError(f"Required rows missing in {metrics_csv}")

        rmse_v2 = float(v2["phase_rmse_test_mean"])
        ssim_v2 = float(v2["phase_ssim_test_mean"])
        phys_v2 = float(v2["physics_rmse_test_mean"])

        rmse_ob = float(ob["phase_rmse_test_mean"])
        ssim_ob = float(ob["phase_ssim_test_mean"])
        phys_ob = float(ob["physics_rmse_test_mean"])

        d_rmse_ob_pct = ((rmse_v2 - rmse_ob) / rmse_ob * 100.0) if rmse_ob != 0 else float("nan")
        d_ssim_ob_pct = ((ssim_v2 - ssim_ob) / ssim_ob * 100.0) if ssim_ob != 0 else float("nan")
        d_phys_ob_pct = ((phys_v2 - phys_ob) / phys_ob * 100.0) if phys_ob != 0 else float("nan")

        score = rmse_v2

        row = {
            "config_id": tag,
            "w_data": w_data,
            "w_tv": w_tv,
            "w_dual": w_dual,
            "w_norm": w_norm,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "min_select_epoch": args.min_select_epoch,
            "dz_scales": args.dz_scales,
            "v2_phase_rmse_test_mean": rmse_v2,
            "v2_phase_ssim_test_mean": ssim_v2,
            "v2_physics_rmse_test_mean": phys_v2,
            "v2_selected_epoch_mean": float(v2["selected_epoch_mean"]),
            "delta_vs_ob_phase_rmse_pct": d_rmse_ob_pct,
            "delta_vs_ob_phase_ssim_pct": d_ssim_ob_pct,
            "delta_vs_ob_physics_rmse_pct": d_phys_ob_pct,
            "score_rank_key": score,
            "outdir": outdir,
        }

        if of is not None:
            row["original_final_phase_rmse_test_mean"] = float(of["phase_rmse_test_mean"])
        if tp is not None:
            row["tie_prior_phase_rmse_test_mean"] = float(tp["phase_rmse_test_mean"])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(by=["score_rank_key", "v2_physics_rmse_test_mean"], ascending=[True, True])
    summary_df.insert(0, "rank", range(1, len(summary_df) + 1))

    summary_csv = os.path.join(args.base_outdir, "v2_grid_summary.csv")
    summary_df.to_csv(summary_csv, index=False, quoting=csv.QUOTE_MINIMAL)

    top_df = summary_df.head(args.top_k)
    top_csv = os.path.join(args.base_outdir, "v2_grid_top_configs.csv")
    top_df.to_csv(top_csv, index=False, quoting=csv.QUOTE_MINIMAL)

    report_md = os.path.join(args.base_outdir, "v2_grid_report.md")
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("# V2 Grid Search Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Search Space\n")
        f.write(f"- epochs: {args.epochs}\n")
        f.write(f"- seeds: {args.seeds}\n")
        f.write(f"- min_select_epoch: {args.min_select_epoch}\n")
        f.write(f"- dz_scales: {args.dz_scales}\n")
        f.write(f"- w_data_list: {args.w_data_list}\n")
        f.write(f"- w_tv_list: {args.w_tv_list}\n")
        f.write(f"- w_dual_list: {args.w_dual_list}\n")
        f.write(f"- w_norm_list: {args.w_norm_list}\n")
        f.write(f"- total_configs: {len(configs)}\n\n")

        f.write("## Ranking Rule\n")
        f.write("- Primary: lowest `v2_phase_rmse_test_mean`\n")
        f.write("- Tie-breaker: lowest `v2_physics_rmse_test_mean`\n\n")

        f.write("## Top Configs\n\n```text\n")
        keep_cols = [
            "rank",
            "config_id",
            "w_data",
            "w_tv",
            "w_dual",
            "w_norm",
            "v2_phase_rmse_test_mean",
            "v2_phase_ssim_test_mean",
            "v2_physics_rmse_test_mean",
            "delta_vs_ob_phase_rmse_pct",
            "delta_vs_ob_phase_ssim_pct",
            "delta_vs_ob_physics_rmse_pct",
            "outdir",
        ]
        f.write(top_df[keep_cols].to_string(index=False))
        f.write("\n```\n\n")

        f.write("## Output Files\n")
        f.write(f"- Full summary: `{summary_csv}`\n")
        f.write(f"- Top configs: `{top_csv}`\n")
        f.write(f"- Report: `{report_md}`\n")

    print("V2 grid search completed.")
    print("Summary:", summary_csv)
    print("Top configs:", top_csv)
    print("Report:", report_md)


if __name__ == "__main__":
    main()
