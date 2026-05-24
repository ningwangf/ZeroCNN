#!/usr/bin/env python3
import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime


def parse_csv_floats(text: str):
    out = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        out.append(float(p))
    if not out:
        raise ValueError("Expected at least one float value.")
    return out


def parse_transformer_grid(text: str):
    configs = []
    for item in text.split(";"):
        it = item.strip()
        if not it:
            continue
        parts = [x.strip() for x in it.split(",") if x.strip()]
        if len(parts) != 5:
            raise ValueError(
                "Each transformer config must be 'embed,heads,ff,depth,patch'. "
                f"Bad entry: {it}"
            )
        embed, heads, ff, depth, patch = [int(x) for x in parts]
        label = f"te{embed}_th{heads}_tf{ff}_td{depth}_tp{patch}"
        configs.append(
            {
                "embed": embed,
                "heads": heads,
                "ff": ff,
                "depth": depth,
                "patch": patch,
                "label": label,
            }
        )
    if not configs:
        raise ValueError("Expected at least one transformer config.")
    return configs


def read_summary(path: str):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def f5(v):
    try:
        return f"{float(v):.5f}"
    except Exception:
        return str(v)


def main():
    p = argparse.ArgumentParser(description="Architecture tuning grid runner (inverse-consistency + transformer configs).")
    p.add_argument("--notebook", default="Zero CNN.ipynb")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--outdir", default="comparison/arch_tune")
    p.add_argument("--inverse-lambdas", default="0.02,0.03,0.04,0.05,0.06")
    p.add_argument(
        "--transformer-grid",
        default="32,4,64,2,32;32,4,64,3,16;64,4,128,3,16",
        help="Semicolon-separated configs. Each: embed,heads,ff,depth,patch",
    )
    p.add_argument("--ldata-early-exit", choices=["off", "on"], default="off")
    p.add_argument("--ldata-target-mode", choices=["absolute", "relative"], default="relative")
    p.add_argument("--ldata-target-value", type=float, default=0.9)
    p.add_argument("--ldata-target-eps", type=float, default=1e-6)
    p.add_argument("--ldata-target-k", type=int, default=3)
    p.add_argument("--reset-progress", choices=["off", "on"], default="on")
    p.add_argument("--skip-existing", choices=["off", "on"], default="on")
    p.add_argument("--python-bin", default=sys.executable)
    args = p.parse_args()

    lambdas = parse_csv_floats(args.inverse_lambdas)
    trans_cfgs = parse_transformer_grid(args.transformer_grid)

    os.makedirs(args.outdir, exist_ok=True)
    compare_py = os.path.join("tools", "arch_compare", "compare_three_models.py")

    inv_list = ",".join(f"{x:g}" for x in lambdas)
    run_logs = []

    for cfg in trans_cfgs:
        run_label = cfg["label"]
        run_dir = os.path.join(args.outdir, run_label)
        summary_csv = os.path.join(run_dir, "arch_compare_summary.csv")
        report_md = os.path.join(run_dir, "arch_compare_report.md")

        if args.skip_existing == "on" and os.path.exists(summary_csv):
            print(f"[skip] {run_label} (existing summary)")
            run_logs.append({"run_label": run_label, "status": "skipped", "run_dir": run_dir})
            continue

        os.makedirs(run_dir, exist_ok=True)
        cmd = [
            args.python_bin,
            compare_py,
            "--notebook",
            args.notebook,
            "--epochs",
            str(args.epochs),
            "--seeds",
            args.seeds,
            "--lambda-inv",
            f"{lambdas[0]:g}",
            "--lambda-inv-list",
            inv_list,
            "--t-embed",
            str(cfg["embed"]),
            "--t-heads",
            str(cfg["heads"]),
            "--t-ff",
            str(cfg["ff"]),
            "--t-depth",
            str(cfg["depth"]),
            "--t-patch",
            str(cfg["patch"]),
            "--ldata-early-exit",
            args.ldata_early_exit,
            "--ldata-target-mode",
            args.ldata_target_mode,
            "--ldata-target-value",
            str(args.ldata_target_value),
            "--ldata-target-eps",
            str(args.ldata_target_eps),
            "--ldata-target-k",
            str(args.ldata_target_k),
            "--reset-progress",
            args.reset_progress,
            "--outdir",
            run_dir,
        ]

        print("\n==> RUN", run_label)
        print(" ", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
            status = "ok"
        except subprocess.CalledProcessError as e:
            status = f"failed({e.returncode})"

        run_logs.append(
            {
                "run_label": run_label,
                "status": status,
                "run_dir": run_dir,
                "summary_csv": summary_csv,
                "report_md": report_md,
            }
        )

    all_rows = []
    for rl in run_logs:
        if rl.get("status") not in {"ok", "skipped"}:
            continue
        summary_csv = rl.get("summary_csv") or os.path.join(rl["run_dir"], "arch_compare_summary.csv")
        rows = read_summary(summary_csv)
        for r in rows:
            row = dict(r)
            row["run_label"] = rl["run_label"]
            row["run_dir"] = rl["run_dir"]
            all_rows.append(row)

    # Rank globally by phase RMSE mean.
    def rmse_key(r):
        try:
            return float(r.get("phase_rmse_full_mean", "inf"))
        except Exception:
            return float("inf")

    all_rows_sorted = sorted(all_rows, key=rmse_key)
    for i, r in enumerate(all_rows_sorted, 1):
        r["global_rank_phase_rmse"] = i

    master_csv = os.path.join(args.outdir, "arch_tune_all_models.csv")
    if all_rows_sorted:
        fieldnames = list(all_rows_sorted[0].keys())
        write_csv(master_csv, all_rows_sorted, fieldnames)
    else:
        with open(master_csv, "w", encoding="utf-8") as f:
            f.write("")

    # Best rows by family.
    families = {
        "baseline": lambda m: m == "baseline_unet",
        "inverse": lambda m: m.startswith("inverse_consistency_unet"),
        "transformer": lambda m: m == "transformer_unet",
    }
    best_by_family = {}
    for fam, pred in families.items():
        cand = [r for r in all_rows_sorted if pred(r.get("model", ""))]
        if cand:
            best_by_family[fam] = cand[0]

    best_csv = os.path.join(args.outdir, "arch_tune_best_by_family.csv")
    best_rows = []
    for fam in ["baseline", "inverse", "transformer"]:
        if fam in best_by_family:
            b = dict(best_by_family[fam])
            b["family"] = fam
            best_rows.append(b)
    if best_rows:
        fieldnames = ["family"] + [k for k in best_rows[0].keys() if k != "family"]
        write_csv(best_csv, best_rows, fieldnames)
    else:
        with open(best_csv, "w", encoding="utf-8") as f:
            f.write("")

    md = os.path.join(args.outdir, "arch_tune_report.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Architecture Tuning Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Setup\n")
        f.write(f"- notebook: `{args.notebook}`\n")
        f.write(f"- epochs: `{args.epochs}`\n")
        f.write(f"- seeds: `{args.seeds}`\n")
        f.write(f"- inverse_lambdas: `{args.inverse_lambdas}`\n")
        f.write(f"- transformer_grid: `{args.transformer_grid}`\n")
        f.write(f"- l_data_early_exit: `{args.ldata_early_exit}`\n")
        f.write(
            f"- l_data_target_mode/value/eps/k: `{args.ldata_target_mode}/{args.ldata_target_value}/{args.ldata_target_eps}/{args.ldata_target_k}`\n\n"
        )

        f.write("## Run Status\n\n```text\n")
        for rl in run_logs:
            f.write(f"{rl.get('run_label')}  {rl.get('status')}  {rl.get('run_dir')}\n")
        f.write("```\n\n")

        if all_rows_sorted:
            f.write("## Top 20 (Global Rank by phase_rmse_full_mean)\n\n")
            cols = [
                "global_rank_phase_rmse",
                "run_label",
                "model",
                "n",
                "phase_rmse_full_mean",
                "phase_rmse_full_std",
                "phase_ssim_full_mean",
                "physics_rmse_full_mean",
                "time_sec_total_mean",
            ]
            f.write("```text\n")
            header = " | ".join(cols)
            f.write(header + "\n")
            f.write("-" * len(header) + "\n")
            for r in all_rows_sorted[:20]:
                vals = [
                    str(r.get("global_rank_phase_rmse", "")),
                    str(r.get("run_label", "")),
                    str(r.get("model", "")),
                    str(r.get("n", "")),
                    f5(r.get("phase_rmse_full_mean", "")),
                    f5(r.get("phase_rmse_full_std", "")),
                    f5(r.get("phase_ssim_full_mean", "")),
                    f5(r.get("physics_rmse_full_mean", "")),
                    f5(r.get("time_sec_total_mean", "")),
                ]
                f.write(" | ".join(vals) + "\n")
            f.write("```\n\n")

        if best_rows:
            f.write("## Best By Family\n\n```text\n")
            f.write("family | run_label | model | rmse | ssim | time_sec\n")
            f.write("----------------------------------------------------\n")
            for b in best_rows:
                f.write(
                    f"{b.get('family')} | {b.get('run_label')} | {b.get('model')} | "
                    f"{f5(b.get('phase_rmse_full_mean'))} | {f5(b.get('phase_ssim_full_mean'))} | {f5(b.get('time_sec_total_mean'))}\n"
                )
            f.write("```\n\n")

        f.write("## Outputs\n")
        f.write(f"- all models: `{master_csv}`\n")
        f.write(f"- best by family: `{best_csv}`\n")
        f.write(f"- report: `{md}`\n")

    print("\nCompleted architecture tuning grid.")
    print("all models:", master_csv)
    print("best by family:", best_csv)
    print("report:", md)


if __name__ == "__main__":
    main()
