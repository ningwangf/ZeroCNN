#!/usr/bin/env python3
import argparse
import csv
import os
import subprocess
import sys
from statistics import mean, median


def run_case(script: str, notebook: str, epochs: int, seed: int, dz: str, outdir: str, case_id: str, align: str):
    env = os.environ.copy()
    env["CASES"] = case_id
    env["SELECTION_ALIGNMENT"] = align
    cmd = [
        "bash",
        script,
        notebook,
        str(epochs),
        str(seed),
        dz,
        outdir,
    ]
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p.returncode, p.stdout, p.stderr


def read_rmse(csv_path: str):
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
    if not rows:
        return None
    return float(rows[0]["phase_rmse_full"])


def summarize(values, catastrophic_threshold):
    vals = [v for v in values if v is not None]
    if not vals:
        return {
            "n_ok": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "catastrophic_rate": None,
        }
    cat = sum(1 for v in vals if v > catastrophic_threshold)
    return {
        "n_ok": len(vals),
        "mean": mean(vals),
        "median": median(vals),
        "min": min(vals),
        "max": max(vals),
        "catastrophic_rate": cat / len(vals),
    }


def main():
    ap = argparse.ArgumentParser(description="Repeat-run problematic points and summarize failure rate.")
    ap.add_argument("--script", default="./run_case10_dz_scan.sh")
    ap.add_argument("--notebook", default="Zero CNN.ipynb")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--outroot", default="comparison/semantic_problem_repeats")
    ap.add_argument("--catastrophic-threshold", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(args.outroot, exist_ok=True)
    points = [
        {
            "name": "dbase_dz1_seed42",
            "case_id": "D-base",
            "seed": 42,
            "dz": "1.0",
            "align": "off",
        },
        {
            "name": "dnorm_dz1_seed50_align",
            "case_id": "D-norm",
            "seed": 50,
            "dz": "1.0",
            "align": "on",
        },
    ]

    report_rows = []
    for pt in points:
        rmses = []
        for i in range(1, args.repeats + 1):
            outdir = os.path.join(args.outroot, f"{pt['name']}_rep{i:02d}")
            code, out, err = run_case(
                script=args.script,
                notebook=args.notebook,
                epochs=args.epochs,
                seed=pt["seed"],
                dz=pt["dz"],
                outdir=outdir,
                case_id=pt["case_id"],
                align=pt["align"],
            )
            log_txt = os.path.join(outdir, "repeat_run.log")
            os.makedirs(outdir, exist_ok=True)
            with open(log_txt, "w", encoding="utf-8") as f:
                f.write("STDOUT\n")
                f.write(out or "")
                f.write("\nSTDERR\n")
                f.write(err or "")
            rmse = None
            if code == 0:
                csv_path = os.path.join(outdir, "all_runs.csv")
                if os.path.exists(csv_path):
                    rmse = read_rmse(csv_path)
            rmses.append(rmse)
            print(f"[{pt['name']}] repeat {i}/{args.repeats}: return={code} rmse={rmse}")

        s = summarize(rmses, args.catastrophic_threshold)
        report_rows.append(
            {
                "point": pt["name"],
                "case_id": pt["case_id"],
                "seed": pt["seed"],
                "dz_scale": pt["dz"],
                "alignment": pt["align"],
                "repeats": args.repeats,
                "n_ok": s["n_ok"],
                "rmse_mean": s["mean"],
                "rmse_median": s["median"],
                "rmse_min": s["min"],
                "rmse_max": s["max"],
                "catastrophic_threshold": args.catastrophic_threshold,
                "catastrophic_rate": s["catastrophic_rate"],
            }
        )

    summary_csv = os.path.join(args.outroot, "repeat_summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "point",
                "case_id",
                "seed",
                "dz_scale",
                "alignment",
                "repeats",
                "n_ok",
                "rmse_mean",
                "rmse_median",
                "rmse_min",
                "rmse_max",
                "catastrophic_threshold",
                "catastrophic_rate",
            ],
        )
        w.writeheader()
        for row in report_rows:
            w.writerow(row)

    print("Done.")
    print("summary:", summary_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
