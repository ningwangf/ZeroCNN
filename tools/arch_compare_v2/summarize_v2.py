#!/usr/bin/env python3
import csv
import glob
import os
from datetime import datetime

ROOT = "comparison/arch_loss_dz_scan_v2"
OUT = os.path.join(ROOT, "v2_summary.md")
OUT_CSV = os.path.join(ROOT, "v2_best_cases.csv")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def collect_best_tables():
    paths = sorted(glob.glob(os.path.join(ROOT, "**", "best_dz_by_case.csv"), recursive=True))
    rows = []
    for p in paths:
        stage = os.path.relpath(os.path.dirname(p), ROOT)
        for r in read_csv(p):
            item = dict(r)
            item["stage"] = stage
            rows.append(item)
    return rows


def main():
    rows = collect_best_tables()
    os.makedirs(ROOT, exist_ok=True)

    if not rows:
        with open(OUT, "w", encoding="utf-8") as f:
            f.write("# V2 Summary\n\nNo V2 outputs found yet.\n")
        print("No V2 output tables found.")
        return

    rows_sorted = sorted(rows, key=lambda r: to_float(r.get("phase_rmse_full_mean", "nan")))

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        w.writeheader()
        w.writerows(rows_sorted)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("# V2 Experiment Summary\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Total best-case rows collected: {len(rows_sorted)}\n\n")
        f.write("## Top 15 rows by phase RMSE\n\n")
        f.write("| Stage | Case | Plane | Arch | Loss | Best dz | RMSE mean | RMSE std | SSIM mean |\n")
        f.write("|---|---|---|---|---|---:|---:|---:|---:|\n")
        for r in rows_sorted[:15]:
            f.write(
                f"| {r.get('stage','')} | {r.get('case_id','')} | {r.get('plane','')} | {r.get('arch','')} | {r.get('loss','')} "
                f"| {to_float(r.get('dz_scale','nan')):.5f} | {to_float(r.get('phase_rmse_full_mean','nan')):.5f} "
                f"| {to_float(r.get('phase_rmse_full_std','nan')):.5f} | {to_float(r.get('phase_ssim_full_mean','nan')):.5f} |\n"
            )

    print("Wrote:", OUT)
    print("Wrote:", OUT_CSV)


if __name__ == "__main__":
    main()
