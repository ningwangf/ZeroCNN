#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


def _read_xy(path: Path, x_metric: str, y_metric: str):
    xs, ys = [], []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                x = float(row[x_metric])
                y = float(row[y_metric])
            except Exception:
                continue
            if math.isfinite(x) and math.isfinite(y):
                xs.append(x)
                ys.append(y)
    return xs, ys


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return float("nan")
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / ((vx * vy) ** 0.5)


def _ranks(vals):
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def _spearman(xs, ys):
    return _pearson(_ranks(xs), _ranks(ys))


def _fit_line(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx <= 0:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    m = cov / vx
    b = my - m * mx
    return m, b


def _draw(ax, xs, ys, title, x_label: str, y_label: str):
    p = _pearson(xs, ys)
    s = _spearman(xs, ys)
    ax.scatter(xs, ys, s=12, alpha=0.45, edgecolors="none")
    fit = _fit_line(xs, ys)
    if fit is not None:
        m, b = fit
        x0, x1 = min(xs), max(xs)
        ax.plot([x0, x1], [m * x0 + b, m * x1 + b], linewidth=1.5)
    ax.set_title(f"{title}\\nPearson={p:.3f}, Spearman={s:.3f}, n={len(xs)}")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.25)


def main():
    ap = argparse.ArgumentParser(description="Plot selected metric pairs (non-GS/GS side-by-side).")
    ap.add_argument("--non-gs", required=True)
    ap.add_argument("--gs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--x-metric", default="physics_rmse_full")
    ap.add_argument("--y-metric", default="phase_rmse_full")
    ap.add_argument("--x-label", default="")
    ap.add_argument("--y-label", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--copy-to-paper", action="store_true")
    ap.add_argument("--paper-fig", default="paper/fig/duallearn_physics_phase_scatter.png")
    args = ap.parse_args()

    non_x, non_y = _read_xy(Path(args.non_gs), args.x_metric, args.y_metric)
    gs_x, gs_y = _read_xy(Path(args.gs), args.x_metric, args.y_metric)
    if not non_x or not gs_x:
        raise RuntimeError("No valid data points found in one or both CSV files.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    x_label = args.x_label.strip() if args.x_label.strip() else args.x_metric
    y_label = args.y_label.strip() if args.y_label.strip() else args.y_metric
    title = args.title.strip() if args.title.strip() else f"{args.x_metric} vs {args.y_metric}"

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    _draw(ax[0], non_x, non_y, "Non-GS", x_label, y_label)
    _draw(ax[1], gs_x, gs_y, "GS", x_label, y_label)
    fig.suptitle(title)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("wrote:", out)

    if args.copy_to_paper:
        dst = Path(args.paper_fig)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(out.read_bytes())
        print("copied:", dst)


if __name__ == "__main__":
    main()
