#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def _read_rows(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _f(row, key):
    try:
        return float(row.get(key, ""))
    except Exception:
        return float("nan")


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
    return cov / math.sqrt(vx * vy)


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


def _median(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return float("nan")
    if n % 2 == 1:
        return v[n // 2]
    return 0.5 * (v[n // 2 - 1] + v[n // 2])


def _q(vals, q):
    v = sorted(vals)
    if not v:
        return float("nan")
    pos = (len(v) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return v[lo]
    return v[lo] * (hi - pos) + v[hi] * (pos - lo)


def _analyze(rows):
    pairs = []
    for r in rows:
        x = _f(r, "best_l_data")
        y = _f(r, "phase_rmse_full")
        if math.isfinite(x) and math.isfinite(y):
            pairs.append((x, y, r))

    xs = [x for x, _, _ in pairs]
    ys = [y for _, y, _ in pairs]
    pearson = _pearson(xs, ys)
    spearman = _spearman(xs, ys)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["case_id"], r["seed"])].append(r)

    match = 0
    regrets = []
    for _, arr in grouped.items():
        pick = min(arr, key=lambda rr: _f(rr, "best_l_data"))
        oracle = min(arr, key=lambda rr: _f(rr, "phase_rmse_full"))
        rp = _f(pick, "phase_rmse_full")
        ro = _f(oracle, "phase_rmse_full")
        regrets.append(rp - ro)
        if abs(rp - ro) < 1e-12:
            match += 1

    n_groups = len(grouped)
    match_rate = float(match) / float(n_groups) if n_groups else float("nan")
    return {
        "n_runs": len(pairs),
        "pearson": pearson,
        "spearman": spearman,
        "n_groups_case_seed": n_groups,
        "match_count": match,
        "match_rate": match_rate,
        "regret_mean": sum(regrets) / len(regrets) if regrets else float("nan"),
        "regret_median": _median(regrets),
        "regret_q90": _q(regrets, 0.9),
        "regret_max": max(regrets) if regrets else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description="Analyze intensity-loss vs phase-RMSE selection alignment.")
    ap.add_argument("--non-gs", required=True, help="Path to non-GS all_runs.csv")
    ap.add_argument("--gs", required=True, help="Path to GS all_runs.csv")
    ap.add_argument("--out", default="comparison/learnable_dz_selection_alignment_latest.csv")
    args = ap.parse_args()

    non = _read_rows(Path(args.non_gs))
    gs = _read_rows(Path(args.gs))
    a_non = _analyze(non)
    a_gs = _analyze(gs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "set",
                "n_runs",
                "pearson",
                "spearman",
                "n_groups_case_seed",
                "match_count",
                "match_rate",
                "regret_mean",
                "regret_median",
                "regret_q90",
                "regret_max",
            ]
        )
        w.writerow(["non_gs", *[a_non[k] for k in list(a_non.keys())]])
        w.writerow(["gs", *[a_gs[k] for k in list(a_gs.keys())]])

    print("wrote:", out)


if __name__ == "__main__":
    main()

