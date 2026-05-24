#!/usr/bin/env python3
import argparse
import csv
import glob
import math
import os
from collections import defaultdict
from statistics import mean, median


def f(x):
    try:
        return float(x)
    except Exception:
        return float('nan')


def std(vals):
    vals = [v for v in vals if math.isfinite(v)]
    n = len(vals)
    if n <= 1:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))


def q1_q3(vals):
    vals = sorted(v for v in vals if math.isfinite(v))
    n = len(vals)
    if n == 0:
        return float('nan'), float('nan')
    def pct(p):
        if n == 1:
            return vals[0]
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return vals[lo]
        w = idx - lo
        return vals[lo] * (1.0 - w) + vals[hi] * w
    return pct(0.25), pct(0.75)


def read_all_rows(indir):
    rows = []
    paths = sorted(glob.glob(os.path.join(indir, 'shards', '*', 'all_runs.csv')))
    for p in paths:
        with open(p, newline='') as fobj:
            for r in csv.DictReader(fobj):
                rows.append(r)
    return rows, paths


def write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as fobj:
        w = csv.DictWriter(fobj, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indir', required=True, help='Case root, e.g. comparison/.../D_IN_Nm')
    args = ap.parse_args()

    rows, paths = read_all_rows(args.indir)
    if not rows:
        raise SystemExit(f'No shard all_runs.csv found under {args.indir}/shards/*')

    # all_runs.csv
    all_fields = list(rows[0].keys())
    write_csv(os.path.join(args.indir, 'all_runs.csv'), all_fields, rows)

    # summary_by_case_dz.csv
    g = defaultdict(list)
    for r in rows:
        key = (r['case_id'], r['plane'], r['arch'], r['loss'], r['dz_scale'])
        g[key].append(r)

    summary = []
    for (cid, plane, arch, loss, dz), arr in g.items():
        phase_rmse = [f(x['phase_rmse_full']) for x in arr]
        phase_ssim = [f(x['phase_ssim_full']) for x in arr]
        phys = [f(x['physics_rmse_full']) for x in arr]
        ldata = [f(x['l_data_best']) for x in arr]
        reached = [f(x['reached_target']) for x in arr]
        e2t = [f(x['epoch_to_target']) for x in arr if math.isfinite(f(x['epoch_to_target']))]
        e2tc = [f(x.get('epoch_to_target_capped', 'nan')) for x in arr if math.isfinite(f(x.get('epoch_to_target_capped', 'nan')))]
        obs = [f(x['observed_epochs']) for x in arr]
        summary.append({
            'case_id': cid,
            'plane': plane,
            'arch': arch,
            'loss': loss,
            'dz_scale': float(dz),
            'n': len(arr),
            'phase_rmse_full_mean': mean(phase_rmse),
            'phase_rmse_full_std': std(phase_rmse),
            'phase_ssim_full_mean': mean(phase_ssim),
            'phase_ssim_full_std': std(phase_ssim),
            'physics_rmse_full_mean': mean(phys),
            'l_data_best_mean': mean(ldata),
            'l_data_best_std': std(ldata),
            'reached_target_rate': mean(reached),
            'epoch_to_target_mean': mean(e2t) if e2t else float('nan'),
            'epoch_to_target_capped_mean': mean(e2tc) if e2tc else float('nan'),
            'observed_epochs_mean': mean(obs),
        })

    summary.sort(key=lambda r: (r['case_id'], r['dz_scale']))
    write_csv(os.path.join(args.indir, 'summary_by_case_dz.csv'), list(summary[0].keys()), summary)

    # best_dz_by_case.csv
    by_case = defaultdict(list)
    for r in summary:
        by_case[r['case_id']].append(r)
    best = []
    for cid, arr in by_case.items():
        best.append(min(arr, key=lambda x: x['phase_rmse_full_mean']))
    best.sort(key=lambda r: r['phase_rmse_full_mean'])
    write_csv(os.path.join(args.indir, 'best_dz_by_case.csv'), list(best[0].keys()), best)

    # robust_by_case_dz.csv
    robust = []
    for (cid, plane, arch, loss, dz), arr in g.items():
        vals_rmse = [f(x['phase_rmse_full']) for x in arr]
        vals_ssim = [f(x['phase_ssim_full']) for x in arr]
        q1, q3 = q1_q3(vals_rmse)
        robust.append({
            'case_id': cid,
            'plane': plane,
            'arch': arch,
            'loss': loss,
            'dz_scale': float(dz),
            'n': len(arr),
            'phase_rmse_median': median(vals_rmse),
            'phase_rmse_iqr': q3 - q1,
            'phase_ssim_median': median(vals_ssim),
        })
    robust.sort(key=lambda r: (r['case_id'], r['dz_scale']))
    write_csv(os.path.join(args.indir, 'robust_by_case_dz.csv'), list(robust[0].keys()), robust)

    # seed_sensitivity_bestdz.csv, selection_alignment_summary.csv from best dz only
    best_keys = {(r['case_id'], str(r['dz_scale'])) for r in best}
    best_rows = [r for r in rows if (r['case_id'], str(float(r['dz_scale']))) in best_keys]

    sens = []
    by_case_rows = defaultdict(list)
    for r in best_rows:
        by_case_rows[r['case_id']].append(r)
    for cid, arr in by_case_rows.items():
        rm = [f(x['phase_rmse_full']) for x in arr]
        q1, q3 = q1_q3(rm)
        sens.append({
            'case_id': cid,
            'n': len(arr),
            'phase_rmse_mean': mean(rm),
            'phase_rmse_std': std(rm),
            'phase_rmse_median': median(rm),
            'phase_rmse_iqr': q3 - q1,
            'phase_rmse_min': min(rm),
            'phase_rmse_max': max(rm),
            'catastrophic_seed_count': 0,
            'catastrophic_threshold': float('nan'),
        })
    sens.sort(key=lambda r: r['phase_rmse_mean'])
    write_csv(os.path.join(args.indir, 'seed_sensitivity_bestdz.csv'), list(sens[0].keys()), sens)

    align = []
    for cid, arr in by_case_rows.items():
        eg = [f(x['oracle_epoch_gap']) for x in arr if math.isfinite(f(x.get('oracle_epoch_gap', 'nan')))]
        rg = [f(x['oracle_rmse_gap']) for x in arr if math.isfinite(f(x.get('oracle_rmse_gap', 'nan')))]
        align.append({
            'case_id': cid,
            'n': len(arr),
            'epoch_gap_mean': mean(eg) if eg else float('nan'),
            'epoch_gap_std': std(eg) if eg else float('nan'),
            'rmse_gap_mean': mean(rg) if rg else float('nan'),
            'rmse_gap_std': std(rg) if rg else float('nan'),
        })
    write_csv(os.path.join(args.indir, 'selection_alignment_summary.csv'), list(align[0].keys()), align)

    print('Merged shard files:', len(paths))
    print('Wrote:', os.path.join(args.indir, 'all_runs.csv'))
    print('Wrote:', os.path.join(args.indir, 'summary_by_case_dz.csv'))
    print('Wrote:', os.path.join(args.indir, 'best_dz_by_case.csv'))
    print('Wrote:', os.path.join(args.indir, 'robust_by_case_dz.csv'))
    print('Wrote:', os.path.join(args.indir, 'seed_sensitivity_bestdz.csv'))
    print('Wrote:', os.path.join(args.indir, 'selection_alignment_summary.csv'))


if __name__ == '__main__':
    main()
