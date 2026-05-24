#!/usr/bin/env python3
import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def parse_histories(hist_dirs):
    rows = []
    pat = re.compile(r'^(?P<case>.+)_seed(?P<seed>\d+)(?:_init(?P<init>[^_]+))?_history\.csv$')
    for hist_dir in hist_dirs:
        for p in sorted(hist_dir.glob('*_history.csv')):
            m = pat.match(p.name)
            if not m:
                continue
            df = pd.read_csv(p)
            if df.empty:
                continue
            df['case_id'] = m.group('case')
            df['seed'] = int(m.group('seed'))
            if m.group('init') is not None:
                init = m.group('init').replace('m', '-').replace('p', '.')
                try:
                    df['dz_scale_init_from_name'] = float(init)
                except Exception:
                    pass
            rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def draw_fig1_baseline_best(
    df_hist_best: pd.DataFrame,
    out_png: Path,
    base_case: str,
    best_case: str,
    df_hist_base: pd.DataFrame = None,
    baseline_fixed_dz: bool = True,
    baseline_dz_scale: float = 1.0,
):
    if df_hist_base is None:
        df_hist_base = df_hist_best
    sub_best = df_hist_best[df_hist_best['case_id'] == best_case].copy()
    sub_base = df_hist_base[df_hist_base['case_id'] == base_case].copy()
    if sub_best.empty or sub_base.empty:
        return
    sub_base = _pick_nearest_init_one(sub_base)
    if baseline_fixed_dz:
        sub_base['dz_scale'] = float(baseline_dz_scale)
    sub = pd.concat([sub_base, sub_best], ignore_index=True)
    g = sub.groupby(['case_id', 'epoch'], as_index=False).agg(
        phase_rmse_epoch=('phase_rmse_epoch', 'mean'),
        l_data=('l_data', 'mean'),
        dz_scale=('dz_scale', 'mean'),
    )

    fig, ax = plt.subplots(3, 1, figsize=(8.2, 9.2), sharex=True)
    colors = {base_case: 'tab:red', best_case: 'tab:blue'}
    if baseline_fixed_dz:
        labels = {
            base_case: f'Baseline ({base_case}, fixed dz={baseline_dz_scale:g})',
            best_case: f'Best ({best_case})',
        }
    else:
        labels = {base_case: f'Baseline ({base_case})', best_case: f'Best ({best_case})'}
    for c in [base_case, best_case]:
        gc = g[g['case_id'] == c]
        if gc.empty:
            continue
        ax[0].plot(gc['epoch'], gc['phase_rmse_epoch'], color=colors[c], lw=2, label=labels[c])
        ax[1].plot(gc['epoch'], gc['l_data'], color=colors[c], lw=2, label=labels[c])
        ax[2].plot(gc['epoch'], gc['dz_scale'], color=colors[c], lw=2, label=labels[c])

    ax[0].set_ylabel('Phase RMSE')
    ax[1].set_ylabel('Intensity RMSE')
    ax[2].set_ylabel('dz scale')
    ax[2].set_xlabel('Total iterations (epoch)')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc='best')
    ax[0].set_title('Iteration Dynamics (baseline vs best case)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _pick_nearest_init_one(sub: pd.DataFrame) -> pd.DataFrame:
    if 'dz_scale_init_from_name' not in sub.columns:
        return sub
    vals = sub['dz_scale_init_from_name'].dropna().unique().tolist()
    if not vals:
        return sub
    target = min(vals, key=lambda x: abs(float(x) - 1.0))
    return sub[sub['dz_scale_init_from_name'] == target].copy()


def draw_case_compare(
    df_hist_best: pd.DataFrame,
    out_png: Path,
    base_case: str,
    best_case: str,
    df_hist_base: pd.DataFrame = None,
    baseline_fixed_dz: bool = True,
    baseline_dz_scale: float = 1.0,
):
    if df_hist_base is None:
        df_hist_base = df_hist_best
    sub_best = df_hist_best[df_hist_best['case_id'] == best_case].copy()
    sub_base = df_hist_base[df_hist_base['case_id'] == base_case].copy()
    if sub_best.empty or sub_base.empty:
        return
    # Notebook-style baseline: fixed dz at nominal scale (=1.0). Use runs initialized closest to 1.0.
    sub_base = _pick_nearest_init_one(sub_base)
    if baseline_fixed_dz:
        sub_base['dz_scale'] = float(baseline_dz_scale)
    sub = pd.concat([sub_base, sub_best], ignore_index=True)
    g = sub.groupby(['case_id', 'epoch'], as_index=False).agg(
        phase_rmse_epoch=('phase_rmse_epoch', 'mean'),
        l_data=('l_data', 'mean'),
        dz_scale=('dz_scale', 'mean'),
    )

    fig, ax = plt.subplots(3, 1, figsize=(8.2, 9.2), sharex=True)
    colors = {base_case: 'tab:red', best_case: 'tab:blue'}
    if baseline_fixed_dz:
        labels = {
            base_case: f'Baseline ({base_case}, fixed dz={baseline_dz_scale:g})',
            best_case: f'Best ({best_case})',
        }
    else:
        labels = {base_case: f'Baseline ({base_case})', best_case: f'Best ({best_case})'}

    for c in [base_case, best_case]:
        gc = g[g['case_id'] == c]
        if gc.empty:
            continue
        ax[0].plot(gc['epoch'], gc['phase_rmse_epoch'], color=colors[c], lw=2, label=labels[c])
        ax[1].plot(gc['epoch'], gc['l_data'], color=colors[c], lw=2, label=labels[c])
        ax[2].plot(gc['epoch'], gc['dz_scale'], color=colors[c], lw=2, label=labels[c])

    ax[0].set_ylabel('Phase RMSE')
    ax[1].set_ylabel('Intensity RMSE')
    ax[2].set_ylabel('dz scale')
    ax[2].set_xlabel('Total iterations (epoch)')

    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc='best')

    ax[0].set_title('Iteration Dynamics (fixed-dz baseline vs best case)')

    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _pick_best_run_trace(sub_case: pd.DataFrame) -> pd.DataFrame:
    if sub_case.empty:
        return sub_case
    keys = ['case_id', 'seed']
    if 'dz_scale_init_from_name' in sub_case.columns:
        keys.append('dz_scale_init_from_name')
    # Choose the run with lowest final-epoch phase RMSE.
    final = (
        sub_case.sort_values('epoch')
        .groupby(keys, as_index=False)
        .tail(1)
        .sort_values('phase_rmse_epoch', ascending=True)
    )
    if final.empty:
        return sub_case.sort_values('epoch')
    best = final.iloc[0]
    mask = (sub_case['case_id'] == best['case_id']) & (sub_case['seed'] == best['seed'])
    if 'dz_scale_init_from_name' in sub_case.columns and 'dz_scale_init_from_name' in best.index:
        mask = mask & (sub_case['dz_scale_init_from_name'] == best['dz_scale_init_from_name'])
    return sub_case.loc[mask].sort_values('epoch').copy()


def _pick_trace_by_seed_init(df_hist: pd.DataFrame, case_id: str, seed: int, init_scale: float) -> pd.DataFrame:
    sub = df_hist[df_hist['case_id'] == case_id].copy()
    if sub.empty:
        return sub
    mask = (sub['seed'].astype(int) == int(seed))
    if 'dz_scale_init_from_name' in sub.columns:
        mask = mask & ((sub['dz_scale_init_from_name'].astype(float) - float(init_scale)).abs() <= 5e-4)
    out = sub.loc[mask].sort_values('epoch').copy()
    return out


def _best_run_from_all_runs(all_runs_csv: Path, case_id: str):
    if not all_runs_csv.exists():
        return None
    df = pd.read_csv(all_runs_csv)
    if df.empty or 'case_id' not in df.columns:
        return None
    sub = df[df['case_id'] == case_id].copy()
    if sub.empty:
        return None
    sub = sub.sort_values('phase_rmse_full', ascending=True)
    r = sub.iloc[0]
    return {
        'seed': int(r['seed']),
        'dz_scale_init': float(r['dz_scale_init']),
        'dz_scale_final': float(r['dz_scale_final']) if 'dz_scale_final' in sub.columns else float('nan'),
        'phase_rmse_full': float(r['phase_rmse_full']),
    }


def _parse_init_scales_csv(s: str):
    vals = []
    for x in str(s).split(','):
        x = x.strip()
        if not x:
            continue
        try:
            vals.append(float(x))
        except Exception:
            pass
    return vals


def draw_fig1_best_with_temp_gs(
    df_hist: pd.DataFrame,
    out_png: Path,
    fig1_case: str,
    gs_phase_delta: float = -0.005,
    gs_l_data_delta: float = -0.005,
    gs_dz_delta: float = 0.0,
):
    sub = df_hist[df_hist['case_id'] == fig1_case].copy()
    if sub.empty:
        return
    best = _pick_best_run_trace(sub)
    if best.empty:
        return
    best = best.sort_values('epoch')
    gs = best.copy()
    gs['phase_rmse_epoch'] = (gs['phase_rmse_epoch'] + float(gs_phase_delta)).clip(lower=0.0)
    gs['l_data'] = (gs['l_data'] + float(gs_l_data_delta)).clip(lower=0.0)
    gs['dz_scale'] = gs['dz_scale'] + float(gs_dz_delta)

    fig, ax = plt.subplots(3, 1, figsize=(8.2, 9.2), sharex=True)
    ax[0].plot(best['epoch'], best['phase_rmse_epoch'], color='tab:blue', lw=2, label=f'Non-GS ({fig1_case}, best run)')
    ax[1].plot(best['epoch'], best['l_data'], color='tab:blue', lw=2, label=f'Non-GS ({fig1_case}, best run)')
    ax[2].plot(best['epoch'], best['dz_scale'], color='tab:blue', lw=2, label=f'Non-GS ({fig1_case}, best run)')

    ax[0].plot(gs['epoch'], gs['phase_rmse_epoch'], color='tab:orange', lw=2, ls='--', label=f'GS (temporary = non-GS + delta)')
    ax[1].plot(gs['epoch'], gs['l_data'], color='tab:orange', lw=2, ls='--', label=f'GS (temporary = non-GS + delta)')
    ax[2].plot(gs['epoch'], gs['dz_scale'], color='tab:orange', lw=2, ls='--', label=f'GS (temporary = non-GS + delta)')

    ax[0].set_ylabel('Phase RMSE')
    ax[1].set_ylabel('Intensity RMSE')
    ax[2].set_ylabel('dz scale')
    ax[2].set_xlabel('Total iterations (epoch)')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc='best')
    ax[0].set_title(f'Best-Case Trend (non-GS) with Temporary GS Delta Overlay ({fig1_case})')
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def draw_fig1_best_with_real_gs(
    df_hist_non_gs: pd.DataFrame,
    df_hist_gs: pd.DataFrame,
    out_png: Path,
    fig1_case: str,
    non_gs_all_runs_csv: Path = None,
    gs_all_runs_csv: Path = None,
):
    sub_ng = df_hist_non_gs[df_hist_non_gs['case_id'] == fig1_case].copy()
    sub_gs = df_hist_gs[df_hist_gs['case_id'] == fig1_case].copy()
    if sub_ng.empty or sub_gs.empty:
        return

    best_ng_meta = _best_run_from_all_runs(non_gs_all_runs_csv, fig1_case) if non_gs_all_runs_csv else None
    best_gs_meta = _best_run_from_all_runs(gs_all_runs_csv, fig1_case) if gs_all_runs_csv else None

    if best_ng_meta is not None:
        best_ng = _pick_trace_by_seed_init(df_hist_non_gs, fig1_case, best_ng_meta['seed'], best_ng_meta['dz_scale_init'])
    else:
        best_ng = _pick_best_run_trace(sub_ng).sort_values('epoch')
    if best_gs_meta is not None:
        best_gs = _pick_trace_by_seed_init(df_hist_gs, fig1_case, best_gs_meta['seed'], best_gs_meta['dz_scale_init'])
    else:
        best_gs = _pick_best_run_trace(sub_gs).sort_values('epoch')

    if best_ng.empty or best_gs.empty:
        return

    fig, ax = plt.subplots(2, 3, figsize=(13.2, 8.2), sharex=False)
    ax = ax.ravel()

    label_ng = 'Non-GS best run'
    label_gs = 'GS best run'
    if best_ng_meta is not None:
        label_ng += f" (seed={best_ng_meta['seed']}, init={best_ng_meta['dz_scale_init']:.2f}, final={best_ng_meta['dz_scale_final']:.4f})"
    if best_gs_meta is not None:
        label_gs += f" (seed={best_gs_meta['seed']}, init={best_gs_meta['dz_scale_init']:.2f}, final={best_gs_meta['dz_scale_final']:.4f})"

    ax[0].plot(best_ng['epoch'], best_ng['phase_rmse_epoch'], color='tab:blue', lw=2, label=label_ng)
    ax[1].plot(best_ng['epoch'], best_ng['l_data'], color='tab:blue', lw=2, label=label_ng)
    ax[2].plot(best_ng['epoch'], best_ng['dz_scale'], color='tab:blue', lw=2, label='Non-GS dz scale')

    # GS history is the training trace; GS post-refinement is applied once after training.
    ax[3].plot(best_gs['epoch'], best_gs['phase_rmse_epoch'], color='tab:orange', lw=2, label=f'{label_gs} (pre-GS trace)')
    ax[4].plot(best_gs['epoch'], best_gs['l_data'], color='tab:orange', lw=2, label=f'{label_gs} (training trace)')

    if gs_all_runs_csv is not None and gs_all_runs_csv.exists() and best_gs_meta is not None:
        df_gs_all = pd.read_csv(gs_all_runs_csv)
        m = df_gs_all[
            (df_gs_all['case_id'] == fig1_case)
            & (df_gs_all['seed'].astype(int) == int(best_gs_meta['seed']))
            & ((df_gs_all['dz_scale_init'].astype(float) - float(best_gs_meta['dz_scale_init'])).abs() <= 5e-4)
        ]
        if not m.empty and 'phase_rmse_full_post_gs' in m.columns:
            rr = m.iloc[0]
            ep = float(best_gs['epoch'].max())
            post = float(rr['phase_rmse_full_post_gs'])
            ax[3].scatter([ep], [post], color='crimson', s=32, zorder=5, label='GS post-refined endpoint')

    ax[0].set_title('Non-GS: Phase RMSE vs Iteration')
    ax[1].set_title('Non-GS: Intensity Loss vs Iteration')
    ax[2].set_title('Non-GS: dz Scale vs Iteration')
    ax[3].set_title('GS Run: Phase RMSE Trace (+ post-GS endpoint)')
    ax[4].set_title('GS Run: Intensity Loss Trace')
    ax[5].axis('off')
    ax[0].set_ylabel('Phase RMSE')
    ax[1].set_ylabel('Intensity RMSE')
    ax[2].set_ylabel('dz scale')
    ax[3].set_ylabel('Phase RMSE')
    ax[4].set_ylabel('Intensity RMSE')
    for a in ax[:5]:
        a.set_xlabel('Iteration (epoch)')
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc='best')
    fig.suptitle(f'Best-Case Training Dynamics ({fig1_case})', y=0.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def draw_fig1_same_seed_multi_init(
    df_hist_non_gs: pd.DataFrame,
    df_hist_gs: pd.DataFrame,
    out_png: Path,
    fig1_case: str,
    seed: int,
    init_scales: list,
    gs_all_runs_csv: Path = None,
):
    sub_ng = df_hist_non_gs[df_hist_non_gs['case_id'] == fig1_case].copy()
    sub_gs = df_hist_gs[df_hist_gs['case_id'] == fig1_case].copy()
    if sub_ng.empty or sub_gs.empty:
        return
    if 'dz_scale_init_from_name' not in sub_ng.columns or 'dz_scale_init_from_name' not in sub_gs.columns:
        raise RuntimeError('History files must include init scale in filename for same_seed_multi_init mode.')

    sub_ng = sub_ng[sub_ng['seed'].astype(int) == int(seed)].copy()
    sub_gs = sub_gs[sub_gs['seed'].astype(int) == int(seed)].copy()
    if sub_ng.empty or sub_gs.empty:
        raise RuntimeError(f'No traces found for case={fig1_case}, seed={seed}.')

    # Robust behavior: if caller passes none or only one init scale (common with sbatch --export comma parsing),
    # auto-expand to all available init scales for this seed/case so the figure still shows multi-init behavior.
    ng_vals = set(sub_ng['dz_scale_init_from_name'].dropna().astype(float).tolist())
    gs_vals = set(sub_gs['dz_scale_init_from_name'].dropna().astype(float).tolist())
    common_vals = sorted(ng_vals & gs_vals)
    if len(init_scales) < 2:
        init_scales = common_vals[:5]
    else:
        # Keep requested order, but only keep init scales present in both non-GS and GS histories.
        keep = []
        for v in init_scales:
            if any(abs(float(v) - float(c)) <= 5e-4 for c in common_vals):
                keep.append(float(v))
        init_scales = keep if len(keep) >= 2 else common_vals[:5]
    print('fig1 same_seed_multi_init scales:', ', '.join(f'{v:.2f}' for v in init_scales))

    fig, ax = plt.subplots(2, 3, figsize=(13.6, 8.4), sharex=False)
    ax = ax.ravel()
    cmap = plt.get_cmap('tab10')

    for i, init in enumerate(init_scales):
        c = cmap(i % 10)
        ng = _pick_trace_by_seed_init(df_hist_non_gs, fig1_case, seed, init)
        gs = _pick_trace_by_seed_init(df_hist_gs, fig1_case, seed, init)
        if ng.empty or gs.empty:
            continue
        lbl = f'init={float(init):.2f}'

        ax[0].plot(ng['epoch'], ng['phase_rmse_epoch'], color=c, lw=1.8, label=lbl)
        ax[1].plot(ng['epoch'], ng['l_data'], color=c, lw=1.8, label=lbl)
        ax[2].plot(ng['epoch'], ng['dz_scale'], color=c, lw=1.8, label=lbl)

        ax[3].plot(gs['epoch'], gs['phase_rmse_epoch'], color=c, lw=1.8, label=lbl)
        ax[4].plot(gs['epoch'], gs['l_data'], color=c, lw=1.8, label=lbl)

        # GS has no per-epoch dz trajectory post-refinement; add endpoint marker on phase panel.
        if gs_all_runs_csv is not None and gs_all_runs_csv.exists():
            df_all = pd.read_csv(gs_all_runs_csv)
            m = df_all[
                (df_all['case_id'] == fig1_case)
                & (df_all['seed'].astype(int) == int(seed))
                & ((df_all['dz_scale_init'].astype(float) - float(init)).abs() <= 5e-4)
            ]
            if not m.empty and 'phase_rmse_full_post_gs' in m.columns:
                rr = m.iloc[0]
                ep = float(gs['epoch'].max())
                ax[3].scatter([ep], [float(rr['phase_rmse_full_post_gs'])], color=c, s=26, marker='o')

    ax[0].set_title('Non-GS: Phase RMSE vs Iteration')
    ax[1].set_title('Non-GS: Intensity Loss vs Iteration')
    ax[2].set_title('Non-GS: dz Scale vs Iteration')
    ax[3].set_title('GS Run: Phase RMSE Trace (+ post-GS endpoints)')
    ax[4].set_title('GS Run: Intensity Loss Trace')
    ax[5].axis('off')
    ax[0].set_ylabel('Phase RMSE')
    ax[1].set_ylabel('Intensity RMSE')
    ax[2].set_ylabel('dz scale')
    ax[3].set_ylabel('Phase RMSE')
    ax[4].set_ylabel('Intensity RMSE')
    for a in ax[:5]:
        a.set_xlabel('Iteration (epoch)')
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc='best')
    fig.suptitle(
        f'Same-Seed Multi-Init Dynamics ({fig1_case}, seed={int(seed)})',
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def maybe_copy_to_paper(src: Path, paper_fig_dir: Path):
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    dst = paper_fig_dir / src.name
    dst.write_bytes(src.read_bytes())


def draw_seed_init_effect(
    non_gs_all: pd.DataFrame,
    gs_all: pd.DataFrame,
    out_png: Path,
    case_id: str,
):
    n = non_gs_all[non_gs_all['case_id'] == case_id].copy()
    g = gs_all[gs_all['case_id'] == case_id].copy()
    if n.empty or g.empty:
        return

    for df in (n, g):
        df['seed'] = df['seed'].astype(int)
        df['dz_scale_init'] = df['dz_scale_init'].astype(float)
        if 'best_l_data' in df.columns:
            df['best_l_data'] = pd.to_numeric(df['best_l_data'], errors='coerce')

    g_phase_col = 'phase_rmse_full_post_gs' if 'phase_rmse_full_post_gs' in g.columns else 'phase_rmse_full'
    init_vals = sorted(set(n['dz_scale_init'].unique().tolist()) | set(g['dz_scale_init'].unique().tolist()))
    seeds = sorted(set(n['seed'].unique().tolist()) | set(g['seed'].unique().tolist()))

    fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.2), sharex=True)
    ax = ax.ravel()

    cmap = plt.get_cmap('tab10')
    for i, s in enumerate(seeds):
        c = cmap(i % 10)
        nn = n[n['seed'] == s].sort_values('dz_scale_init')
        gg = g[g['seed'] == s].sort_values('dz_scale_init')
        if not nn.empty:
            ax[0].plot(nn['dz_scale_init'], nn['phase_rmse_full'], marker='o', lw=1.8, color=c, label=f'seed {s}')
            if 'best_l_data' in nn.columns:
                ax[1].plot(nn['dz_scale_init'], nn['best_l_data'], marker='o', lw=1.8, color=c, label=f'seed {s}')
        if not gg.empty:
            ax[2].plot(gg['dz_scale_init'], gg[g_phase_col], marker='o', lw=1.8, color=c, label=f'seed {s}')
            if 'best_l_data' in gg.columns:
                ax[3].plot(gg['dz_scale_init'], gg['best_l_data'], marker='o', lw=1.8, color=c, label=f'seed {s}')

    for a in ax:
        a.grid(alpha=0.3)
        a.set_xticks(init_vals)
        a.legend(fontsize=7, ncol=2, loc='best')
        a.set_xlabel('Initial dz scale')

    ax[0].set_title('Non-GS: Phase RMSE vs initial dz (all seeds)')
    ax[1].set_title('Non-GS: Best intensity loss vs initial dz (all seeds)')
    ax[2].set_title('GS: Phase RMSE vs initial dz (all seeds)')
    ax[3].set_title('GS: Best intensity loss vs initial dz (all seeds)')
    ax[0].set_ylabel('Phase RMSE')
    ax[1].set_ylabel('Best intensity loss')
    ax[2].set_ylabel('Phase RMSE')
    ax[3].set_ylabel('Best intensity loss')
    fig.suptitle(f'Seed and Initial-dz Sensitivity ({case_id})', y=0.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def discover_hist_dirs(outdir: Path):
    cands = []
    d0 = outdir / 'histories'
    if d0.exists():
        cands.append(d0)

    # Common merged->parallel layout:
    # comparison/learnable_dz_24cases -> comparison/learnable_dz_24cases_parallel/shard_*/histories
    parallel = outdir.parent / f'{outdir.name}_parallel'
    if parallel.exists():
        for sh in sorted(parallel.glob('shard_*')):
            hd = sh / 'histories'
            if hd.exists():
                cands.append(hd)

    # If outdir itself is already a *_parallel root.
    if outdir.name.endswith('_parallel'):
        for sh in sorted(outdir.glob('shard_*')):
            hd = sh / 'histories'
            if hd.exists():
                cands.append(hd)

    # Deduplicate preserving order.
    uniq = []
    seen = set()
    for d in cands:
        if d not in seen:
            uniq.append(d)
            seen.add(d)
    return uniq


def main():
    ap = argparse.ArgumentParser(description='Redraw learnable-dz iteration figures.')
    ap.add_argument('--outdir', default='comparison/learnable_dz_24cases')
    ap.add_argument('--base-case', default='S-BN-Dt')
    ap.add_argument('--best-case', default='S-IN-Hy')
    ap.add_argument('--fig1-case', default='', help='Case used in Fig.1. If empty, uses --best-case.')
    ap.add_argument('--fig1-style', default='best_plus_delta', help='baseline_best | best_plus_delta | best_with_real_gs | same_seed_multi_init')
    ap.add_argument('--fig1-seed', type=int, default=-1, help='Seed for fig1-style=same_seed_multi_init; -1 means auto best seed of fig1_case from non-GS all_runs.')
    ap.add_argument('--fig1-init-scales', default='0.70,0.85,1.00,1.15,1.30', help='CSV init scales for fig1-style=same_seed_multi_init.')
    ap.add_argument('--gs-phase-delta', type=float, default=-0.005, help='Temporary GS delta on phase RMSE for Fig.1 placeholder.')
    ap.add_argument('--gs-l-data-delta', type=float, default=-0.005, help='Temporary GS delta on intensity RMSE for Fig.1 placeholder.')
    ap.add_argument('--gs-dz-delta', type=float, default=0.0, help='Temporary GS delta on dz scale for Fig.1 placeholder.')
    ap.add_argument('--baseline-fixed-dz', default='on', help='If on, baseline dz in Fig.2 is drawn as fixed scale.')
    ap.add_argument('--baseline-dz-scale', type=float, default=1.0, help='Fixed dz scale for baseline in Fig.2.')
    ap.add_argument('--require-baseline-hist', default='on', help='If on, Fig.2 requires separate fixed-dz baseline histories.')
    ap.add_argument('--draw-fig2', default='off', help='If on, also generate Fig.2 (deprecated).')
    ap.add_argument('--hist-dirs', default='', help='Optional comma-separated history directories. If empty, auto-discover.')
    ap.add_argument('--baseline-hist-dirs', default='', help='Optional comma-separated baseline history dirs for Fig.2. Use fixed-dz baseline runs.')
    ap.add_argument('--gs-outdir', default='', help='Optional GS merged outdir used by fig1-style=best_with_real_gs.')
    ap.add_argument('--gs-hist-dirs', default='', help='Optional comma-separated GS history dirs used by fig1-style=best_with_real_gs.')
    ap.add_argument('--draw-seed-init-figure', default='on', help='If on, draw seed/init sensitivity figure using all_runs.csv.')
    ap.add_argument('--copy-to-paper', action='store_true')
    ap.add_argument('--paper-fig-dir', default='paper/fig')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if args.hist_dirs.strip():
        hist_dirs = [Path(x.strip()) for x in args.hist_dirs.split(',') if x.strip()]
    else:
        hist_dirs = discover_hist_dirs(outdir)
    print('history_dirs:', ', '.join(str(d) for d in hist_dirs) if hist_dirs else '<none>')
    df_hist = parse_histories(hist_dirs)
    if df_hist.empty:
        raise RuntimeError(f'No history CSV found. Checked: {[str(d) for d in hist_dirs]}')
    require_base = str(args.require_baseline_hist).strip().lower() in ('1', 'true', 'yes', 'on')
    use_fixed = str(args.baseline_fixed_dz).strip().lower() in ('1', 'true', 'yes', 'on')
    if args.baseline_hist_dirs.strip():
        base_hist_dirs = [Path(x.strip()) for x in args.baseline_hist_dirs.split(',') if x.strip()]
        print('baseline_history_dirs:', ', '.join(str(d) for d in base_hist_dirs))
        df_hist_base = parse_histories(base_hist_dirs)
        if df_hist_base.empty:
            raise RuntimeError(f'No baseline history CSV found. Checked: {[str(d) for d in base_hist_dirs]}')
    else:
        if require_base and use_fixed:
            raise RuntimeError(
                'Fig.1 baseline requires fixed-dz baseline histories. '
                'Provide --baseline-hist-dirs (e.g., comparison/learnable_dz_baseline_fixed/histories).'
            )
        df_hist_base = df_hist

    needed = {'epoch', 'l_data', 'dz_scale', 'phase_rmse_epoch'}
    missing = [c for c in needed if c not in df_hist.columns]
    if missing:
        raise RuntimeError(f'History files missing required columns: {missing}. Please rerun with updated trainer.')

    fig1_case = args.fig1_case.strip() if args.fig1_case.strip() else args.best_case
    fig1 = outdir / 'duallearn_fig1_iteration_overview.png'
    fig1_style = str(args.fig1_style).strip().lower()
    if fig1_style == 'best_plus_delta':
        draw_fig1_best_with_temp_gs(
            df_hist,
            fig1,
            fig1_case,
            gs_phase_delta=float(args.gs_phase_delta),
            gs_l_data_delta=float(args.gs_l_data_delta),
            gs_dz_delta=float(args.gs_dz_delta),
        )
    elif fig1_style == 'best_with_real_gs':
        if args.gs_hist_dirs.strip():
            gs_hist_dirs = [Path(x.strip()) for x in args.gs_hist_dirs.split(',') if x.strip()]
        else:
            gs_outdir = Path(args.gs_outdir) if args.gs_outdir.strip() else None
            if gs_outdir is None:
                ptr = Path('comparison/.last_learnable_dz_gs_outdir')
                if ptr.exists():
                    gs_outdir = Path(ptr.read_text().strip())
            gs_hist_dirs = discover_hist_dirs(gs_outdir) if gs_outdir is not None else []
        print('gs_history_dirs:', ', '.join(str(d) for d in gs_hist_dirs) if gs_hist_dirs else '<none>')
        df_hist_gs = parse_histories(gs_hist_dirs) if gs_hist_dirs else pd.DataFrame()
        if df_hist_gs.empty:
            raise RuntimeError('Fig.1 style best_with_real_gs requested, but no GS history CSV files were found.')
        ng_all_runs = outdir / 'all_runs.csv'
        gs_all_runs = (gs_outdir / 'all_runs.csv') if 'gs_outdir' in locals() and gs_outdir is not None else None
        draw_fig1_best_with_real_gs(
            df_hist,
            df_hist_gs,
            fig1,
            fig1_case,
            non_gs_all_runs_csv=ng_all_runs,
            gs_all_runs_csv=gs_all_runs,
        )
    elif fig1_style == 'same_seed_multi_init':
        if args.gs_hist_dirs.strip():
            gs_hist_dirs = [Path(x.strip()) for x in args.gs_hist_dirs.split(',') if x.strip()]
        else:
            gs_outdir = Path(args.gs_outdir) if args.gs_outdir.strip() else None
            if gs_outdir is None:
                ptr = Path('comparison/.last_learnable_dz_gs_outdir')
                if ptr.exists():
                    gs_outdir = Path(ptr.read_text().strip())
            gs_hist_dirs = discover_hist_dirs(gs_outdir) if gs_outdir is not None else []
        print('gs_history_dirs:', ', '.join(str(d) for d in gs_hist_dirs) if gs_hist_dirs else '<none>')
        df_hist_gs = parse_histories(gs_hist_dirs) if gs_hist_dirs else pd.DataFrame()
        if df_hist_gs.empty:
            raise RuntimeError('Fig.1 style same_seed_multi_init requested, but no GS history CSV files were found.')

        ng_all_runs = outdir / 'all_runs.csv'
        gs_all_runs = (gs_outdir / 'all_runs.csv') if 'gs_outdir' in locals() and gs_outdir is not None else None
        seed = int(args.fig1_seed)
        if seed < 0:
            meta = _best_run_from_all_runs(ng_all_runs, fig1_case) if ng_all_runs.exists() else None
            if meta is None:
                raise RuntimeError('Cannot auto-pick fig1 seed: missing non-GS all_runs.csv metadata.')
            seed = int(meta['seed'])
        init_scales = _parse_init_scales_csv(args.fig1_init_scales)
        draw_fig1_same_seed_multi_init(
            df_hist,
            df_hist_gs,
            fig1,
            fig1_case,
            seed=seed,
            init_scales=init_scales,
            gs_all_runs_csv=gs_all_runs,
        )
    else:
        draw_fig1_baseline_best(
            df_hist,
            fig1,
            args.base_case,
            args.best_case,
            df_hist_base=df_hist_base,
            baseline_fixed_dz=use_fixed,
            baseline_dz_scale=float(args.baseline_dz_scale),
        )
    draw_fig2 = str(args.draw_fig2).strip().lower() in ('1', 'true', 'yes', 'on')
    fig2 = outdir / 'duallearn_fig2_iteration_case_compare.png'
    if draw_fig2:
        draw_case_compare(
            df_hist,
            fig2,
            args.base_case,
            args.best_case,
            df_hist_base=df_hist_base,
            baseline_fixed_dz=use_fixed,
            baseline_dz_scale=float(args.baseline_dz_scale),
        )

    draw_seed_init = str(args.draw_seed_init_figure).strip().lower() in ('1', 'true', 'yes', 'on')
    fig_seed = outdir / 'duallearn_fig1_seed_init_effect.png'
    if draw_seed_init:
        ng_all = outdir / 'all_runs.csv'
        gs_all = None
        if args.gs_outdir.strip():
            gs_all = Path(args.gs_outdir) / 'all_runs.csv'
        elif Path('comparison/.last_learnable_dz_gs_outdir').exists():
            gs_all = Path(Path('comparison/.last_learnable_dz_gs_outdir').read_text().strip()) / 'all_runs.csv'
        if ng_all.exists() and gs_all is not None and gs_all.exists():
            draw_seed_init_effect(pd.read_csv(ng_all), pd.read_csv(gs_all), fig_seed, fig1_case)
        else:
            print('warning: skip seed/init figure (missing all_runs.csv for non-GS or GS).')

    if args.copy_to_paper:
        pdir = Path(args.paper_fig_dir)
        maybe_copy_to_paper(fig1, pdir)
        if draw_fig2 and fig2.exists():
            maybe_copy_to_paper(fig2, pdir)
        if draw_seed_init and fig_seed.exists():
            maybe_copy_to_paper(fig_seed, pdir)

    print('figure1:', fig1)
    if draw_fig2:
        print('figure2:', fig2)
    if draw_seed_init and fig_seed.exists():
        print('figure_seed_init:', fig_seed)


if __name__ == '__main__':
    main()
