# Semantic dz Scan

This directory contains a unified experiment runner for the semantic 8-case design:

1. `S-base` single-plane baseline data term
2. `S-tv` single-plane + TV phase regularization
3. `S-norm` single-plane + normalized data term
4. `S-hybrid` single-plane + hybrid (base + alpha*norm)
5. `D-base` dual-plane baseline data terms
6. `D-tv` dual-plane + TV phase regularization
7. `D-norm` dual-plane + normalized data terms
8. `D-hybrid` dual-plane + hybrid (base + alpha*norm)

Run from project root:

```bash
./run_semantic_dz_scan.sh
```

Default settings include `epochs=200`, `seeds=42,43,44,45,46`, and `dz_scales=0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3`.

Custom example:

```bash
./run_semantic_dz_scan.sh "Zero CNN.ipynb" 200 "42,43,44" "0.7,0.8,0.9,1.0,1.1,1.2" "comparison/semantic_dz_scan"
```

Optional environment variables:

- `TV_WEIGHT` (default `1e-4`) for `tv`
- `LAC_ALPHA` (default `0.5`) for `hybrid`
- `CASES` (default `all`, or CSV like `S-base,D-base`)
- `CONDA_ENV` (example `ml`, runner uses `conda run -n <env> python`)
- `PYTHON_BIN` (default `python`, only used when `CONDA_ENV` is not set)
- `BOOTSTRAP_SAMPLES` (default `2000`) for paired-seed bootstrap confidence intervals
- `SELECTION_ALIGNMENT` (`off` by default, set `on` to track oracle truth-based epoch selection; slower)

Main output files in `outdir`:

- `all_runs.csv`
- `summary_by_case_dz.csv`
- `best_dz_by_case.csv`
- `paired_seed_stats.csv`
- `selection_alignment_summary.csv` (generated when `SELECTION_ALIGNMENT=on`)
- `semantic_dz_scan_curves.png`
- `semantic_dz_scan_report.md`
