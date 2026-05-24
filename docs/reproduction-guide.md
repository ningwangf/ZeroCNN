# Reproduction Guide

This guide summarizes the standard run order for the learnable-defocus benchmark.

## Non-GS pipeline

1. Submit sharded jobs (parallel):
   - `bash submit_learnable_dz_24cases_8jobs.sh`
2. Merge shard outputs:
   - `sbatch --export=INDIR="comparison/learnable_dz_24cases_parallel_<timestamp>",OUTDIR="comparison/learnable_dz_24cases_<timestamp>" sub_learnable_dz_24cases_merge.sh`
3. Redraw figures:
   - `sbatch --export=ALL,MODE=non_gs sub_learnable_dz_redraw_figures.sh`

## GS pipeline

1. Submit GS sharded jobs:
   - `bash submit_learnable_dz_24cases_gs_8jobs.sh`
2. Merge GS shard outputs:
   - `sbatch --export=INDIR="comparison/learnable_dz_24cases_gs_parallel_<timestamp>",OUTDIR="comparison/learnable_dz_24cases_gs_<timestamp>" sub_learnable_dz_24cases_merge.sh`
3. Redraw GS-linked figures:
   - `sbatch --export=ALL,MODE=non_gs,GS_OUTDIR="comparison/learnable_dz_24cases_gs_<timestamp>" sub_learnable_dz_redraw_figures.sh`

## Outputs

- Main merged CSVs: in `comparison/learnable_dz_24cases_<timestamp>/`
- Figures copied to paper: `paper/fig/`

## Important

- Keep `comparison/` out of git (large generated data).
- Commit only scripts, analysis code, and paper assets needed for reproducibility.
