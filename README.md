# ZeroCNN: Joint Phase-Defocus Optimization Benchmark

This repository contains code, scripts, and paper assets for physics-informed, instance-specific phase retrieval under approximate defocus.

## What is in this repo

- `tools/`: Core experiment and analysis scripts (including learnable-defocus and Gerchberg-Saxton post-refinement pipelines).
- `paper/`: LaTeX manuscripts (`duallearn.tex`, `main.tex`), bibliography, and paper figures.
- `docs/`: Reproducibility notes, experiment design, and lessons learned.
- `scripts/`: Optional place for consolidated launch wrappers (current SLURM scripts are at repo root).
- `docker/`: Containerization files for reproducible environments.

## Quick Start

### 1) Environment

Use either:
- your cluster container workflow (recommended on DGX/SLURM), or
- Docker via `docker/Dockerfile`.

### 2) Main benchmark runs

Typical workflow (non-GS then GS):

1. submit non-GS shards (`sub_learnable_dz_24cases_shard.sh` via submit script)
2. merge shard outputs (`sub_learnable_dz_24cases_merge.sh`)
3. submit GS shards (`sub_learnable_dz_24cases_gs_shard.sh` via submit script)
4. merge GS outputs (`sub_learnable_dz_24cases_merge.sh`)
5. redraw figures (`sub_learnable_dz_redraw_figures.sh`)

See `docs/reproduction-guide.md` for concrete commands and expected outputs.

## Paper

Current benchmark manuscript:
- `paper/duallearn.tex`

Legacy/previous manuscript:
- `paper/main.tex`

## Repository Policy

Large generated artifacts (logs, checkpoints, `comparison/` outputs) are intentionally excluded from git by default. Keep source code, scripts, paper sources, and lightweight figures/tables in version control.

## License

Add a license before public release (e.g., MIT, BSD-3, Apache-2.0).
