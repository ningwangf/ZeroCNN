#!/usr/bin/env bash
set -euo pipefail

# Submit V2 stages as separate jobs so they can run in parallel.
# Usage: bash submit_arch_loss_dz_scan_v2_parallel.sh

echo "==> submitting V2 stage 1 (coarse)"
sbatch sub_arch_loss_dz_scan_v2_stage1.sh

echo "==> submitting V2 stage 2 (focus)"
sbatch sub_arch_loss_dz_scan_v2_stage2.sh

echo "==> submitting V2 stage 3 (alignment)"
sbatch sub_arch_loss_dz_scan_v2_stage3.sh

echo "==> submitted all V2 jobs"
