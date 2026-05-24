#!/usr/bin/env bash
set -euo pipefail

MODE="${MODE:-non_gs}"  # non_gs | gs
if [[ -z "${OUTDIR:-}" ]]; then
  if [[ "$MODE" == "gs" ]]; then
    if [[ -f comparison/.last_learnable_dz_gs_outdir ]]; then
      OUTDIR="$(cat comparison/.last_learnable_dz_gs_outdir)"
    else
      OUTDIR="comparison/learnable_dz_24cases_gs"
    fi
  else
    # Prefer the latest non-EE non-GS directory by name pattern.
    latest_non_ee="$(ls -1dt comparison/learnable_dz_24cases_[0-9]* 2>/dev/null | head -n 1 || true)"
    if [[ -n "$latest_non_ee" ]]; then
      OUTDIR="$latest_non_ee"
    elif [[ -f comparison/.last_learnable_dz_non_gs_outdir ]]; then
      outdir_ptr="$(cat comparison/.last_learnable_dz_non_gs_outdir)"
      if [[ "$outdir_ptr" == *"_ee_"* ]]; then
        # Avoid EE by default in non_gs mode.
        OUTDIR="comparison/learnable_dz_24cases"
      else
        OUTDIR="$outdir_ptr"
      fi
    else
      OUTDIR="comparison/learnable_dz_24cases"
    fi
  fi
fi
BASE_CASE="${BASE_CASE:-S-BN-Dt}"
BEST_CASE="${BEST_CASE:-S-IN-Hy}"
FIG1_CASE="${FIG1_CASE:-$BEST_CASE}"
FIG1_STYLE="${FIG1_STYLE:-best_with_real_gs}"
FIG1_SEED="${FIG1_SEED:--1}"
FIG1_INIT_SCALES="${FIG1_INIT_SCALES:-0.70,0.85,1.00,1.15,1.30}"
GS_PHASE_DELTA="${GS_PHASE_DELTA:--0.005}"
GS_L_DATA_DELTA="${GS_L_DATA_DELTA:--0.005}"
GS_DZ_DELTA="${GS_DZ_DELTA:-0.0}"
BASELINE_FIXED_DZ="${BASELINE_FIXED_DZ:-on}"
BASELINE_DZ_SCALE="${BASELINE_DZ_SCALE:-1.0}"
REQUIRE_BASELINE_HIST="${REQUIRE_BASELINE_HIST:-off}"
DRAW_FIG2="${DRAW_FIG2:-off}"
COPY_TO_PAPER="${COPY_TO_PAPER:-on}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HIST_DIRS="${HIST_DIRS:-}"
BASELINE_HIST_DIRS="${BASELINE_HIST_DIRS:-}"
GS_OUTDIR="${GS_OUTDIR:-}"
GS_HIST_DIRS="${GS_HIST_DIRS:-}"

# Auto-wire history dirs:
# 1) Prefer roots derived from OUTDIR naming (keeps dataset-consistent by timestamp),
# 2) then fallback to latest outroot pointer only when OUTDIR has no discoverable histories.
if [[ -z "$HIST_DIRS" ]]; then
  has_local_hist=0
  if [[ -d "$OUTDIR/histories" ]]; then
    has_local_hist=1
  fi
  if [[ -d "${OUTDIR}_parallel" ]]; then
    has_local_hist=1
  fi
  if [[ "$OUTDIR" == *_parallel ]]; then
    has_local_hist=1
  fi
  if [[ "$has_local_hist" -eq 0 ]]; then
    # Example:
    # OUTDIR=comparison/learnable_dz_24cases_20260315_235111
    #   -> comparison/learnable_dz_24cases_parallel_20260315_235111
    derived_parallel="$OUTDIR"
    if [[ "$MODE" == "gs" ]]; then
      derived_parallel="${derived_parallel/learnable_dz_24cases_gs_/learnable_dz_24cases_gs_parallel_}"
    else
      derived_parallel="${derived_parallel/learnable_dz_24cases_/learnable_dz_24cases_parallel_}"
    fi
    if [[ -d "$derived_parallel" ]]; then
      parts=()
      for d in "$derived_parallel"/shard_*/histories; do
        [[ -d "$d" ]] || continue
        parts+=("$d")
      done
      if [[ ${#parts[@]} -gt 0 ]]; then
        IFS=, HIST_DIRS="${parts[*]}"
        has_local_hist=1
      fi
    fi
  fi
  if [[ "$has_local_hist" -eq 0 ]]; then
    if [[ "$MODE" == "gs" ]]; then
      OUTROOT_PTR="comparison/.last_learnable_dz_gs_outroot"
    else
      OUTROOT_PTR="comparison/.last_learnable_dz_non_gs_outroot"
    fi
    if [[ -f "$OUTROOT_PTR" ]]; then
      OUTROOT="$(cat "$OUTROOT_PTR")"
      if [[ -d "$OUTROOT" ]]; then
        parts=()
        for d in "$OUTROOT"/shard_*/histories; do
          [[ -d "$d" ]] || continue
          parts+=("$d")
        done
        if [[ ${#parts[@]} -gt 0 ]]; then
          IFS=, HIST_DIRS="${parts[*]}"
        fi
      fi
    fi
  fi
fi

# Auto-wire GS history dirs for Fig.1 real-GS mode.
if [[ -z "$GS_OUTDIR" && -f comparison/.last_learnable_dz_gs_outdir ]]; then
  GS_OUTDIR="$(cat comparison/.last_learnable_dz_gs_outdir)"
fi
if [[ -z "$GS_HIST_DIRS" && -f comparison/.last_learnable_dz_gs_outroot ]]; then
  has_local_gs_hist=0
  if [[ -n "$GS_OUTDIR" ]]; then
    if [[ -d "$GS_OUTDIR/histories" || -d "${GS_OUTDIR}_parallel" || "$GS_OUTDIR" == *_parallel ]]; then
      has_local_gs_hist=1
    fi
  fi
  if [[ "$has_local_gs_hist" -eq 0 && -n "$GS_OUTDIR" ]]; then
    derived_gs_parallel="${GS_OUTDIR/learnable_dz_24cases_gs_/learnable_dz_24cases_gs_parallel_}"
    if [[ -d "$derived_gs_parallel" ]]; then
      parts=()
      for d in "$derived_gs_parallel"/shard_*/histories; do
        [[ -d "$d" ]] || continue
        parts+=("$d")
      done
      if [[ ${#parts[@]} -gt 0 ]]; then
        IFS=, GS_HIST_DIRS="${parts[*]}"
        has_local_gs_hist=1
      fi
    fi
  fi
  if [[ "$has_local_gs_hist" -eq 0 ]]; then
    GS_OUTROOT="$(cat comparison/.last_learnable_dz_gs_outroot)"
    if [[ -d "$GS_OUTROOT" ]]; then
      parts=()
      for d in "$GS_OUTROOT"/shard_*/histories; do
        [[ -d "$d" ]] || continue
        parts+=("$d")
      done
      if [[ ${#parts[@]} -gt 0 ]]; then
        IFS=, GS_HIST_DIRS="${parts[*]}"
      fi
    fi
  fi
fi

# Optional dedicated fixed-dz baseline histories for Fig.1 baseline curve.
if [[ -z "$BASELINE_HIST_DIRS" ]]; then
  if [[ -d "comparison/learnable_dz_baseline_fixed/histories" ]]; then
    BASELINE_HIST_DIRS="comparison/learnable_dz_baseline_fixed/histories"
  fi
fi

echo "==> Redrawing learnable-dz figures"
echo " outdir:      $OUTDIR"
echo " mode:        $MODE"
echo " base case:   $BASE_CASE"
echo " best case:   $BEST_CASE"
echo " fig1 case:   $FIG1_CASE"
echo " fig1 style:  $FIG1_STYLE"
echo " fig1 seed:   $FIG1_SEED"
echo " fig1 inits:  $FIG1_INIT_SCALES"
echo " gs delta:    phase=$GS_PHASE_DELTA l_data=$GS_L_DATA_DELTA dz=$GS_DZ_DELTA"
echo " base fixed:  $BASELINE_FIXED_DZ (dz=$BASELINE_DZ_SCALE)"
echo " require baseline hist: $REQUIRE_BASELINE_HIST"
echo " draw fig2:   $DRAW_FIG2"
echo " hist_dirs:   ${HIST_DIRS:-<auto-discover>}"
echo " baseline_hist_dirs: ${BASELINE_HIST_DIRS:-<same as hist_dirs>}"
echo " gs_outdir:   ${GS_OUTDIR:-<auto-discover>}"
echo " gs_hist_dirs:${GS_HIST_DIRS:-<auto-discover>}"

args=(
  --outdir "$OUTDIR"
  --base-case "$BASE_CASE"
  --best-case "$BEST_CASE"
  --fig1-case "$FIG1_CASE"
  --fig1-style "$FIG1_STYLE"
  --fig1-seed "$FIG1_SEED"
  --fig1-init-scales "$FIG1_INIT_SCALES"
  --gs-phase-delta "$GS_PHASE_DELTA"
  --gs-l-data-delta "$GS_L_DATA_DELTA"
  --gs-dz-delta "$GS_DZ_DELTA"
  --baseline-fixed-dz "$BASELINE_FIXED_DZ"
  --baseline-dz-scale "$BASELINE_DZ_SCALE"
  --require-baseline-hist "$REQUIRE_BASELINE_HIST"
  --draw-fig2 "$DRAW_FIG2"
)
if [[ -n "$HIST_DIRS" ]]; then
  args+=(--hist-dirs "$HIST_DIRS")
fi
if [[ -n "$BASELINE_HIST_DIRS" ]]; then
  args+=(--baseline-hist-dirs "$BASELINE_HIST_DIRS")
fi
if [[ -n "$GS_OUTDIR" ]]; then
  args+=(--gs-outdir "$GS_OUTDIR")
fi
if [[ -n "$GS_HIST_DIRS" ]]; then
  args+=(--gs-hist-dirs "$GS_HIST_DIRS")
fi
if [[ "$COPY_TO_PAPER" == "on" ]]; then
  args+=(--copy-to-paper)
fi

"$PYTHON_BIN" tools/arch_compare/redraw_learnable_dz_figures.py "${args[@]}"

echo "==> Done"
