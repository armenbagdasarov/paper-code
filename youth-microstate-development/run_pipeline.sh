#!/usr/bin/env bash
# =========================================================================
# run_pipeline.sh -- preprocessing and quality control, end to end
#
#   1. prep_data.m          (parallel)
#   2. combine_summaries.R prep
#   3. process_data.m       (parallel)
#   4. combine_summaries.R preprocessed
#   5. eeg_qc1.R
#   6. trim_and_qc2.m       (one process per timepoint x condition)
#   7. eeg_qc2.R
#
# Steps 1 and 3 start N_WORKERS MATLAB processes, each single-threaded and
# handling every N_WORKERS-th recording. Results do not depend on
# N_WORKERS (ICA is seeded per recording). By default N_WORKERS is the
# number of cores minus 2, capped so that each process has about 3 GB of
# memory. Set N_WORKERS to override, e.g.  N_WORKERS=40 ./run_pipeline.sh
#
# A step can be skipped by listing it in SKIP, e.g. SKIP="1 2" to start
# from process_data.m after a completed prep_data.m run.
#
# Paths are set in 01_preprocessing/preproc_config.m and 02_qc/qc_config.R
# (or their *_local versions). Logs are written to logs/<date_time>/.
#
# Usage (from any folder):
#   nohup bash run_pipeline.sh > run_pipeline.out 2>&1 &
# =========================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATLAB_DIR="$REPO/01_preprocessing"
R_DIR="$REPO/02_qc"
LOG_DIR="$REPO/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

MATLAB_BIN="${MATLAB_BIN:-matlab}"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"
SKIP="${SKIP:-}"

command -v "$MATLAB_BIN" >/dev/null || { echo "MATLAB not found ($MATLAB_BIN)"; exit 1; }
command -v "$RSCRIPT_BIN" >/dev/null || { echo "Rscript not found ($RSCRIPT_BIN)"; exit 1; }

CORES=$(nproc)
MEM_GB=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [[ -z "${N_WORKERS:-}" ]]; then
  N_WORKERS=$(( CORES - 2 ))
  MAX_BY_MEM=$(( MEM_GB / 3 ))
  (( N_WORKERS > MAX_BY_MEM )) && N_WORKERS=$MAX_BY_MEM
  (( N_WORKERS < 1 )) && N_WORKERS=1
fi

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG_DIR/pipeline.log"; }
skip() { [[ " $SKIP " == *" $1 "* ]]; }

log "Cores: $CORES | available memory: ${MEM_GB} GB | MATLAB workers: $N_WORKERS"
log "Logs: $LOG_DIR"

# Run a MATLAB script as N_WORKERS parallel shards and wait for all of them
run_sharded() {
  local script="$1" step="$2" pids=() failed=0
  log "Step $step: $script ($N_WORKERS workers)"
  for (( i = 1; i <= N_WORKERS; i++ )); do
    ( cd "$MATLAB_DIR" && "$MATLAB_BIN" -singleCompThread -batch \
        "n_shards=$N_WORKERS; shard_id=$i; $script" \
        > "$LOG_DIR/${script}_shard$(printf '%03d' "$i").log" 2>&1 ) &
    pids+=($!)
    sleep 1   # stagger start-up (licence check-out, EEGLAB start)
  done
  for p in "${pids[@]}"; do wait "$p" || failed=$((failed + 1)); done
  if (( failed > 0 )); then
    log "Step $step: $failed of $N_WORKERS worker(s) exited with an error -- see $LOG_DIR/${script}_shard*.log"
    exit 1
  fi
  log "Step $step: done"
}

run_r() {
  local step="$1"; shift
  log "Step $step: Rscript $*"
  ( cd "$R_DIR" && "$RSCRIPT_BIN" "$@" ) > "$LOG_DIR/step${step}_$(basename "$1" .R)${2:+_$2}.log" 2>&1 \
    || { log "Step $step failed -- see log"; exit 1; }
  log "Step $step: done"
}

skip 1 || run_sharded prep_data 1
skip 2 || run_r 2 combine_summaries.R prep
skip 3 || run_sharded process_data 3
skip 4 || run_r 4 combine_summaries.R preprocessed
skip 5 || run_r 5 eeg_qc1.R

if ! skip 6; then
  log "Step 6: trim_and_qc2 (6 processes)"
  pids=(); failed=0
  for tp in 5m 10m 3y; do
    for cond in social nonsocial; do
      ( cd "$MATLAB_DIR" && "$MATLAB_BIN" -singleCompThread -batch \
          "timepoint='$tp'; condition='$cond'; trim_and_qc2" \
          > "$LOG_DIR/trim_and_qc2_${tp}_${cond}.log" 2>&1 ) &
      pids+=($!)
      sleep 1
    done
  done
  for p in "${pids[@]}"; do wait "$p" || failed=$((failed + 1)); done
  (( failed > 0 )) && { log "Step 6: $failed process(es) failed -- see logs"; exit 1; }
  log "Step 6: done"
fi

skip 7 || run_r 7 eeg_qc2.R

log "Pipeline finished"
