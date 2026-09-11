#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
CONTROL=$ROOT/training/tools/vertikv_k39_tmux_via_ray.py
SESSION=vertikv130m_bf16
CHECKPOINT_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/130m
METHOD_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/vertikv_ours
LOG_ROOT=$METHOD_ROOT/logs

wait_for_stage() {
  local stage=$1
  local step=$2
  local log=$LOG_ROOT/130m_all-32gpu_${stage}.log
  local finished=
  while true; do
    finished=$(rg '^finished_at_utc=.* exit_status=' "$log" 2>/dev/null | tail -1 || true)
    if [[ -n $finished ]]; then
      break
    fi
    sleep 30
  done
  if [[ $finished != *'exit_status=0' ]]; then
    printf 'stage_failed stage=%s terminal=%s\n' "$stage" "$finished" >&2
    exit 1
  fi
  test -f "$METHOD_ROOT/130m/$stage/step-$step/metadata.json"
  printf 'stage_completed stage=%s step=%s at_utc=%s\n' "$stage" "$step" "$(date -u +%FT%TZ)"
}

start_stage() {
  local stage=$1
  while ! timeout 90s "$PYTHON" "$CONTROL" start \
    --session "$SESSION" \
    --model 130m \
    --scope all-32gpu \
    --stage "$stage" \
    --backend vanilla \
    --precision bf16 \
    --checkpoint-root-override "$CHECKPOINT_ROOT"; do
    printf 'stage_launch_retry stage=%s at_utc=%s\n' "$stage" "$(date -u +%FT%TZ)"
    sleep 30
  done
  printf 'stage_started stage=%s at_utc=%s\n' "$stage" "$(date -u +%FT%TZ)"
}

wait_for_stage smoke10 10
start_stage smoke100
wait_for_stage smoke100 100
start_stage full
printf 'full_training_tmux_started session=%s at_utc=%s\n' "$SESSION" "$(date -u +%FT%TZ)"
