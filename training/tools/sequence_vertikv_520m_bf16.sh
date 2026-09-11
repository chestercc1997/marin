#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
CONTROL=$ROOT/training/tools/vertikv_k39_tmux_via_ray.py
SESSION=vertikv520m_bf16
CHECKPOINT_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/520m
METHOD_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/vertikv_ours
LOG_ROOT=$METHOD_ROOT/logs

control() {
  timeout 90s "$PYTHON" "$CONTROL" "$@" \
    --session "$SESSION" \
    --model 520m \
    --scope all-32gpu \
    --backend vanilla \
    --precision bf16 \
    --checkpoint-root-override "$CHECKPOINT_ROOT"
}

checkpoint_complete() {
  local stage=$1
  local step=$2
  local metadata=$METHOD_ROOT/520m/$stage/step-$step/metadata.json
  [[ -s $metadata ]] || return 1
  "$PYTHON" - "$metadata" "$step" <<'PY'
import json
import sys

record = json.load(open(sys.argv[1]))
expected_step = int(sys.argv[2])
if record.get("step") != expected_step or record.get("is_temporary") is not False:
    raise SystemExit(1)
PY
}

start_stage() {
  local stage=$1
  while ! control start --stage "$stage" \
    --restart-on-failure \
    --auto-recover-incomplete-checkpoints \
    --bypass-smoke-gates; do
    printf 'stage_launch_retry stage=%s at_utc=%s\n' "$stage" "$(date -u +%FT%TZ)"
    sleep 30
  done
  printf 'stage_started stage=%s at_utc=%s\n' "$stage" "$(date -u +%FT%TZ)"
}

remote_session_alive() {
  local stage=$1
  control status --stage "$stage" 2>/dev/null | rg -q '^tmux_alive=True$'
}

wait_for_stage() {
  local stage=$1
  local step=$2
  local log=$LOG_ROOT/520m_all-32gpu_${stage}.log
  while ! checkpoint_complete "$stage" "$step"; do
    sleep 60
    if ! remote_session_alive "$stage"; then
      printf 'stage_failed stage=%s reason=remote_tmux_exited_before_checkpoint step=%s\n' \
        "$stage" "$step" >&2
      return 1
    fi
  done
  printf 'stage_completed stage=%s step=%s at_utc=%s\n' "$stage" "$step" "$(date -u +%FT%TZ)"
}

run_stage_until_complete() {
  local stage=$1
  local step=$2
  while ! checkpoint_complete "$stage" "$step"; do
    if remote_session_alive "$stage"; then
      printf 'stage_attached stage=%s at_utc=%s\n' "$stage" "$(date -u +%FT%TZ)"
    else
      start_stage "$stage"
    fi
    if wait_for_stage "$stage" "$step"; then
      return 0
    fi
    printf 'stage_retry stage=%s at_utc=%s\n' "$stage" "$(date -u +%FT%TZ)"
    sleep 60
  done
  printf 'stage_already_completed stage=%s step=%s at_utc=%s\n' \
    "$stage" "$step" "$(date -u +%FT%TZ)"
}

printf 'sequence_started_at_utc=%s\n' "$(date -u +%FT%TZ)"
# The user explicitly authorized launching the complete 10,240-step run
# directly.  The full stage still retains checkpoint recovery and guardian
# retries, but does not wait for the optional smoke100 gate.
run_stage_until_complete full 10240
printf 'sequence_completed_at_utc=%s\n' "$(date -u +%FT%TZ)"
