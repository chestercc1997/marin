#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
CONTROL=$ROOT/training/tools/vertikv_k39_tmux_via_ray.py
SESSION=vertikv300m_bf16
CHECKPOINT_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/300m
METHOD_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/vertikv_ours
LOG_ROOT=$METHOD_ROOT/logs

checkpoint_complete() {
  local stage=$1
  local step=$2
  local metadata=$METHOD_ROOT/300m/$stage/step-$step/metadata.json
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
  while ! timeout 90s "$PYTHON" "$CONTROL" start \
    --session "$SESSION" \
    --model 300m \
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

wait_for_stage() {
  local stage=$1
  local step=$2
  local log=$LOG_ROOT/300m_all-32gpu_${stage}.log
  local finished=
  local started_line=
  while [[ -z $started_line ]]; do
    started_line=$(rg -n '^started_at_utc=' "$log" 2>/dev/null | tail -1 | cut -d: -f1 || true)
    [[ -n $started_line ]] || sleep 2
  done
  while true; do
    finished=$(tail -n "+$started_line" "$log" 2>/dev/null | rg '^finished_at_utc=.* exit_status=' | tail -1 || true)
    if [[ -n $finished ]]; then
      break
    fi
    sleep 30
  done
  if [[ $finished != *'exit_status=0' ]]; then
    printf 'stage_failed stage=%s terminal=%s\n' "$stage" "$finished" >&2
    return 1
  fi
  if ! checkpoint_complete "$stage" "$step"; then
    printf 'stage_failed stage=%s reason=missing_checkpoint_metadata step=%s\n' \
      "$stage" "$step" >&2
    return 1
  fi
  printf 'stage_completed stage=%s step=%s at_utc=%s\n' "$stage" "$step" "$(date -u +%FT%TZ)"
}

run_stage_until_complete() {
  local stage=$1
  local step=$2
  local log=$LOG_ROOT/300m_all-32gpu_${stage}.log
  local started_line=
  local finished=
  while ! checkpoint_complete "$stage" "$step"; do
    started_line=$(rg -n '^started_at_utc=' "$log" 2>/dev/null | tail -1 | cut -d: -f1 || true)
    finished=
    if [[ -n $started_line ]]; then
      finished=$(tail -n "+$started_line" "$log" 2>/dev/null | \
        rg '^finished_at_utc=.* exit_status=' | tail -1 || true)
    fi
    if [[ -n $started_line && -z $finished ]]; then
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
run_stage_until_complete smoke10 10
run_stage_until_complete smoke100 100
run_stage_until_complete full 11520
printf 'sequence_completed_at_utc=%s\n' "$(date -u +%FT%TZ)"
