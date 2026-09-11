#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -u

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
CONTROL=$ROOT/training/tools/vertikv_k39_tmux_via_ray.py
SESSION=vertikv130m_bf16
CHECKPOINT_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/130m

while true; do
  printf 'attempt_at_utc=%s\n' "$(date -u +%FT%TZ)"
  if timeout 90s "$PYTHON" "$CONTROL" start \
    --session "$SESSION" \
    --model 130m \
    --scope all-32gpu \
    --stage full \
    --backend vanilla \
    --precision bf16 \
    --checkpoint-root-override "$CHECKPOINT_ROOT"; then
    printf 'launch_succeeded_at_utc=%s\n' "$(date -u +%FT%TZ)"
    exit 0
  fi
  status=$?
  printf 'launch_attempt_failed_at_utc=%s status=%s; retrying_in_seconds=30\n' \
    "$(date -u +%FT%TZ)" "$status"
  sleep 30
done
