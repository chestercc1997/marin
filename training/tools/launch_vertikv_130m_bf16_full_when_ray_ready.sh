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

while true; do
  printf 'control_attempt at_utc=%s\n' "$(date -u +%FT%TZ)"
  if timeout 90s "$PYTHON" "$CONTROL" stop \
    --session "$SESSION" \
    --model 130m \
    --scope all-32gpu \
    --stage smoke100 \
    --backend vanilla \
    --precision bf16 \
    --checkpoint-root-override "$CHECKPOINT_ROOT"; then
    break
  fi
  printf 'control_unavailable at_utc=%s\n' "$(date -u +%FT%TZ)"
  sleep 30
done

sleep 15

while ! timeout 90s "$PYTHON" "$CONTROL" start \
  --session "$SESSION" \
  --model 130m \
  --scope all-32gpu \
  --stage full \
  --backend vanilla \
  --precision bf16 \
  --checkpoint-root-override "$CHECKPOINT_ROOT" \
  --bypass-smoke-gates; do
  printf 'full_launch_retry at_utc=%s\n' "$(date -u +%FT%TZ)"
  sleep 30
done

printf 'full_training_tmux_started session=%s at_utc=%s\n' "$SESSION" "$(date -u +%FT%TZ)"
