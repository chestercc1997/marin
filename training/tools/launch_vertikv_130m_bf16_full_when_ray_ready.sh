#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/marin
PYTHON=$ROOT/envs/marin-v100-jax052/bin/python
CONTROL=$ROOT/training/tools/vertikv_k39_tmux_via_ray.py
SESSION=vertikv130m_bf16
CHECKPOINT_ROOT=/mnt/marin-checkpoints/official_1x_v100_bf16/130m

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
