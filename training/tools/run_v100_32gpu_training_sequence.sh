#!/usr/bin/env bash
set -Eeuo pipefail

# Resume the training-only portion of the reviewed V100 acceptance sequence.
# Each launcher invocation still validates the latest preflight, collective,
# network, data, attention, and checkpoint-I/O evidence before allocating GPUs.

MARIN_ROOT=/root/marin
PYTHON="$MARIN_ROOT/envs/marin-v100-jax052/bin/python"
LAUNCHER="$MARIN_ROOT/training/tools/run_official_1x_v100_ray32.py"
MANIFEST="$MARIN_ROOT/training/configs/V100_32GPU_CLUSTER.json"
RAY_ADDRESS=192.0.2.10:6379

if ! ip -o -4 address show dev eth0 | awk '{print $4}' | cut -d/ -f1 | grep -Fxq 192.0.2.10; then
  printf 'This sequence must run on zju-k39 (192.0.2.10).\n' >&2
  exit 2
fi

run_stage() {
  local stage=$1
  local scope=$2
  printf '\nRUN stage=%s scope=%s started_at=%s\n' "$stage" "$scope" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PYTHON" "$LAUNCHER" \
    --manifest "$MANIFEST" \
    --ray-address "$RAY_ADDRESS" \
    --scope "$scope" \
    --stage "$stage" \
    --execute
  printf 'PASS stage=%s scope=%s completed_at=%s\n' "$stage" "$scope" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

run_stage smoke10 k39-1gpu
run_stage smoke10 k39-8gpu
run_stage smoke10 k39-k42-2gpu
run_stage smoke10 k39-k42-16gpu
run_stage smoke100 k39-k42-16gpu
run_stage smoke10 all-32gpu
run_stage smoke100 all-32gpu

printf '\nV100_32GPU_ACCEPTANCE_READY_FULL_RUN_NOT_STARTED completed_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
