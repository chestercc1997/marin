#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
MARIN_K39_IP=${MARIN_K39_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k39)}
export MARIN_K39_IP
set -Eeuo pipefail

# Run the reviewed pre-training acceptance sequence from the K39 Ray head.
# This script intentionally stops before the 5,120-step full run.

MARIN_ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
LAUNCHER="$MARIN_ROOT/training/tools/run_official_1x_v100_ray32.py"
MANIFEST="$MARIN_CLUSTER_CONFIG"
RAY_ADDRESS=${MARIN_K39_IP}:6379

if ! ip -o -4 address show dev eth0 | awk '{print $4}' | cut -d/ -f1 | grep -Fxq ${MARIN_K39_IP}; then
  printf 'This sequence must run on zju-k39 (${MARIN_K39_IP}).\n' >&2
  exit 2
fi
if [[ ! -x "$PYTHON" || ! -f "$LAUNCHER" || ! -f "$MANIFEST" ]]; then
  printf 'Pinned Python, launcher, or strict manifest is missing.\n' >&2
  exit 2
fi
if [[ ! -f "$MARIN_ROOT/provenance/v100/V100_ATTENTION_BENCHMARK.json" ]]; then
  printf 'The zju-k39 attention benchmark gate is missing.\n' >&2
  exit 2
fi

"$MARIN_ROOT/envs/marin-v100-jax052/bin/ray" status --address="$RAY_ADDRESS"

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

for scope in k39-1gpu k39-8gpu k39-k42-2gpu k39-k42-16gpu all-32gpu; do
  run_stage preflight "$scope"
done

for scope in k39-1gpu k39-8gpu k39-k42-2gpu k39-k42-16gpu all-32gpu; do
  run_stage collective "$scope"
done

for scope in k39-k42-2gpu k39-k42-16gpu all-32gpu; do
  run_stage checkpoint_io "$scope"
done

run_stage smoke10 k39-1gpu
run_stage smoke10 k39-8gpu
run_stage smoke10 k39-k42-2gpu
run_stage smoke10 k39-k42-16gpu
run_stage smoke100 k39-k42-16gpu
run_stage smoke10 all-32gpu
run_stage smoke100 all-32gpu

printf '\nV100_32GPU_ACCEPTANCE_READY_FULL_RUN_NOT_STARTED completed_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
