#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
MARIN_K39_IP=${MARIN_K39_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k39)}
export MARIN_K39_IP
MARIN_K42_IP=${MARIN_K42_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k42)}
export MARIN_K42_IP
MARIN_K51_IP=${MARIN_K51_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k51)}
export MARIN_K51_IP
MARIN_K53_IP=${MARIN_K53_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k53)}
export MARIN_K53_IP
set -euo pipefail

RAY=${MARIN_ROOT}/envs/marin-v100-jax052/bin/ray
NODE_IP=$(ip -4 -o address show dev eth0 | awk '{print $4}' | cut -d/ -f1)

case "$NODE_IP" in
  ${MARIN_K39_IP}) RESOURCE=zju_k39 ;;
  ${MARIN_K42_IP}) RESOURCE=zju_k42 ;;
  ${MARIN_K51_IP}) RESOURCE=zju_k51 ;;
  ${MARIN_K53_IP}) RESOURCE=zju_k53 ;;
  *) printf 'unsupported V100 node IP: %s\n' "$NODE_IP" >&2; exit 2 ;;
esac

COMMON=(
  "--node-ip-address=$NODE_IP"
  --num-gpus=8
  "--resources={\"$RESOURCE\":8}"
  --object-manager-port=8076
  --node-manager-port=8077
  --runtime-env-agent-port=8078
  --dashboard-agent-grpc-port=8079
  --dashboard-agent-listen-port=52365
  --metrics-export-port=8080
  --min-worker-port=20000
  --max-worker-port=20127
  --disable-usage-stats
)

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1
if [[ "$NODE_IP" == ${MARIN_K39_IP} ]]; then
  "$RAY" start --head --port=6379 --include-dashboard=false "${COMMON[@]}"
else
  "$RAY" start --address=${MARIN_K39_IP}:6379 "${COMMON[@]}"
fi

if [[ ${1:-} == --keepalive ]]; then
  exec sleep infinity
fi
