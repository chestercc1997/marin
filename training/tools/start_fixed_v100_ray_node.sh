#!/usr/bin/env bash
set -euo pipefail

RAY=/root/marin/envs/marin-v100-jax052/bin/ray
NODE_IP=$(ip -4 -o address show dev eth0 | awk '{print $4}' | cut -d/ -f1)

case "$NODE_IP" in
  192.0.2.10) RESOURCE=zju_k39 ;;
  192.0.2.11) RESOURCE=zju_k42 ;;
  192.0.2.12) RESOURCE=zju_k51 ;;
  192.0.2.13) RESOURCE=zju_k53 ;;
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
if [[ "$NODE_IP" == 192.0.2.10 ]]; then
  "$RAY" start --head --port=6379 --include-dashboard=false "${COMMON[@]}"
else
  "$RAY" start --address=192.0.2.10:6379 "${COMMON[@]}"
fi

if [[ ${1:-} == --keepalive ]]; then
  exec sleep infinity
fi
