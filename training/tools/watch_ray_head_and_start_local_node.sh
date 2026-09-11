#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
MARIN_K39_IP=${MARIN_K39_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k39)}
export MARIN_K39_IP
set -euo pipefail

HEAD_IP=${MARIN_K39_IP}
HEAD_PORT=6379
LOCAL_IP=$(ip -4 -o address show dev eth0 | awk '{print $4}' | cut -d/ -f1)

while ! nc -zw2 "$HEAD_IP" "$HEAD_PORT"; do
  sleep 5
done

bash "${MARIN_ROOT}/training/tools/start_fixed_v100_ray_node.sh"

while nc -zw2 "$LOCAL_IP" 8077; do
  sleep 10
done

exit 1
