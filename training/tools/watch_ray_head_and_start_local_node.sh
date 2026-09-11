#!/usr/bin/env bash
set -euo pipefail

HEAD_IP=192.0.2.10
HEAD_PORT=6379
LOCAL_IP=$(ip -4 -o address show dev eth0 | awk '{print $4}' | cut -d/ -f1)

while ! nc -zw2 "$HEAD_IP" "$HEAD_PORT"; do
  sleep 5
done

bash /root/marin/training/tools/start_fixed_v100_ray_node.sh

while nc -zw2 "$LOCAL_IP" 8077; do
  sleep 10
done

exit 1
