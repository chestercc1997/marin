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
set -Eeuo pipefail

# Recover the fixed four-node Ray cluster from K53.  The script intentionally
# waits for a forwarded SSH agent instead of storing a private key on a server.

ROOT=${MARIN_ROOT}
RAY="$MARIN_ENV/bin/ray"
PYTHON="$MARIN_ENV/bin/python"
REMOTE_START=${MARIN_CHECKPOINT_ROOT}/recovery/start_fixed_v100_ray_node.sh
IDENTITY_FILE=${MARIN_SSH_KEY:?Set MARIN_SSH_KEY to your cluster identity file}
CONTROL_DIR=/tmp/marin-ssh-control-example
CONTROL_PATH="$CONTROL_DIR/%C"
LOG="$ROOT/training/logs/recover_v100_ray32_from_k53.log"
HEAD=${MARIN_K39_IP}
REMOTE_NODES=(${MARIN_K39_IP} ${MARIN_K42_IP} ${MARIN_K51_IP})
RUN_STAMP=$(date -u +%Y%m%d_%H%M%S)

mkdir -p "$CONTROL_DIR" "$(dirname "$LOG")"
chmod 700 "$CONTROL_DIR"
exec >>"$LOG" 2>&1

printf 'recovery_started at_utc=%s host=%s\n' "$(date -u +%FT%TZ)" "$(hostname)"

if ! ip -o -4 address show dev eth0 | awk '{print $4}' | cut -d/ -f1 | grep -Fxq ${MARIN_K53_IP}; then
  printf 'ERROR: this recovery script must run on K53 (${MARIN_K53_IP})\n' >&2
  exit 2
fi

ssh_options=(
  -o BatchMode=yes
  -o ConnectTimeout=8
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=2
  -o StrictHostKeyChecking=accept-new
  -o ControlMaster=auto
  -o ControlPersist=12h
  -o "ControlPath=$CONTROL_PATH"
)
if [[ -r $IDENTITY_FILE ]]; then
  ssh_options+=(-o IdentitiesOnly=yes -i "$IDENTITY_FILE")
fi

working_agent=
find_working_agent() {
  local candidate
  local candidates=()
  if [[ -r $IDENTITY_FILE ]] && ssh "${ssh_options[@]}" root@"$HEAD" true >/dev/null 2>&1; then
    working_agent=dedicated-identity
    return 0
  fi
  [[ -n ${SSH_AUTH_SOCK:-} ]] && candidates+=("$SSH_AUTH_SOCK")
  while IFS= read -r candidate; do
    candidates+=("$candidate")
  done < <(find /tmp /run/user/0 -type s \
    \( -path '/tmp/ssh-*/agent.*' -o -name 'S.gpg-agent.ssh' \) 2>/dev/null | sort -u)

  for candidate in "${candidates[@]}"; do
    [[ -S $candidate ]] || continue
    SSH_AUTH_SOCK="$candidate" ssh-add -l >/dev/null 2>&1 || continue
    if SSH_AUTH_SOCK="$candidate" ssh "${ssh_options[@]}" root@"$HEAD" true >/dev/null 2>&1; then
      working_agent=$candidate
      return 0
    fi
  done
  return 1
}

while ! find_working_agent; do
  printf 'waiting_for_forwarded_ssh_agent at_utc=%s\n' "$(date -u +%FT%TZ)"
  sleep 10
done
if [[ $working_agent != dedicated-identity ]]; then
  export SSH_AUTH_SOCK=$working_agent
fi
printf 'ssh_identity_ready source=%s at_utc=%s\n' "$working_agent" "$(date -u +%FT%TZ)"

for node in "${REMOTE_NODES[@]}"; do
  ssh "${ssh_options[@]}" -MNf root@"$node"
  printf 'ssh_master_ready node=%s at_utc=%s\n' "$node" "$(date -u +%FT%TZ)"
done

start_remote_node() {
  local node=$1
  local unit="marin-ray-fixed-$RUN_STAMP"
  ssh "${ssh_options[@]}" root@"$node" \
    "set -e; $RAY stop --force >/dev/null 2>&1 || true; systemd-run --unit=$unit --property=Restart=on-failure --property=RestartSec=5 /bin/bash $REMOTE_START --keepalive"
}

# The head must be fully reachable before workers start.  This prevents worker
# retry storms and guarantees that a new GCS replaces the stale cluster state.
start_remote_node "$HEAD"
printf 'ray_head_start_requested at_utc=%s\n' "$(date -u +%FT%TZ)"
for _ in $(seq 1 60); do
  nc -z -w 2 "$HEAD" 6379 >/dev/null 2>&1 && break
  sleep 2
done
if ! nc -z -w 2 "$HEAD" 6379 >/dev/null 2>&1; then
  printf 'ERROR: K39 Ray head did not expose port 6379\n' >&2
  exit 1
fi

start_remote_node ${MARIN_K42_IP}
start_remote_node ${MARIN_K51_IP}
systemctl restart marin-ray-k53-watcher.service
printf 'ray_workers_start_requested at_utc=%s\n' "$(date -u +%FT%TZ)"

for _ in $(seq 1 90); do
  if "$PYTHON" - <<'PY' >/dev/null 2>&1
import ray
ray.init(address="${MARIN_K39_IP}:6379", logging_level="ERROR")
alive = [node for node in ray.nodes() if node.get("Alive")]
ips = {node.get("NodeManagerAddress") for node in alive}
gpus = sum(float(node.get("Resources", {}).get("GPU", 0)) for node in alive)
ray.shutdown()
raise SystemExit(0 if ips == {"${MARIN_K39_IP}", "${MARIN_K42_IP}", "${MARIN_K51_IP}", "${MARIN_K53_IP}"} and gpus == 32 else 1)
PY
  then
    printf 'ray32_ready at_utc=%s\n' "$(date -u +%FT%TZ)"
    "$RAY" status --address="$HEAD:6379"
    exit 0
  fi
  sleep 5
done

printf 'ERROR: Ray did not reach four live nodes / 32 GPUs\n' >&2
exit 1
