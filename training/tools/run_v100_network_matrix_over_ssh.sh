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

# Run the six bounded K39<->worker private-link checks strictly sequentially.
# This script contains no credentials. It expects pre-authenticated SSH control
# sockets for K39/K42/K51 and is intended to be launched on K53.

MARIN_ROOT=${MARIN_ROOT}
MANIFEST="$MARIN_CLUSTER_CONFIG"
BENCHMARK="$MARIN_ROOT/training/tools/benchmark_v100_private_link.py"
CONTROL_PATH=/tmp/marin-ssh-control-example/%C
K39_IP=${MARIN_K39_IP}
K53_IP=${MARIN_K53_IP}
IPERF_VERSION=3.9-1+deb11u1ubuntu0.1
SERVER_PID=

ssh_control() {
  local host=$1
  shift
  ssh \
    -o BatchMode=yes \
    -o ConnectTimeout=5 \
    -o ControlMaster=no \
    -o "ControlPath=$CONTROL_PATH" \
    root@"$host" "$@"
}

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

check_node() {
  local alias=$1
  local ip=$2
  local command="test \"\$(dpkg-query -W -f='\${Version}' iperf3)\" = \"$IPERF_VERSION\" && ! pgrep -x iperf3 >/dev/null"
  if [[ "$ip" == "$K53_IP" ]]; then
    bash -lc "$command"
  else
    ssh_control "$ip" "$command"
  fi
  printf 'READY %s %s iperf3=%s\n' "$alias" "$ip" "$IPERF_VERSION"
}

start_server() {
  local target=$1
  local target_ip=$2
  local log_file=$3
  local command="cd $MARIN_ROOT && python3 $BENCHMARK $MANIFEST --source zju-k39 --target $target --port 5201 --mode server --execute"
  if [[ "$target_ip" == "$K53_IP" ]]; then
    bash -lc "$command" >"$log_file" 2>&1 &
  else
    ssh_control "$target_ip" "$command" >"$log_file" 2>&1 &
  fi
  SERVER_PID=$!
}

run_check() {
  local sequence=$1
  local target=$2
  local target_ip=$3
  local direction=$4
  local server_log="/tmp/marin-iperf-server-${target}-${direction}.log"
  local evidence="$MARIN_ROOT/provenance/network/v100/zju-k39__${target}__${direction}.json"

  printf '\n[%s/6] zju-k39 <-> %s (%s)\n' "$sequence" "$target" "$direction"
  start_server "$target" "$target_ip" "$server_log"

  # Do not probe the TCP port: an unrelated connection would consume the
  # iperf3 one-off server. Give it a short startup window and check its PID.
  sleep 0.5
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    wait "$SERVER_PID" || true
    SERVER_PID=
    sed -n '1,200p' "$server_log" >&2
    return 1
  fi

  ssh_control "$K39_IP" \
    "cd $MARIN_ROOT && python3 $BENCHMARK $MANIFEST --source zju-k39 --target $target --port 5201 --mode client --direction $direction --seconds 15 --parallel-streams 4 --output $evidence --execute"
  wait "$SERVER_PID"
  SERVER_PID=
  printf 'EVIDENCE %s\n' "$evidence"
}

for node in \
  'zju-k39 ${MARIN_K39_IP}' \
  'zju-k42 ${MARIN_K42_IP}' \
  'zju-k51 ${MARIN_K51_IP}' \
  'zju-k53 ${MARIN_K53_IP}'; do
  read -r alias ip <<<"$node"
  check_node "$alias" "$ip"
done

run_check 1 zju-k42 ${MARIN_K42_IP} forward
run_check 2 zju-k42 ${MARIN_K42_IP} reverse
run_check 3 zju-k51 ${MARIN_K51_IP} forward
run_check 4 zju-k51 ${MARIN_K51_IP} reverse
run_check 5 zju-k53 ${MARIN_K53_IP} forward
run_check 6 zju-k53 ${MARIN_K53_IP} reverse

printf '\nAll six bounded private-link checks completed.\n'
