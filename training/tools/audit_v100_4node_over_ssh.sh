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
# Collect a read-only four-node V100/Marin audit on one cluster node.
#
# The current node is audited locally. Other nodes are reached over their
# private IPs. Authentication uses an explicitly supplied identity, an SSH
# agent/default identity when available, or an interactive password prompt.

set -uo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
NODE_AUDIT="$SCRIPT_DIR/audit_v100_multihost_node.sh"
DEFAULT_OUTPUT_DIR="${MARIN_ROOT}/training/audits/live_4node_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR=$DEFAULT_OUTPUT_DIR
EXPECTED_ED25519_FINGERPRINT=${MARIN_SSH_HOST_FINGERPRINT:?Set MARIN_SSH_HOST_FINGERPRINT to the expected cluster host fingerprint}
IDENTITY_FILE=""

usage() {
  cat <<'EOF'
Usage:
  audit_v100_4node_over_ssh.sh [--identity FILE] [--output-dir DIR]

Options:
  --identity FILE   Use a dedicated SSH private key for remote nodes.
                    If omitted, SSH uses a forwarded agent/default keys and
                    then prompts interactively for a password when allowed.
  --output-dir DIR  Store all reports in DIR.
  -h, --help        Show this help.

This script is read-only on all target nodes. It writes reports only on the
node where the script is launched.
EOF
}

while (($#)); do
  case "$1" in
    --identity)
      if (($# < 2)); then
        printf 'ERROR: --identity requires a file path\n' >&2
        exit 2
      fi
      IDENTITY_FILE=$2
      shift 2
      ;;
    --output-dir)
      if (($# < 2)); then
        printf 'ERROR: --output-dir requires a directory path\n' >&2
        exit 2
      fi
      OUTPUT_DIR=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -r "$NODE_AUDIT" ]]; then
  printf 'ERROR: node audit script is not readable: %s\n' "$NODE_AUDIT" >&2
  exit 2
fi
if [[ -n "$IDENTITY_FILE" && ! -r "$IDENTITY_FILE" ]]; then
  printf 'ERROR: SSH identity is not readable: %s\n' "$IDENTITY_FILE" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
chmod 700 "$OUTPUT_DIR"
KNOWN_HOSTS="$OUTPUT_DIR/known_hosts"
: > "$KNOWN_HOSTS"
chmod 600 "$KNOWN_HOSTS"

NODE_NAMES=(zju-k39 zju-k42 zju-k51 zju-k53)
NODE_IPS=(${MARIN_K39_IP} ${MARIN_K42_IP} ${MARIN_K51_IP} ${MARIN_K53_IP})

LOCAL_ADDRESSES=$(hostname -I 2>/dev/null || true)
if [[ -z "$LOCAL_ADDRESSES" ]] && command -v ip >/dev/null 2>&1; then
  LOCAL_ADDRESSES=$(ip -br -4 address 2>/dev/null | awk '{print $3}' | cut -d/ -f1 | tr '\n' ' ')
fi

is_local_ip() {
  local candidate=$1
  local address
  for address in $LOCAL_ADDRESSES; do
    if [[ "$address" == "$candidate" ]]; then
      return 0
    fi
  done
  return 1
}

run_live_probe() {
  echo '### live_training_probe'
  printf 'live_hostname='
  hostname
  printf 'live_gpu_count='
  nvidia-smi -L 2>/dev/null | grep -c '^GPU '
  printf 'live_driver_version='
  nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | sort -u | paste -sd, -
  echo 'live_gpu_inventory_begin'
  nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv,noheader 2>&1 || true
  echo 'live_gpu_inventory_end'
  if [[ -x "${MARIN_ROOT}/envs/marin-v100-jax052/bin/python" ]]; then
    env JAX_PLATFORMS=cuda "${MARIN_ROOT}/envs/marin-v100-jax052/bin/python" -c \
      'import importlib.metadata, jax; print("live_jax_version=" + importlib.metadata.version("jax")); print("live_ray_version=" + importlib.metadata.version("ray")); print("live_jax_devices=" + ",".join(str(x) for x in jax.devices()))' \
      2>&1 || true
  else
    echo 'live_environment=MISSING'
  fi
  echo '### full_node_audit'
  bash "$NODE_AUDIT"
}

REMOTE_PROBE=$(cat <<'EOF'
echo '### live_training_probe'
printf 'live_hostname='
hostname
printf 'live_gpu_count='
nvidia-smi -L 2>/dev/null | grep -c '^GPU '
printf 'live_driver_version='
nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | sort -u | paste -sd, -
echo 'live_gpu_inventory_begin'
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv,noheader 2>&1 || true
echo 'live_gpu_inventory_end'
if [ -x "${MARIN_ROOT}/envs/marin-v100-jax052/bin/python" ]; then
  env JAX_PLATFORMS=cuda "${MARIN_ROOT}/envs/marin-v100-jax052/bin/python" -c 'import importlib.metadata, jax; print("live_jax_version=" + importlib.metadata.version("jax")); print("live_ray_version=" + importlib.metadata.version("ray")); print("live_jax_devices=" + ",".join(str(x) for x in jax.devices()))' 2>&1 || true
else
  echo 'live_environment=MISSING'
fi
echo '### full_node_audit'
bash -s
EOF
)

SSH_OPTIONS=(
  -o ConnectTimeout=10
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=2
  -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile="$KNOWN_HOSTS"
)
if [[ -n "$IDENTITY_FILE" ]]; then
  SSH_OPTIONS+=(-o IdentitiesOnly=yes -i "$IDENTITY_FILE")
fi

overall_status=0

printf 'Output directory: %s\n' "$OUTPUT_DIR"
printf 'Current IPv4 addresses: %s\n' "${LOCAL_ADDRESSES:-UNKNOWN}"

for index in "${!NODE_NAMES[@]}"; do
  node_name=${NODE_NAMES[$index]}
  private_ip=${NODE_IPS[$index]}
  report="$OUTPUT_DIR/$node_name.txt"

  printf '\n[%s] target=%s\n' "$node_name" "$private_ip"

  if is_local_ip "$private_ip"; then
    printf '[%s] auditing locally\n' "$node_name"
    if run_live_probe > "$report" 2>&1; then
      printf '[%s] report saved: %s\n' "$node_name" "$report"
    else
      printf '[%s] local audit returned an error; inspect %s\n' "$node_name" "$report" >&2
      overall_status=1
    fi
    continue
  fi

  scan_file="$OUTPUT_DIR/.${node_name}.keyscan"
  if ! ssh-keyscan -T 5 -t ed25519 "$private_ip" > "$scan_file" 2>/dev/null; then
    printf '[%s] SSH host-key scan failed\n' "$node_name" >&2
    printf 'connection_state=HOST_KEY_SCAN_FAILED\n' > "$report"
    overall_status=1
    continue
  fi
  fingerprint=$(ssh-keygen -lf "$scan_file" -E sha256 2>/dev/null | awk 'NR == 1 {print $2}')
  if [[ "$fingerprint" != "$EXPECTED_ED25519_FINGERPRINT" ]]; then
    printf '[%s] host-key mismatch: expected %s, got %s\n' \
      "$node_name" "$EXPECTED_ED25519_FINGERPRINT" "${fingerprint:-MISSING}" >&2
    printf 'connection_state=HOST_KEY_MISMATCH\nexpected=%s\nactual=%s\n' \
      "$EXPECTED_ED25519_FINGERPRINT" "${fingerprint:-MISSING}" > "$report"
    overall_status=1
    continue
  fi
  cat "$scan_file" >> "$KNOWN_HOSTS"
  rm -f "$scan_file"

  printf '[%s] host key verified; connecting as root\n' "$node_name"
  printf '[%s] SSH may prompt for the remote root password in this terminal.\n' "$node_name"
  if ssh "${SSH_OPTIONS[@]}" root@"$private_ip" "export MARIN_ROOT=$(printf %q "${MARIN_REMOTE_ROOT:-$MARIN_ROOT}"); $REMOTE_PROBE" \
      < "$NODE_AUDIT" > "$report" 2>&1; then
    printf '[%s] report saved: %s\n' "$node_name" "$report"
  else
    status=$?
    printf '[%s] SSH/audit failed with status %s; inspect %s\n' "$node_name" "$status" "$report" >&2
    overall_status=1
  fi
done

printf '\n### Summary\n'
for node_name in "${NODE_NAMES[@]}"; do
  report="$OUTPUT_DIR/$node_name.txt"
  printf '%-9s ' "$node_name"
  if [[ -f "$report" ]]; then
    gpu_count=$(sed -n 's/^live_gpu_count=//p' "$report" | head -n 1)
    driver=$(sed -n 's/^live_driver_version=//p' "$report" | head -n 1)
    if [[ -n "$gpu_count" ]]; then
      printf 'gpus=%s driver=%s report=%s\n' "$gpu_count" "${driver:-UNKNOWN}" "$report"
      if [[ "$gpu_count" != 8 ]]; then
        overall_status=1
      fi
    else
      connection_state=$(sed -n 's/^connection_state=//p' "$report" | head -n 1)
      printf 'gpus=UNKNOWN state=%s report=%s\n' "${connection_state:-AUDIT_FAILED}" "$report"
      overall_status=1
    fi
  else
    printf 'gpus=UNKNOWN state=NO_REPORT\n'
    overall_status=1
  fi
done

printf '\nReports are in: %s\n' "$OUTPUT_DIR"
if ((overall_status != 0)); then
  printf 'RESULT: INCOMPLETE_OR_NOT_8X4\n' >&2
else
  printf 'RESULT: FOUR_NODES_REPORT_8_GPUS_EACH\n'
fi
exit "$overall_status"
