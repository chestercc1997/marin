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

# Idempotently configure the private NFSv4.2 checkpoint path for the four-node
# V100 cluster. This script contains no credentials and never changes NVIDIA
# drivers, CUDA, Python, Ray, or the tokenized data replicas.

PACKAGE_VERSION=1:2.6.1-1ubuntu1.2
SERVER_ALIAS=zju-k39
SERVER_IP=${MARIN_K39_IP}
EXPORT_ROOT=/srv/marin-checkpoints-export
MOUNT_ROOT=${MARIN_CHECKPOINT_ROOT}
ANON_ID=29999
EXPORTS_FILE=/etc/exports.d/marin-checkpoints.exports
NFSD_FILE=/etc/nfs.conf.d/marin-v100-private.conf
RPCBIND_SOCKET_OVERRIDE=/etc/systemd/system/rpcbind.socket.d/marin-loopback-only.conf
RPCBIND_SERVICE_OVERRIDE=/etc/systemd/system/rpcbind.service.d/marin-loopback-only.conf
FSTAB_LINE="${SERVER_IP}:${EXPORT_ROOT} ${MOUNT_ROOT} nfs4 vers=4.2,hard,timeo=600,retrans=2,rsize=1048576,wsize=1048576,noatime,_netdev 0 0"
EXPORT_LINE="${EXPORT_ROOT} ${MARIN_K39_IP}(rw,sync,no_subtree_check,all_squash,anonuid=${ANON_ID},anongid=${ANON_ID}) ${MARIN_K42_IP}(rw,sync,no_subtree_check,all_squash,anonuid=${ANON_ID},anongid=${ANON_ID}) ${MARIN_K51_IP}(rw,sync,no_subtree_check,all_squash,anonuid=${ANON_ID},anongid=${ANON_ID}) ${MARIN_K53_IP}(rw,sync,no_subtree_check,all_squash,anonuid=${ANON_ID},anongid=${ANON_ID})"

ROLE=
NODE_ALIAS=

usage() {
  printf 'Usage: %s --role server|client --node-alias zju-k39|zju-k42|zju-k51|zju-k53\n' "$0" >&2
}

while (($#)); do
  case "$1" in
    --role)
      ROLE=${2:-}
      shift 2
      ;;
    --node-alias)
      NODE_ALIAS=${2:-}
      shift 2
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

case "$NODE_ALIAS" in
  zju-k39) NODE_IP=${MARIN_K39_IP} ;;
  zju-k42) NODE_IP=${MARIN_K42_IP} ;;
  zju-k51) NODE_IP=${MARIN_K51_IP} ;;
  zju-k53) NODE_IP=${MARIN_K53_IP} ;;
  *) usage; exit 2 ;;
esac
if [[ "$ROLE" != server && "$ROLE" != client ]]; then
  usage
  exit 2
fi
if [[ "$ROLE" == server && "$NODE_ALIAS" != "$SERVER_ALIAS" ]]; then
  printf 'Server role is restricted to %s.\n' "$SERVER_ALIAS" >&2
  exit 2
fi
if [[ "$ROLE" == client && "$NODE_ALIAS" == "$SERVER_ALIAS" ]]; then
  printf '%s must use the server role.\n' "$SERVER_ALIAS" >&2
  exit 2
fi
if ((EUID != 0)); then
  printf 'This script must run as root.\n' >&2
  exit 2
fi
if ! ip -o -4 address show dev eth0 | awk '{print $4}' | cut -d/ -f1 | grep -Fxq "$NODE_IP"; then
  printf 'Node identity mismatch: %s does not own %s on eth0.\n' "$NODE_ALIAS" "$NODE_IP" >&2
  exit 2
fi

candidate() {
  apt-cache policy "$1" | awk '/Candidate:/ {print $2; exit}'
}

if [[ "$(candidate nfs-common)" != "$PACKAGE_VERSION" ]]; then
  printf 'nfs-common candidate is not the pinned version %s.\n' "$PACKAGE_VERSION" >&2
  exit 1
fi
if [[ "$ROLE" == server && "$(candidate nfs-kernel-server)" != "$PACKAGE_VERSION" ]]; then
  printf 'nfs-kernel-server candidate is not the pinned version %s.\n' "$PACKAGE_VERSION" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
if [[ "$ROLE" == server ]]; then
  apt-get install --yes "nfs-common=$PACKAGE_VERSION" "nfs-kernel-server=$PACKAGE_VERSION"
else
  apt-get install --yes "nfs-common=$PACKAGE_VERSION"
fi

install_exact() {
  local destination=$1
  local mode=$2
  local content=$3
  local temporary
  temporary=$(mktemp)
  printf '%s\n' "$content" >"$temporary"
  if [[ -e "$destination" ]] && ! cmp -s "$temporary" "$destination"; then
    cp -a "$destination" "${destination}.marin-backup-$(date -u +%Y%m%dT%H%M%SZ)"
  fi
  install -D -o root -g root -m "$mode" "$temporary" "$destination"
  rm -f "$temporary"
}

restrict_rpcbind_to_loopback() {
  install_exact "$RPCBIND_SOCKET_OVERRIDE" 0644 "[Socket]
ListenStream=
ListenDatagram=
ListenStream=/run/rpcbind.sock
ListenStream=127.0.0.1:111
ListenDatagram=127.0.0.1:111"
  install_exact "$RPCBIND_SERVICE_OVERRIDE" 0644 "[Service]
Environment=\"OPTIONS=-w -h 127.0.0.1\"
RestrictAddressFamilies=AF_UNIX AF_INET"
  systemctl daemon-reload
  systemctl stop rpcbind.service rpcbind.socket
  systemctl start rpcbind.socket rpcbind.service
  if ss -H -lntup | grep -Eq '(0\.0\.0\.0|\[::\]|\*):111 '; then
    printf 'rpcbind unexpectedly has a wildcard port 111 listener.\n' >&2
    exit 1
  fi
  if ! ss -H -lntup | grep -Eq '127\.0\.0\.1:111 ' ; then
    printf 'rpcbind has no loopback port 111 listener.\n' >&2
    exit 1
  fi
}

append_fstab_once() {
  local count
  count=$(grep -Fxc "$FSTAB_LINE" /etc/fstab || true)
  if ((count > 1)); then
    printf 'Duplicate reviewed checkpoint lines in /etc/fstab.\n' >&2
    exit 1
  fi
  if awk -v mountpoint="$MOUNT_ROOT" '$2 == mountpoint {found=1} END {exit !found}' /etc/fstab && ((count == 0)); then
    printf 'A conflicting %s entry already exists in /etc/fstab.\n' "$MOUNT_ROOT" >&2
    exit 1
  fi
  if ((count == 0)); then
    cp -a /etc/fstab "/etc/fstab.marin-backup-$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s\n' "$FSTAB_LINE" >>/etc/fstab
  fi
}

if ! findmnt -rn --mountpoint "$MOUNT_ROOT" >/dev/null; then
  install -d -o root -g root -m 0755 "$MOUNT_ROOT"
fi
restrict_rpcbind_to_loopback
append_fstab_once

if [[ "$ROLE" == server ]]; then
  if getent group "$ANON_ID" >/dev/null && ! getent group marinckpt >/dev/null; then
    printf 'GID %s is already assigned to another group.\n' "$ANON_ID" >&2
    exit 1
  fi
  if ! getent group marinckpt >/dev/null; then
    groupadd --system --gid "$ANON_ID" marinckpt
  fi
  if [[ "$(getent group marinckpt | cut -d: -f3)" != "$ANON_ID" ]]; then
    printf 'marinckpt group does not have GID %s.\n' "$ANON_ID" >&2
    exit 1
  fi
  if getent passwd "$ANON_ID" >/dev/null && ! getent passwd marinckpt >/dev/null; then
    printf 'UID %s is already assigned to another user.\n' "$ANON_ID" >&2
    exit 1
  fi
  if ! getent passwd marinckpt >/dev/null; then
    useradd --system --uid "$ANON_ID" --gid "$ANON_ID" --home-dir /nonexistent --shell /usr/sbin/nologin marinckpt
  fi
  if [[ "$(getent passwd marinckpt | cut -d: -f3)" != "$ANON_ID" || "$(getent passwd marinckpt | cut -d: -f4)" != "$ANON_ID" ]]; then
    printf 'marinckpt user does not have UID:GID %s:%s.\n' "$ANON_ID" "$ANON_ID" >&2
    exit 1
  fi

  install -d -o "$ANON_ID" -g "$ANON_ID" -m 2770 "$EXPORT_ROOT"
  install -d -o "$ANON_ID" -g "$ANON_ID" -m 2770 \
    "$EXPORT_ROOT/official_1x_v100_fp16" \
    "$EXPORT_ROOT/official_1x_v100_fp16/130m"
  install_exact "$EXPORTS_FILE" 0644 "$EXPORT_LINE"
  install_exact "$NFSD_FILE" 0644 "[nfsd]
host=${SERVER_IP}
vers3=n
vers4=y
vers4.0=n
vers4.1=n
vers4.2=y"
  exportfs -rav
  systemctl enable nfs-server
  systemctl restart nfs-server

  if ! ss -H -lnt '( sport = :2049 )' | awk '{print $4}' | grep -Eq "^${SERVER_IP}:2049$"; then
    printf 'NFS is not listening on the required private endpoint %s:2049.\n' "$SERVER_IP" >&2
    ss -H -lnt '( sport = :2049 )' >&2 || true
    exit 1
  fi
  if ss -H -lnt '( sport = :2049 )' | awk '{print $4}' | grep -Eq '^(0\.0\.0\.0|\[::\]|\*):2049$'; then
    printf 'NFS unexpectedly has a wildcard TCP/2049 listener.\n' >&2
    exit 1
  fi
else
  timeout 5 bash -c "</dev/tcp/${SERVER_IP}/2049"
fi

if findmnt -rn --mountpoint "$MOUNT_ROOT" >/dev/null; then
  if [[ "$(findmnt -rn --mountpoint "$MOUNT_ROOT" -o SOURCE)" != "${SERVER_IP}:${EXPORT_ROOT}" ]]; then
    printf '%s is mounted from an unexpected source.\n' "$MOUNT_ROOT" >&2
    exit 1
  fi
else
  mount "$MOUNT_ROOT"
fi

findmnt -T "$MOUNT_ROOT" -o SOURCE,TARGET,FSTYPE,OPTIONS
stat -c '%u:%g %a %n' "$MOUNT_ROOT"
printf 'CHECKPOINT_NFS_READY alias=%s role=%s version=%s\n' "$NODE_ALIAS" "$ROLE" "$PACKAGE_VERSION"
