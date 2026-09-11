#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
# Read-only inventory for one prospective Marin V100 worker.
# This script performs no network probes and changes no system state.

set -u

section() {
  printf '\n### %s\n' "$1"
}

run_if_present() {
  local command_name=$1
  shift
  if command -v "$command_name" >/dev/null 2>&1; then
    "$command_name" "$@" 2>&1 || true
  else
    printf 'MISSING: %s\n' "$command_name"
  fi
}

section identity
printf 'audit_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'hostname=%s\n' "$(hostname)"
printf 'kernel=%s\n' "$(uname -srmo)"
if [ -r /etc/os-release ]; then
  grep -E '^(ID|VERSION_ID|PRETTY_NAME)=' /etc/os-release || true
fi
printf 'uid=%s\n' "$(id -u)"
printf 'gid=%s\n' "$(id -g)"
run_if_present timedatectl show -p NTPSynchronized -p Timezone --value

section cpu_memory
run_if_present lscpu
run_if_present free -h

section gpu_pci
if command -v lspci >/dev/null 2>&1; then
  lspci -nn | grep -Ei 'NVIDIA|3D controller|VGA compatible controller' || true
else
  printf 'MISSING: lspci\n'
fi

section gpu_driver
printf 'nvidia_smi_path=%s\n' "$(command -v nvidia-smi 2>/dev/null || printf MISSING)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version,compute_cap,pci.bus_id \
    --format=csv,noheader 2>&1 || true
  nvidia-smi topo -m 2>&1 || true
fi
if command -v lsmod >/dev/null 2>&1; then
  lsmod | grep -E '^(nvidia|nouveau)' || true
fi
for device in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia0; do
  if [ -e "$device" ]; then
    ls -l "$device"
  else
    printf 'MISSING: %s\n' "$device"
  fi
done
printf 'boot_mode=%s\n' "$([ -d /sys/firmware/efi ] && printf UEFI || printf BIOS_OR_EFI_NOT_EXPOSED)"
if command -v mokutil >/dev/null 2>&1; then
  mokutil --sb-state 2>&1 || true
else
  printf 'MISSING: mokutil (Secure Boot state unproven)\n'
fi
printf 'running_kernel=%s\n' "$(uname -r)"
if command -v dpkg-query >/dev/null 2>&1; then
  dpkg-query -W -f='${Package}\t${Status}\t${Version}\n' \
    "linux-headers-$(uname -r)" dkms 2>/dev/null || true
fi
if command -v apt-cache >/dev/null 2>&1; then
  apt-cache policy nvidia-driver-550-server 2>&1 || true
fi

section cuda_runtime
run_if_present nvcc --version
if command -v ldconfig >/dev/null 2>&1; then
  ldconfig -p 2>/dev/null | grep -E 'libcuda\.so|libnccl\.so|libcudnn\.so' || true
fi

section network
run_if_present ip -br link
run_if_present ip -br -4 address
run_if_present ip -4 route
for interface_path in /sys/class/net/*; do
  interface=${interface_path##*/}
  [ "$interface" = lo ] && continue
  printf 'interface=%s state=%s mtu=%s speed_mbps=%s\n' \
    "$interface" \
    "$(cat "$interface_path/operstate" 2>/dev/null || printf unknown)" \
    "$(cat "$interface_path/mtu" 2>/dev/null || printf unknown)" \
    "$(cat "$interface_path/speed" 2>/dev/null || printf unknown)"
done
if command -v lspci >/dev/null 2>&1; then
  lspci -nn | grep -Ei 'Ethernet|Network|InfiniBand|Mellanox' || true
fi
run_if_present rdma link
run_if_present ibv_devinfo
printf 'iperf3=%s\n' "$(command -v iperf3 2>/dev/null || printf MISSING)"

section storage
run_if_present df -hT "$MARIN_ROOT" "$MARIN_ROOT"
run_if_present findmnt -T ${MARIN_ROOT}
printf 'nfs_server=%s\n' "$(command -v exportfs 2>/dev/null || printf MISSING)"
printf 'nfs_client=%s\n' "$(command -v mount.nfs 2>/dev/null || printf MISSING)"
for path in "$MARIN_ROOT/data" "$MARIN_ROOT/data/tokenized" "$MARIN_ROOT/training/runs"; do
  if [ -e "$path" ]; then
    printf 'path_present=%s\n' "$path"
  else
    printf 'path_missing=%s\n' "$path"
  fi
done

section scheduler_launcher
for command_name in slurmd srun mpirun orted munge; do
  printf '%s=%s\n' "$command_name" "$(command -v "$command_name" 2>/dev/null || printf MISSING)"
done

section marin_environment
printf 'workspace_commit=%s\n' "$(git -C ${MARIN_ROOT} rev-parse HEAD 2>/dev/null || printf MISSING)"
source_root=${MARIN_ROOT}/code/marin-97cfef3590679c41908f5b9432d853b0228aac8c
runtime_root=${source_root}-runtime
runtime_manifest=${MARIN_ROOT}/training/manifests/V100_RUNTIME_TREE_MANIFEST.json
runtime_verifier=${MARIN_ROOT}/training/tools/verify_v100_runtime_tree.py
printf 'frozen_source_pin=%s\n' "$(cat "$source_root/PINNED_COMMIT" 2>/dev/null || printf MISSING)"
printf 'runtime_source_pin=%s\n' "$(cat "$runtime_root/PINNED_COMMIT" 2>/dev/null || printf MISSING)"
if [ -f "$source_root/uv.lock" ] && [ -f "$runtime_root/uv.lock" ]; then
  sha256sum \
    "$source_root/uv.lock" \
    "$source_root/pyproject.toml" \
    "$runtime_root/uv.lock" \
    "$runtime_root/pyproject.toml"
else
  printf 'MISSING: pinned Marin source/runtime lock\n'
fi
if [ -f "$runtime_manifest" ]; then
  sha256sum "$runtime_manifest"
else
  printf 'MISSING: %s\n' "$runtime_manifest"
fi
if command -v python3 >/dev/null 2>&1 && \
   [ -f "$runtime_verifier" ] && \
   [ -d "$runtime_root" ] && \
   [ -f "$runtime_manifest" ]; then
  python3 "$runtime_verifier" \
    --root "$runtime_root" \
    --manifest "$runtime_manifest" \
    --verify 2>&1 || true
else
  printf 'MISSING: runtime tree verifier prerequisites\n'
fi

python_path=${MARIN_ROOT}/envs/marin-v100-jax052/bin/python
if [ -x "$python_path" ]; then
  "$python_path" - <<'PY' 2>&1 || true
import importlib.metadata
import json
import sys

packages = [
    "jax",
    "jaxlib",
    "jax-cuda12-pjrt",
    "jax-cuda12-plugin",
    "levanter",
    "haliax",
    "ray",
    "nvidia-cudnn-cu12",
    "nvidia-nccl-cu12",
]
versions = {}
for package in packages:
    try:
        versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        versions[package] = "MISSING"

print(json.dumps({"python": sys.version, "packages": versions}, sort_keys=True))
PY
else
  printf 'MISSING: %s\n' "$python_path"
fi

section end
printf 'audit_complete=true\n'
