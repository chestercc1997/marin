#!/usr/bin/env python3
"""Render, but never execute, the reviewed four-node V100 infrastructure rollout.

The output is an approval artifact.  It intentionally contains mutation and
rollback commands, but this program never connects to another host, installs a
package, edits a system file, starts a service, mounts storage, or reboots.
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import resolve_cluster_paths, repo_path, checkpoint_path

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOL_DIR))

from validate_v100_32gpu_cluster import validate_manifest  # noqa: E402


DRIVER_PACKAGE = "nvidia-driver-550-server"
DRIVER_PLACEHOLDER = "REQUIRED_COMMON_VERSION_AFTER_APT_REFRESH"
NFS_PACKAGE_PLACEHOLDER = "REQUIRED_COMMON_VERSION_AFTER_APT_REFRESH"
DRIVER_VERSION_RE = re.compile(r"^550\.[0-9.]+-[0-9A-Za-z.+:~]+$")
NFS_VERSION_RE = re.compile(r"^[0-9]+:[0-9A-Za-z.+:~_-]+$")
CHECKPOINT_EXPORT = Path("/srv/marin-checkpoints-export")
CHECKPOINT_MOUNT = checkpoint_path('')
ENVIRONMENT = repo_path('envs/marin-v100-jax052')
NOUVEAU_POLICY = Path("/etc/modprobe.d/marin-v100-disable-nouveau.conf")
NOUVEAU_POLICY_CONTENT = "blacklist nouveau\noptions nouveau modeset=0\n"


def _command(parts: list[str]) -> str:
    return shlex.join(parts)


def _validate_version(value: str, pattern: re.Pattern[str], label: str, allow_placeholders: bool) -> None:
    if value.startswith("REQUIRED") and allow_placeholders:
        return
    if not pattern.fullmatch(value):
        raise ValueError(f"{label} is not an exact supported version: {value!r}")


def _driver_commands(node: dict[str, Any], driver_version: str) -> dict[str, Any]:
    expected_gpu_count = len(node["gpu_ids"])
    return {
        "reviewed_file_content": {str(NOUVEAU_POLICY): NOUVEAU_POLICY_CONTENT},
        "preflight_read_only": [
            "test \"$(. /etc/os-release; printf '%s' \"$VERSION_ID\")\" = 22.04",
            "test -d /usr/src/linux-headers-$(uname -r)",
            _command(["apt-cache", "policy", DRIVER_PACKAGE]),
            (
                "test \"$(apt-cache policy "
                f"{DRIVER_PACKAGE} | awk '/Candidate:/ {{print $2}}')\" = {shlex.quote(driver_version)}"
            ),
            "test \"$(lspci -Dnnd 10de: | wc -l)\" -ge " + str(expected_gpu_count),
            "if test -d /sys/firmware/efi; then command -v mokutil >/dev/null && mokutil --sb-state; fi",
            "dpkg-query -W -f='${Package}\\t${Status}\\t${Version}\\n' 'nvidia-*' 2>/dev/null || true",
            "lsmod | awk '$1 == \"nouveau\" || $1 ~ /^nvidia/ {print}'",
        ],
        "mutation_requires_driver_phase_approval": [
            "apt-get update",
            (
                "test \"$(apt-cache policy "
                f"{DRIVER_PACKAGE} | awk '/Candidate:/ {{print $2}}')\" = {shlex.quote(driver_version)}"
            ),
            f"apt-get install --yes linux-headers-$(uname -r) {DRIVER_PACKAGE}={shlex.quote(driver_version)}",
            _command(["apt-mark", "hold", DRIVER_PACKAGE]),
            f"install the reviewed {NOUVEAU_POLICY} atomically as root:root mode 0644",
            _command(["update-initramfs", "-u"]),
            "systemctl reboot",
        ],
        "post_reboot_read_only": [
            "test -z \"$(lsmod | awk '$1 == \\\"nouveau\\\" {print}')\"",
            "test -n \"$(lsmod | awk '$1 == \\\"nvidia\\\" {print}')\"",
            "nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version,compute_cap,pci.bus_id --format=csv,noheader",
            "test \"$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)\" -ge "
            + str(expected_gpu_count),
            "test \"$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u)\" = 7.0",
            "journalctl -b -k --no-pager | tail -n 300",
        ],
        "rollback_only_if_this_phase_fails_and_no_gpu_job_is_running": [
            _command(["apt-mark", "unhold", DRIVER_PACKAGE]),
            _command(["apt-get", "remove", "--purge", "--yes", DRIVER_PACKAGE]),
            f"remove only {NOUVEAU_POLICY} after verifying it still matches the reviewed content",
            _command(["update-initramfs", "-u"]),
            "systemctl reboot",
            "lsmod | awk '$1 == \"nouveau\" || $1 ~ /^nvidia/ {print}'",
        ],
    }


def _environment_commands(alias: str, driver_runtime_version: str) -> dict[str, list[str]]:
    bootstrap = shlex.quote(str(repo_path('training/tools/bootstrap_v100_environment.sh')))
    invocation = (
        f"{bootstrap} --node-alias {alias} "
        f"--expected-driver-version {driver_runtime_version}"
    )
    return {
        "preflight_read_only": [f"{invocation} --plan"],
        "mutation_requires_environment_phase_approval": [f"{invocation} --execute"],
        "postflight_read_only": [
            f"{shlex.quote(str(repo_path('tools/uv-0.12.3/uv')))} pip check --python {shlex.quote(str(ENVIRONMENT / 'bin/python'))}",
            (
                f"CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda {ENVIRONMENT}/bin/python -c "
                "'import jax; print(jax.__version__, jax.devices())'"
            ),
        ],
        "rollback_preserves_download_cache": [
            f"move {ENVIRONMENT} to a dated quarantine path; do not delete the shared uv cache",
        ],
    }


def _nfs_contract(
    manifest: dict[str, Any], nfs_version: str, anonymous_id: int
) -> dict[str, Any]:
    nodes = manifest["nodes"]
    head = next(node for node in nodes if node["alias"] == "zju-k39")
    client_options = "vers=4.2,hard,timeo=600,retrans=2,rsize=1048576,wsize=1048576,noatime"
    export_clients = []
    for node in nodes:
        ip = node["private_ip"]
        export_clients.append(
            f"{ip}(rw,sync,no_subtree_check,all_squash,anonuid={anonymous_id},anongid={anonymous_id})"
        )
    export_line = f"{CHECKPOINT_EXPORT} " + " ".join(export_clients)
    fstab_line = f"{head['private_ip']}:{CHECKPOINT_EXPORT} {CHECKPOINT_MOUNT} nfs4 {client_options},_netdev 0 0"
    server = {
        "alias": "zju-k39",
        "preflight_read_only": [
            f"getent passwd {anonymous_id} || true",
            f"getent group {anonymous_id} || true",
            f"findmnt -T {CHECKPOINT_EXPORT} || true",
            "apt-cache policy nfs-kernel-server nfs-common",
            f"ss -lntup | awk '$5 ~ /:2049$/ {{print}}'",
        ],
        "reviewed_file_content": {
            "/etc/exports.d/marin-checkpoints.exports": export_line,
            "/etc/fstab append_once": fstab_line,
        },
        "mutation_requires_storage_phase_approval": [
            _command(["apt-get", "install", "--yes", f"nfs-kernel-server={nfs_version}", f"nfs-common={nfs_version}"]),
            f"groupadd --system --gid {anonymous_id} marinckpt  # only if this GID is free",
            (
                f"useradd --system --uid {anonymous_id} --gid {anonymous_id} --home-dir /nonexistent "
                "--shell /usr/sbin/nologin marinckpt  # only if this UID is free"
            ),
            f"install -d -o {anonymous_id} -g {anonymous_id} -m 2770 {CHECKPOINT_EXPORT}",
            "install the reviewed exports file atomically, then run exportfs -rav",
            "systemctl enable --now nfs-server",
            f"install -d -m 0755 {CHECKPOINT_MOUNT}",
            "append the reviewed fstab line exactly once",
            f"mount {CHECKPOINT_MOUNT}",
        ],
        "postflight_read_only": [
            "exportfs -v",
            f"findmnt -T {CHECKPOINT_MOUNT} -o SOURCE,TARGET,FSTYPE,OPTIONS",
            f"stat -c '%u:%g %a %n' {CHECKPOINT_EXPORT} {CHECKPOINT_MOUNT}",
        ],
        "rollback_only_after_ray_and_training_are_stopped": [
            f"umount {CHECKPOINT_MOUNT}",
            "remove only the reviewed fstab line and reviewed exports file",
            "exportfs -rav",
            "systemctl disable --now nfs-server",
            "retain the checkpoint export directory and its contents for recovery",
        ],
    }
    clients = []
    for node in nodes:
        if node["alias"] == "zju-k39":
            continue
        clients.append(
            {
                "alias": node["alias"],
                "private_ip": node["private_ip"],
                "reviewed_fstab_line": fstab_line,
                "preflight_read_only": [
                    "apt-cache policy nfs-common",
                    f"findmnt -T {CHECKPOINT_MOUNT} || true",
                    f"timeout 5 bash -c '</dev/tcp/{head['private_ip']}/2049'",
                ],
                "mutation_requires_storage_phase_approval": [
                    _command(["apt-get", "install", "--yes", f"nfs-common={nfs_version}"]),
                    f"install -d -m 0755 {CHECKPOINT_MOUNT}",
                    "append the reviewed fstab line exactly once",
                    f"mount {CHECKPOINT_MOUNT}",
                ],
                "postflight_read_only": [
                    f"findmnt -T {CHECKPOINT_MOUNT} -o SOURCE,TARGET,FSTYPE,OPTIONS",
                    f"stat -c '%u:%g %a %n' {CHECKPOINT_MOUNT}",
                ],
                "rollback_only_after_ray_and_training_are_stopped": [
                    f"umount {CHECKPOINT_MOUNT}",
                    "remove only the reviewed fstab line",
                ],
            }
        )
    return {
        "server": server,
        "clients_in_sequential_order": clients,
        "security_boundary": (
            "NFS TCP/2049 and all Ray/JAX/NCCL traffic must remain on the exact four private IPs. "
            "No firewall command is rendered; first test existing private reachability, then obtain separate "
            "network-owner approval if a rule change is actually required."
        ),
        "shared_path_acceptance": (
            f"{shlex.quote(str(repo_path('training/tools/run_official_1x_v100_ray32.py')))} --stage checkpoint_io "
            "must pass at 2-node, 16-GPU, and 32-GPU scopes before training."
        ),
    }


def build_rollout(
    manifest: dict[str, Any],
    validation: dict[str, Any],
    *,
    driver_version: str,
    nfs_version: str,
    anonymous_id: int,
) -> dict[str, Any]:
    driver_runtime_version = (
        "REQUIRED_COMMON_DRIVER_RUNTIME_VERSION"
        if driver_version.startswith("REQUIRED")
        else driver_version.split("-", 1)[0]
    )
    return {
        "state": "COMMANDS_RENDERED_NOT_EXECUTED",
        "manifest_sha256": validation["manifest_sha256"],
        "manifest_validation_state": validation["state"],
        "authorization_required_before_each_mutation_phase": True,
        "execution_model": (
            "Run locally on each named workstation, or through one previously verified private management "
            "connection at a time. Never use public gateway hairpin SSH and never fan out."
        ),
        "stop_conditions": [
            "candidate package version differs on any node",
            "Secure Boot is enabled or cannot be handled through the approved platform workflow",
            "the first node fails to return after reboot",
            "Nouveau remains loaded or any V100 is missing after reboot",
            "a package, kernel, interface, private IP, MTU, UID/GID, or export assumption differs",
        ],
        "driver_rollout_order": [
            {
                "alias": node["alias"],
                "private_ip": node["private_ip"],
                "expected_training_gpu_count": len(node["gpu_ids"]),
                **_driver_commands(node, driver_version),
            }
            for node in manifest["nodes"]
        ],
        "environment_rollout_order": [
            {
                "alias": node["alias"],
                "private_ip": node["private_ip"],
                **_environment_commands(node["alias"], driver_runtime_version),
            }
            for node in manifest["nodes"]
        ],
        "checkpoint_nfs": _nfs_contract(manifest, nfs_version, anonymous_id),
        "network_policy": {
            "interface": manifest["network"]["interface"],
            "mtu": manifest["network"]["mtu"],
            "allowed_peers_only": [node["private_ip"] for node in manifest["nodes"]],
            "rdma": "disabled until every node proves the same RDMA fabric",
            "host_firewall_changes_rendered": False,
            "public_exposure_allowed": False,
        },
        "package_contract": {
            "driver": {
                "package": DRIVER_PACKAGE,
                "package_version": driver_version,
                "runtime_version": driver_runtime_version,
            },
            "nfs_server": {"package": "nfs-kernel-server", "version": nfs_version},
            "nfs_client": {"package": "nfs-common", "version": nfs_version},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--driver-version", default=DRIVER_PLACEHOLDER)
    parser.add_argument("--nfs-version", default=NFS_PACKAGE_PLACEHOLDER)
    parser.add_argument("--nfs-anonymous-id", type=int, default=29999)
    parser.add_argument("--allow-placeholders", action="store_true")
    args = parser.parse_args()
    if not 10000 <= args.nfs_anonymous_id <= 60000:
        parser.error("--nfs-anonymous-id must be between 10000 and 60000")
    try:
        _validate_version(args.driver_version, DRIVER_VERSION_RE, "driver version", args.allow_placeholders)
        _validate_version(args.nfs_version, NFS_VERSION_RE, "NFS package version", args.allow_placeholders)
        manifest = resolve_cluster_paths(json.loads(args.manifest.read_text()))
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    validation = validate_manifest(manifest, allow_placeholders=args.allow_placeholders)
    valid_states = {"READY", "EXAMPLE_READY"} if args.allow_placeholders else {"READY"}
    if validation["state"] not in valid_states:
        parser.error("manifest is not ready: " + "; ".join(validation["failures"]))
    result = build_rollout(
        manifest,
        validation,
        driver_version=args.driver_version,
        nfs_version=args.nfs_version,
        anonymous_id=args.nfs_anonymous_id,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
