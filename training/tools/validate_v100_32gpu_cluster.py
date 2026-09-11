#!/usr/bin/env python3
"""Validate and expand the fixed four-node Marin V100 training topology."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import sys
from pathlib import Path
import sys as _path_sys
_path_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marin_paths import resolve_cluster_paths
from typing import Any


EXPECTED_SLOTS = {
    "zju-k39": 8,
    "zju-k42": 8,
    "zju-k51": 8,
    "zju-k53": 8,
}
EXPECTED_WORLD_SIZE = sum(EXPECTED_SLOTS.values())
EXPECTED_SOURCE_COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
EXPECTED_PACKAGES = {
    "jax": "0.5.2",
    "jaxlib": "0.5.1",
    "jax-cuda12-pjrt": "0.5.1",
    "jax-cuda12-plugin": "0.5.1",
    "nvidia-cudnn-cu12": "9.5.1.17",
    "nvidia-nccl-cu12": "2.26.2",
    "ray": "2.45.0",
    "levanter": "1.2.dev1437",
    "haliax": "1.4.dev378",
}
PLACEHOLDER_PREFIXES = ("REQUIRED", "TODO", "CHANGEME")
RESOURCE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
INTERFACE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
DRIVER_RUNTIME_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and value.upper().startswith(PLACEHOLDER_PREFIXES)


def require_absolute_path(value: Any, field: str, failures: list[str]) -> None:
    if not isinstance(value, str) or not value:
        failures.append(f"{field} must be a non-empty string")
    elif not Path(value).is_absolute():
        failures.append(f"{field} must be absolute: {value!r}")


def validate_manifest(manifest: Any, *, allow_placeholders: bool = False) -> dict[str, Any]:
    failures: list[str] = []
    if not isinstance(manifest, dict):
        return {"state": "ERROR", "failures": ["manifest root must be an object"]}

    manifest = resolve_cluster_paths(manifest)

    if manifest.get("schema_version") != 1:
        failures.append("schema_version must equal 1")
    if manifest.get("world_size") != EXPECTED_WORLD_SIZE:
        failures.append(f"world_size must equal {EXPECTED_WORLD_SIZE}")
    allow_duplicate_hostnames = manifest.get("allow_duplicate_hostnames")
    if not isinstance(allow_duplicate_hostnames, bool):
        failures.append("allow_duplicate_hostnames must be boolean")

    coordinator = manifest.get("coordinator")
    if not isinstance(coordinator, dict):
        failures.append("coordinator must be an object")
        coordinator = {}
    coordinator_alias = coordinator.get("alias")
    if coordinator_alias != "zju-k39":
        failures.append("coordinator.alias must equal 'zju-k39'")
    coordinator_port = coordinator.get("port")
    if not isinstance(coordinator_port, int) or isinstance(coordinator_port, bool):
        failures.append("coordinator.port must be an integer")
    elif not 1024 <= coordinator_port <= 65535:
        failures.append("coordinator.port must be between 1024 and 65535")

    network = manifest.get("network")
    if not isinstance(network, dict):
        failures.append("network must be an object")
        network = {}
    training_network = None
    training_cidr = network.get("training_cidr")
    try:
        training_network = ipaddress.ip_network(training_cidr, strict=True)
        if training_network.version != 4 or not training_network.is_private:
            failures.append("network.training_cidr must be a private IPv4 network")
    except (TypeError, ValueError):
        failures.append(f"network.training_cidr is invalid: {training_cidr!r}")
    interface = network.get("interface")
    if not isinstance(interface, str) or not INTERFACE_RE.fullmatch(interface):
        failures.append(f"network.interface is invalid: {interface!r}")
    mtu = network.get("mtu")
    if not isinstance(mtu, int) or isinstance(mtu, bool) or not 1280 <= mtu <= 9216:
        failures.append("network.mtu must be an integer between 1280 and 9216")
    if not isinstance(network.get("disable_ib"), bool):
        failures.append("network.disable_ib must be boolean")

    environment = manifest.get("environment")
    if not isinstance(environment, dict):
        failures.append("environment must be an object")
        environment = {}
    if not re.fullmatch(r"3\.12\.\d+", str(environment.get("python_version", ""))):
        failures.append("environment.python_version must pin Python 3.12.x exactly")
    if environment.get("source_commit") != EXPECTED_SOURCE_COMMIT:
        failures.append(f"environment.source_commit must equal {EXPECTED_SOURCE_COMMIT}")
    for field in ("uv_lock_sha256", "pyproject_sha256"):
        value = environment.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            failures.append(f"environment.{field} must be a lowercase SHA-256")
    require_absolute_path(
        environment.get("runtime_tree_manifest"),
        "environment.runtime_tree_manifest",
        failures,
    )
    for field in ("runtime_tree_manifest_sha256", "runtime_tree_sha256"):
        value = environment.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            failures.append(f"environment.{field} must be a lowercase SHA-256")
    if not isinstance(environment.get("gpu_name_contains"), str) or not environment.get("gpu_name_contains"):
        failures.append("environment.gpu_name_contains must be a non-empty string")
    if environment.get("compute_capability") != "7.0":
        failures.append("environment.compute_capability must equal '7.0' for V100")
    minimum_memory = environment.get("minimum_gpu_memory_mib")
    if not isinstance(minimum_memory, int) or isinstance(minimum_memory, bool) or minimum_memory < 30000:
        failures.append("environment.minimum_gpu_memory_mib must be at least 30000")
    minimum_driver = environment.get("minimum_nvidia_driver_major")
    if not isinstance(minimum_driver, int) or isinstance(minimum_driver, bool) or minimum_driver < 525:
        failures.append("environment.minimum_nvidia_driver_major must be at least 525 for CUDA 12")
    exact_driver = environment.get("nvidia_driver_version")
    if is_placeholder(exact_driver):
        if not allow_placeholders:
            failures.append("environment.nvidia_driver_version is still a placeholder")
    elif not isinstance(exact_driver, str) or not DRIVER_RUNTIME_RE.fullmatch(exact_driver):
        failures.append("environment.nvidia_driver_version must pin an exact x.y.z runtime version")
    elif isinstance(minimum_driver, int) and int(exact_driver.split(".", 1)[0]) < minimum_driver:
        failures.append("environment.nvidia_driver_version is below minimum_nvidia_driver_major")
    packages = environment.get("packages")
    if packages != EXPECTED_PACKAGES:
        failures.append(f"environment.packages must equal the pinned package matrix: {EXPECTED_PACKAGES!r}")

    storage = manifest.get("storage")
    if not isinstance(storage, dict):
        failures.append("storage must be an object")
        storage = {}
    for field in (
        "marin_root",
        "tokenized_root",
        "tokenized_manifest",
        "tokenized_replica_status",
        "checkpoint_root",
    ):
        require_absolute_path(storage.get(field), f"storage.{field}", failures)
    roots = [storage.get(field) for field in ("marin_root", "tokenized_root", "checkpoint_root")]
    if all(isinstance(value, str) for value in roots) and len(set(roots)) != len(roots):
        failures.append("storage roots must be distinct")

    nodes = manifest.get("nodes")
    if not isinstance(nodes, list):
        failures.append("nodes must be an array")
        nodes = []
    aliases = [node.get("alias") for node in nodes if isinstance(node, dict)]
    if aliases != list(EXPECTED_SLOTS):
        failures.append(f"node aliases/order must equal {list(EXPECTED_SLOTS)!r}")

    seen_hostnames: set[str] = set()
    seen_ips: set[str] = set()
    seen_resources: set[str] = set()
    rank_map: list[dict[str, Any]] = []
    next_rank = 0

    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            failures.append(f"nodes[{index}] must be an object")
            continue
        alias = node.get("alias")
        if alias not in EXPECTED_SLOTS:
            failures.append(f"nodes[{index}].alias is unexpected: {alias!r}")
            continue

        hostname = node.get("hostname")
        if not isinstance(hostname, str) or not hostname:
            failures.append(f"{alias}.hostname must be a non-empty string")
        elif is_placeholder(hostname):
            if not allow_placeholders:
                failures.append(f"{alias}.hostname is still a placeholder")
        elif hostname in seen_hostnames and not allow_duplicate_hostnames:
            failures.append(f"duplicate hostname: {hostname}")
        else:
            seen_hostnames.add(hostname)

        private_ip = node.get("private_ip")
        parsed_ip = None
        if is_placeholder(private_ip):
            if not allow_placeholders:
                failures.append(f"{alias}.private_ip is still a placeholder")
        else:
            try:
                parsed_ip = ipaddress.ip_address(private_ip)
                if parsed_ip.version != 4 or not parsed_ip.is_private:
                    failures.append(f"{alias}.private_ip must be private IPv4")
                elif training_network is not None and parsed_ip not in training_network:
                    failures.append(f"{alias}.private_ip {parsed_ip} is outside {training_network}")
                if str(parsed_ip) in seen_ips:
                    failures.append(f"duplicate private_ip: {parsed_ip}")
                seen_ips.add(str(parsed_ip))
            except (TypeError, ValueError):
                failures.append(f"{alias}.private_ip is invalid: {private_ip!r}")

        ray_resource = node.get("ray_resource")
        if not isinstance(ray_resource, str) or not RESOURCE_RE.fullmatch(ray_resource):
            failures.append(f"{alias}.ray_resource is invalid: {ray_resource!r}")
        elif ray_resource in seen_resources:
            failures.append(f"duplicate ray_resource: {ray_resource}")
        else:
            seen_resources.add(ray_resource)

        gpu_ids = node.get("gpu_ids")
        expected_slots = EXPECTED_SLOTS[alias]
        if not isinstance(gpu_ids, list):
            failures.append(f"{alias}.gpu_ids must be an array")
            gpu_ids = []
        if len(gpu_ids) != expected_slots:
            failures.append(f"{alias} must contribute exactly {expected_slots} GPUs")
        if any(not isinstance(gpu_id, int) or isinstance(gpu_id, bool) or gpu_id < 0 for gpu_id in gpu_ids):
            failures.append(f"{alias}.gpu_ids must contain non-negative integers")
        if len(set(gpu_ids)) != len(gpu_ids):
            failures.append(f"{alias}.gpu_ids contains duplicates")

        for local_slot, gpu_id in enumerate(gpu_ids):
            rank_map.append(
                {
                    "rank": next_rank,
                    "alias": alias,
                    "hostname": hostname,
                    "private_ip": private_ip,
                    "ray_resource": ray_resource,
                    "local_slot": local_slot,
                    "configured_gpu_id": gpu_id,
                }
            )
            next_rank += 1

    if next_rank != EXPECTED_WORLD_SIZE:
        failures.append(f"expanded rank count is {next_rank}, expected {EXPECTED_WORLD_SIZE}")
    if [entry["rank"] for entry in rank_map] != list(range(len(rank_map))):
        failures.append("expanded ranks are not dense and zero-based")

    coordinator_node = next((node for node in nodes if isinstance(node, dict) and node.get("alias") == coordinator_alias), None)
    coordinator_ip = coordinator_node.get("private_ip") if coordinator_node else None
    if is_placeholder(coordinator_ip) and not allow_placeholders:
        failures.append("coordinator private IP is unresolved")

    return {
        "state": ("EXAMPLE_READY" if allow_placeholders else "READY") if not failures else "ERROR",
        "schema_version": manifest.get("schema_version"),
        "manifest_sha256": canonical_sha256(manifest),
        "world_size": next_rank,
        "coordinator_address": (
            f"{coordinator_ip}:{coordinator_port}"
            if coordinator_ip is not None and isinstance(coordinator_port, int)
            else None
        ),
        "rank_map": rank_map,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Validate the checked-in example structure without declaring it launch-ready.",
    )
    args = parser.parse_args()

    try:
        manifest = json.loads(args.manifest.read_text())
    except (OSError, json.JSONDecodeError) as error:
        print(json.dumps({"state": "ERROR", "failures": [str(error)]}, indent=2))
        return 2

    result = validate_manifest(manifest, allow_placeholders=args.allow_placeholders)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] in {"READY", "EXAMPLE_READY"} else 2


if __name__ == "__main__":
    sys.exit(main())
