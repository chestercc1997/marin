#!/usr/bin/env python3
"""Render, but never execute, the fixed-port Ray 2.45 cluster commands."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import resolve_cluster_paths, repo_path

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
sys.path.insert(0, str(TOOL_DIR))
from validate_v100_32gpu_cluster import validate_manifest  # noqa: E402


PORTS = {
    "gcs_head": 6379,
    "object_manager_all_nodes": 8076,
    "node_manager_all_nodes": 8077,
    "runtime_env_agent_all_nodes": 8078,
    "dashboard_agent_grpc_all_nodes": 8079,
    "metrics_export_all_nodes": 8080,
    "dashboard_agent_http_all_nodes": 52365,
    "worker_min_all_nodes": 20000,
    "worker_max_all_nodes": 20127,
    "jax_coordinator_head": 29500,
}


def _command(parts: list[str]) -> str:
    return shlex.join(parts)


def _node_command(node: dict[str, Any], coordinator_ip: str, environment: Path, *, head: bool) -> str:
    gpu_ids = ",".join(str(value) for value in node["gpu_ids"])
    ray = str(environment / "bin/ray")
    parts = [
        "env",
        f"CUDA_VISIBLE_DEVICES={gpu_ids}",
        "OMP_NUM_THREADS=1",
        ray,
        "start",
    ]
    if head:
        parts.extend(["--head", f"--port={PORTS['gcs_head']}", "--include-dashboard=false"])
    else:
        parts.append(f"--address={coordinator_ip}:{PORTS['gcs_head']}")
    parts.extend(
        [
            f"--node-ip-address={node['private_ip']}",
            f"--num-gpus={len(node['gpu_ids'])}",
            f"--resources={json.dumps({node['ray_resource']: len(node['gpu_ids'])}, separators=(',', ':'))}",
            f"--object-manager-port={PORTS['object_manager_all_nodes']}",
            f"--node-manager-port={PORTS['node_manager_all_nodes']}",
            f"--runtime-env-agent-port={PORTS['runtime_env_agent_all_nodes']}",
            f"--dashboard-agent-grpc-port={PORTS['dashboard_agent_grpc_all_nodes']}",
            f"--dashboard-agent-listen-port={PORTS['dashboard_agent_http_all_nodes']}",
            f"--metrics-export-port={PORTS['metrics_export_all_nodes']}",
            f"--min-worker-port={PORTS['worker_min_all_nodes']}",
            f"--max-worker-port={PORTS['worker_max_all_nodes']}",
            "--disable-usage-stats",
        ]
    )
    return _command(parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--allow-placeholders", action="store_true")
    parser.add_argument(
        "--environment",
        type=Path,
        default=repo_path('envs/marin-v100-jax052'),
    )
    args = parser.parse_args()
    manifest = resolve_cluster_paths(json.loads(args.manifest.read_text()))
    validation = validate_manifest(manifest, allow_placeholders=args.allow_placeholders)
    if validation["state"] not in ({"READY", "EXAMPLE_READY"} if args.allow_placeholders else {"READY"}):
        raise SystemExit("manifest is not ready: " + "; ".join(validation["failures"]))
    coordinator_ip = next(node["private_ip"] for node in manifest["nodes"] if node["alias"] == "zju-k39")
    nodes = []
    for node in manifest["nodes"]:
        nodes.append(
            {
                "alias": node["alias"],
                "hostname": node["hostname"],
                "private_ip": node["private_ip"],
                "gpu_ids": node["gpu_ids"],
                "ray_resource": node["ray_resource"],
                "role": "head" if node["alias"] == "zju-k39" else "worker",
                "start_command": _node_command(
                    node,
                    coordinator_ip,
                    args.environment,
                    head=node["alias"] == "zju-k39",
                ),
                "status_command": _command([str(args.environment / "bin/ray"), "status"]),
                "stop_command": _command([str(args.environment / "bin/ray"), "stop", "--force"]),
            }
        )
    result = {
        "state": "COMMANDS_RENDERED_NOT_EXECUTED",
        "manifest_sha256": validation["manifest_sha256"],
        "start_order": [node["alias"] for node in nodes],
        "private_bidirectional_ports_required": PORTS,
        "nccl_socket_ports": (
            "NCCL uses kernel ephemeral TCP ports. Prefer permitting all TCP only between the four exact audited "
            "private IPs. Restricting the kernel ephemeral range is a separate host-wide sysctl change and is not "
            "performed by this tool."
        ),
        "security": "Bind and permit cluster traffic only on the verified private training network; never expose it publicly.",
        "nodes": nodes,
        "driver_command_after_all_nodes_ready": _command(
            [
                str(args.environment / "bin/python"),
                str(repo_path('training/tools/run_official_1x_v100_ray32.py')),
                "--manifest",
                str(args.manifest),
                "--execute",
                "--stage",
                "preflight",
                "--ray-address",
                f"{coordinator_ip}:{PORTS['gcs_head']}",
            ]
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
