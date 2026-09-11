#!/usr/bin/env python3
"""Restart the fixed four-node V100 Ray cluster from any live cluster node.

The restart commands are launched in detached process sessions before the old
Ray cluster is stopped, so they survive the death of the Ray workers that
dispatch them.
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import cluster_value, repo_path

import argparse
import json
import os
import shlex
import socket
import subprocess
import time
from pathlib import Path

import ray


RAY = str(repo_path('envs/marin-v100-jax052/bin/ray'))
HEAD_IP = cluster_value('zju-k39')
DEFAULT_CLUSTER_ID = "a19c508ad7b8b6a3515c7d583c6b753514083a8906cad2a1fdd795a4"
NODES = {
    cluster_value('zju-k39'): "zju_k39",
    cluster_value('zju-k42'): "zju_k42",
    cluster_value('zju-k51'): "zju_k51",
    cluster_value('zju-k53'): "zju_k53",
}
LOG_DIR = repo_path('training/logs')


def ray_start_command(ip: str, resource: str) -> str:
    command = [
        "env",
        "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7",
        "OMP_NUM_THREADS=1",
        RAY,
        "start",
    ]
    if ip == HEAD_IP:
        command += ["--head", "--port=6379", "--include-dashboard=false"]
    else:
        command += [f"--address={HEAD_IP}:6379"]
    command += [
        f"--node-ip-address={ip}",
        "--num-gpus=8",
        f"--resources={json.dumps({resource: 8}, separators=(',', ':'))}",
        "--object-manager-port=8076",
        "--node-manager-port=8077",
        "--runtime-env-agent-port=8078",
        "--dashboard-agent-grpc-port=8079",
        "--dashboard-agent-listen-port=52365",
        "--metrics-export-port=8080",
        "--min-worker-port=20000",
        "--max-worker-port=20127",
        "--disable-usage-stats",
    ]
    return shlex.join(command)


@ray.remote(num_cpus=0)
def schedule_restart(ip: str, resource: str, run_id: str) -> dict[str, object]:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((HEAD_IP, 6379))
        actual_ip = probe.getsockname()[0]
    if actual_ip != ip:
        raise RuntimeError(f"scheduled on {actual_ip}, expected {ip}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"ray_restart_{resource}_{run_id}.log"
    marker = Path(f"/tmp/marin_ray_restart_{run_id}.scheduled")
    try:
        marker_fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return {
            "ip": ip,
            "actual_ip": actual_ip,
            "resource": resource,
            "already_scheduled": True,
            "log": str(log_path),
        }
    else:
        os.close(marker_fd)
    stop_delay = 8 if ip == HEAD_IP else 2
    start_delay = 8 if ip == HEAD_IP else 18
    command = f"""
exec >> {shlex.quote(str(log_path))} 2>&1
set -euxo pipefail
sleep {stop_delay}
{shlex.quote(RAY)} stop --force || true
sleep {start_delay}
{ray_start_command(ip, resource)}
""".strip()
    session = f"ray_restart_{resource}_{run_id}"
    subprocess.run(
        [
            "tmux",
            "new-session",
            "-d",
            "-s",
            session,
            "/bin/bash",
            "-lc",
            command,
        ],
        cwd=str(repo_path('')),
        check=True,
    )
    return {
        "ip": ip,
        "actual_ip": actual_ip,
        "resource": resource,
        "guardian_session": session,
        "already_scheduled": False,
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", default=f"{HEAD_IP}:6379")
    parser.add_argument("--cluster-id", default=DEFAULT_CLUSTER_ID)
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    # A degraded GCS may still serve normal RPCs while its GetClusterId RPC
    # times out.  The current ID is available from every live raylet command
    # line, so supply it directly for the recovery connection.
    import ray._private.node as node_module

    real_gcs_client = node_module.GcsClient

    def recovery_gcs_client(*, address: str, cluster_id: str | None = None, **kwargs):
        return real_gcs_client(
            address=address,
            cluster_id=cluster_id or args.cluster_id,
            **kwargs,
        )

    node_module.GcsClient = recovery_gcs_client
    ray.init(address=args.address, namespace="marin-cluster-restart")
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    live_by_ip = {
        node["NodeManagerAddress"]: node
        for node in ray.nodes()
        if node.get("Alive") and node.get("NodeManagerAddress") in NODES
    }
    missing = sorted(set(NODES) - set(live_by_ip))
    if missing:
        raise RuntimeError(f"cannot safely restart: missing live nodes {missing}")

    futures = []
    for ip, resource in NODES.items():
        futures.append(
            schedule_restart.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    live_by_ip[ip]["NodeID"], soft=False
                )
            ).remote(ip, resource, args.run_id)
        )
    for result in ray.get(futures, timeout=30):
        print(result, flush=True)
    print(f"restart scheduled on all four nodes; run_id={args.run_id}", flush=True)
    ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
