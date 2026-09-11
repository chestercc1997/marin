#!/usr/bin/env python3
"""Start/inspect the fixed full VertiKV pipeline tmux on K39 via Ray."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import cluster_value, repo_path, checkpoint_path

import argparse
import subprocess
from pathlib import Path

import ray


SESSION = "vertikv_ours_130m_300m"
PIPELINE = str(repo_path('training/tools/run_vertikv_training_pipeline.sh'))
LOG = checkpoint_path('official_1x_v100_fp16/vertikv_ours/logs/training_pipeline.log')


@ray.remote(num_cpus=0.1, resources={"zju_k39": 0.001})
def control(action: str):
    ip = subprocess.run(
        ["bash", "-lc", "ip -4 -o addr show dev eth0 | awk '{print $4}' | cut -d/ -f1"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if ip != cluster_value('zju-k39'):
        raise RuntimeError(f"expected K39, got {ip}")
    alive = subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0
    if action == "start" and not alive:
        subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "bash", PIPELINE], check=True)
        alive = True
    pane = subprocess.run(
        ["tmux", "list-panes", "-t", SESSION, "-F", "#{pane_pid}\t#{pane_dead}\t#{pane_current_command}"],
        capture_output=True, text=True,
    )
    tail = "\n".join(LOG.read_text(errors="replace").splitlines()[-100:]) if LOG.is_file() else ""
    return {"ip": ip, "alive": alive and pane.returncode == 0, "pane": pane.stdout.strip(), "log_tail": tail}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "status"))
    args = parser.parse_args()
    ray.init(address="auto", namespace="marin-vertikv-pipeline-control")
    result = ray.get(control.remote(args.action))
    ray.shutdown()
    print(f"ip={result['ip']} session={SESSION} alive={result['alive']} pane={result['pane']}")
    print("--- log tail ---")
    print(result["log_tail"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
