#!/usr/bin/env python3
"""Start or inspect a fixed VertiKV tmux stage on the K39 Ray node."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import cluster_value, repo_path, checkpoint_path

import argparse
import hashlib
import os
import shlex
import subprocess
from pathlib import Path

import ray


ROOT = repo_path('')
RUNNER = ROOT / "training/tools/run_vertikv_stage.sh"
RECOVERY = ROOT / "training/tools/recover_incomplete_checkpoint.py"
LOG_ROOT = checkpoint_path('official_1x_v100_fp16/vertikv_ours/logs')
BASELINE_LOG_ROOT = checkpoint_path('official_1x_v100_fp16/130m/logs')
DEPLOY_FILES = (
    Path(__file__).resolve(),
    ROOT / "training/tools/run_official_1x_v100_ray32.py",
    ROOT / "training/tools/run_vertikv_ours_v100_ray32.py",
    RECOVERY,
    ROOT / "training/authorizations/TRAIN_VERTIKV_130M_300M_520M_V100_4NODE_32GPU_20260901.json",
    ROOT / "training/recipes/VERTIKV_OURS_MARIN_CONTRACT.json",
    ROOT / "vertikv_marin/__init__.py",
    ROOT / "vertikv_marin/model.py",
    ROOT / "vertikv_marin/optimizer.py",
)


@ray.remote(num_cpus=0)
def install_files(files: dict[str, bytes]) -> dict[str, str]:
    installed = {}
    for raw_path, content in files.items():
        path = Path(raw_path)
        expected = hashlib.sha256(content).hexdigest()
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            installed[raw_path] = expected
            continue
        temporary = path.with_suffix(path.suffix + ".deploy.partial")
        temporary.write_bytes(content)
        os.replace(temporary, path)
        installed[raw_path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return installed


@ray.remote(num_cpus=0)
def on_k39(
    action: str,
    session: str,
    model: str,
    scope: str,
    stage: str,
    backend: str,
    precision: str,
    checkpoint_root_override: str | None,
    bypass_smoke_gates: bool,
    restart_on_failure: bool,
    auto_recover_incomplete_checkpoints: bool,
):
    ip = subprocess.run(
        ["bash", "-lc", "ip -4 -o addr show dev eth0 | awk '{print $4}' | cut -d/ -f1"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if ip != cluster_value('zju-k39'):
        raise RuntimeError(f"custom resource zju_k39 resolved to unexpected IP {ip!r}")
    if model == "baseline":
        baseline_log_root = (
            Path(checkpoint_root_override) / "logs"
            if checkpoint_root_override is not None
            else BASELINE_LOG_ROOT
        )
        log = baseline_log_root / f"130m_{scope}_{stage}.log"
    else:
        vertikv_log_root = (
            Path(checkpoint_root_override).parent / "vertikv_ours/logs"
            if checkpoint_root_override is not None
            else LOG_ROOT
        )
        log = vertikv_log_root / f"{model}_{scope}_{stage}.log"
    tail = ""
    if log.is_file():
        lines = log.read_text(errors="replace").splitlines()
        tail = "\n".join(lines[-80:])
    if action == "stop":
        stopped = subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True, text=True)
        return {
            "ip": ip,
            "session": session,
            "tmux_alive": False,
            "pane": stopped.stderr.strip(),
            "log": str(log),
            "log_tail": tail,
        }
    if action == "start":
        exists = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
        if exists:
            raise RuntimeError(f"tmux session already exists: {session}")
        if model == "baseline":
            args = [
                str(ROOT / "envs/marin-v100-jax052/bin/python"),
                str(ROOT / "training/tools/run_official_1x_v100_ray32.py"),
                "--scope", scope,
                "--stage", stage,
                "--precision", precision,
                "--attention-backend", backend,
                "--ray-address", "auto",
                "--execute",
            ]
            if checkpoint_root_override is not None:
                args.extend(("--checkpoint-root-override", checkpoint_root_override))
            if stage == "full":
                args.append("--confirm-full-run")
        else:
            args = [
                str(ROOT / "envs/marin-v100-jax052/bin/python"),
                str(ROOT / "training/tools/run_vertikv_ours_v100_ray32.py"),
                "--model", model,
                "--scope", scope,
                "--stage", stage,
                "--precision", precision,
                "--attention-backend", backend,
                "--ray-address", "auto",
                "--execute",
            ]
            if checkpoint_root_override is not None:
                args.extend(("--checkpoint-root-override", checkpoint_root_override))
            if stage == "full":
                args.append("--confirm-full-run")
                if bypass_smoke_gates:
                    args.append("--bypass-smoke-gates")
            if scope == "all-32gpu":
                args.append("--direct-32gpu")
        log.parent.mkdir(parents=True, exist_ok=True)
        retry = "1" if restart_on_failure else "0"
        recovery_command = ""
        if auto_recover_incomplete_checkpoints:
            if checkpoint_root_override is None:
                raise RuntimeError(
                    "automatic incomplete-checkpoint recovery requires "
                    "--checkpoint-root-override"
                )
            if model == "baseline":
                checkpoint_root = Path(checkpoint_root_override) / stage
            else:
                checkpoint_root = (
                    Path(checkpoint_root_override).parent / "vertikv_ours" / model / stage
                )
            quarantine_root = (
                checkpoint_root.parent / "incomplete-checkpoints" / checkpoint_root.name
            )
            recovery_args = [
                str(ROOT / "envs/marin-v100-jax052/bin/python"),
                str(RECOVERY),
                "--checkpoint-root",
                str(checkpoint_root),
                "--quarantine-root",
                str(quarantine_root),
            ]
            recovery_command = (
                f"{shlex.join(recovery_args)} >> {shlex.quote(str(log))} 2>&1; "
                "recovery_status=$?; "
                "if [[ $recovery_status -ne 0 ]]; then "
                f"printf 'guardian_recovery_failed_at_utc=%s status=%s delay_seconds=60\\n' "
                f'"$(date -u +%FT%TZ)" "$recovery_status" >> {shlex.quote(str(log))}; '
                "sleep 60; continue; fi; "
            )
        command = (
            f"cd {shlex.quote(str(ROOT))} && "
            f"export PYTHONPATH={shlex.quote(str(ROOT))} HF_HUB_OFFLINE=1 "
            "TRANSFORMERS_OFFLINE=1 DATASETS_OFFLINE=1; "
            "attempt=0; "
            "while true; do "
            "attempt=$((attempt + 1)); "
            f"{recovery_command}"
            f"printf 'started_at_utc=%s guardian_attempt=%s\\n' \"$(date -u +%FT%TZ)\" \"$attempt\" >> {shlex.quote(str(log))}; "
            f"{shlex.join(args)} >> {shlex.quote(str(log))} 2>&1; "
            "status=$?; "
            f"printf 'finished_at_utc=%s exit_status=%s guardian_attempt=%s\\n' \"$(date -u +%FT%TZ)\" \"$status\" \"$attempt\" >> {shlex.quote(str(log))}; "
            f"if [[ $status -eq 0 || {retry} -eq 0 ]]; then exit \"$status\"; fi; "
            f"printf 'guardian_restart_at_utc=%s delay_seconds=60 previous_status=%s\\n' \"$(date -u +%FT%TZ)\" \"$status\" >> {shlex.quote(str(log))}; "
            "sleep 60; "
            "done"
        )
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "bash", "-lc", command],
            check=True,
        )
    pane = subprocess.run(
        ["tmux", "list-panes", "-t", session, "-F", "#{pane_pid}\t#{pane_dead}\t#{pane_current_command}"],
        capture_output=True,
        text=True,
    )
    pane_capture = ""
    process_tree = ""
    worker_processes = subprocess.run(
        [
            "bash",
            "-lc",
            "ps -eo pid,etime,time,pcpu,pmem,stat,wchan:24,args | "
            r"awk 'NR == 1 || /ray::V100Worker\.train/'",
        ],
        capture_output=True,
        text=True,
    ).stdout[-12000:]
    system_load = subprocess.run(
        ["bash", "-lc", "uptime; free -h; ps -eo pid,pcpu,pmem,stat,comm --sort=-pcpu | head -12"],
        capture_output=True,
        text=True,
    ).stdout[-12000:]
    compilation_cache = subprocess.run(
        [
            "bash",
            "-lc",
            f"find {shlex.quote(str(ROOT / 'compilation-cache/v100-jax-0.5.2'))} -type f "
            "-printf '%p %s %TY-%Tm-%TdT%TH:%TM:%TS\\n' 2>/dev/null | tail -20; "
            f"du -sh {shlex.quote(str(ROOT / 'compilation-cache/v100-jax-0.5.2'))} 2>/dev/null || true",
        ],
        capture_output=True,
        text=True,
    ).stdout[-12000:]
    gpu_processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    ).stdout[-12000:]
    if pane.returncode == 0:
        pane_capture = subprocess.run(
            ["tmux", "capture-pane", "-p", "-t", session], capture_output=True, text=True
        ).stdout[-12000:]
        pane_pid = pane.stdout.split("\t", 1)[0].strip()
        process_tree = subprocess.run(
            [
                "bash",
                "-lc",
                (
                    "ps -o pid,ppid,stat,wchan:24,etime,time,pcpu,pmem,args "
                    f"--forest -g $(ps -o sid= -p {shlex.quote(pane_pid)})"
                ),
            ],
            capture_output=True,
            text=True,
        ).stdout[-12000:]
    return {
        "ip": ip,
        "session": session,
        "tmux_alive": pane.returncode == 0,
        "pane": pane.stdout.strip(),
        "log": str(log),
        "log_tail": tail,
        "pane_capture": pane_capture,
        "process_tree": process_tree,
        "worker_processes": worker_processes,
        "system_load": system_load,
        "compilation_cache": compilation_cache,
        "gpu_processes": gpu_processes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "status", "stop", "deploy"))
    parser.add_argument("--session", required=True)
    parser.add_argument("--model", choices=("baseline", "130m", "300m", "520m"), required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument(
        "--stage",
        choices=("smoke10", "smoke100", "strict100", "strict1280", "full"),
        required=True,
    )
    parser.add_argument("--backend", choices=("vanilla", "jax_flash", "auto"), default="vanilla")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--checkpoint-root-override")
    parser.add_argument("--bypass-smoke-gates", action="store_true")
    parser.add_argument(
        "--restart-on-failure",
        action="store_true",
        help=(
            "keep the tmux session alive and relaunch after a 60-second delay; "
            "full training stages enable this automatically"
        ),
    )
    parser.add_argument(
        "--auto-recover-incomplete-checkpoints",
        action="store_true",
        help=(
            "between failed attempts, quarantine step-N directories missing metadata.json, "
            "probe checkpoint storage with fsync, and resume from the latest valid checkpoint; "
            "guarded full training stages enable this automatically"
        ),
    )
    args = parser.parse_args()
    # Full runs are always guarded by default.  Smoke stages remain one-shot
    # unless the caller explicitly opts into retries.
    restart_on_failure = args.restart_on_failure or (
        args.action == "start" and args.stage == "full"
    )
    auto_recover_incomplete_checkpoints = args.auto_recover_incomplete_checkpoints or (
        restart_on_failure and args.action == "start"
    )
    if auto_recover_incomplete_checkpoints and args.checkpoint_root_override is None:
        parser.error("automatic checkpoint recovery requires --checkpoint-root-override")
    ray.init(address="auto", namespace="marin-vertikv-control")
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    k39 = next(
        node
        for node in ray.nodes()
        if node.get("Alive") and node.get("NodeManagerAddress") == cluster_value('zju-k39')
    )
    if args.action in {"start", "deploy"}:
        payload = {str(path): path.read_bytes() for path in DEPLOY_FILES}
        alive_nodes = [node for node in ray.nodes() if node.get("Alive")]
        installs = ray.get(
            [
                install_files.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)
                ).remote(payload)
                for node in alive_nodes
            ]
        )
        if len(installs) != 4:
            raise RuntimeError(f"expected four live Ray nodes, found {len(installs)}")
        if args.action == "deploy":
            ray.shutdown()
            print(f"deployed_nodes={len(installs)}")
            for install in installs:
                for path, digest in sorted(install.items()):
                    print(f"sha256={digest} path={path}")
            return 0
    result = ray.get(
        on_k39.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(k39["NodeID"], soft=False)
        ).remote(
            args.action,
            args.session,
            args.model,
            args.scope,
            args.stage,
            args.backend,
            args.precision,
            args.checkpoint_root_override,
            args.bypass_smoke_gates,
            restart_on_failure,
            auto_recover_incomplete_checkpoints,
        )
    )
    ray.shutdown()
    for key in ("ip", "session", "tmux_alive", "pane", "log"):
        print(f"{key}={result[key]}")
    print("--- log tail ---")
    print(result["log_tail"])
    print("--- pane capture ---")
    print(result.get("pane_capture", ""))
    print("--- process tree ---")
    print(result.get("process_tree", ""))
    print("--- K39 worker processes ---")
    print(result.get("worker_processes", ""))
    print("--- K39 system load ---")
    print(result.get("system_load", ""))
    print("--- K39 compilation cache ---")
    print(result.get("compilation_cache", ""))
    print("--- K39 GPU processes (pid, MiB) ---")
    print(result.get("gpu_processes", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
