#!/usr/bin/env python3
"""Audit the local four-GPU Marin execution chain before automatic launch."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any


SOURCE_COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
FORBIDDEN = ("ABC-LLM_data", "dolma17", "pes2o", "recipe_port")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def check_text(path: Path, required: tuple[str, ...], failures: list[str]) -> dict[str, Any]:
    text = path.read_text()
    missing = [needle for needle in required if needle not in text]
    prohibited = [needle for needle in FORBIDDEN if needle in text]
    if missing:
        failures.append(f"missing execution-chain invariants in {path.name}: {missing}")
    if prohibited:
        failures.append(f"prohibited legacy references in {path.name}: {prohibited}")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "required_invariants": list(required),
        "missing_invariants": missing,
        "prohibited_references": prohibited,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output", default="./provenance/LOCAL_EXECUTION_CHAIN_AUDIT.json"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    runtime = root / f"code/marin-{SOURCE_COMMIT}-runtime"
    tools = root / "training/tools"
    failures: list[str] = []

    training = check_text(
        tools / "run_official_1x_gpu4_train.py",
        (
            'os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"',
            'os.environ["WANDB_MODE"] = "offline"',
            'os.environ["PYTHONPATH"] = str(SOURCE)',
            "GpuConfig(gpu_count=4).with_env_vars(",
            "train_step = dataclasses.replace(train_step, pip_dependency_groups=None)",
            "dry_run=args.executor_dry_run",
            '"state": "READY_EXECUTOR_DRY_RUN"',
            '"state": "EXECUTOR_RETURNED_SUCCESS"',
            'data_gate.get("strict_training_allowed") is not True',
            'environment.get("state") != "READY_INSTALLED_ENVIRONMENT_ISOLATED"',
            'authorization.get("model_evaluation_authorized") is not False',
        ),
        failures,
    )
    tokenization = check_text(
        tools / "run_native_tokenization.py",
        (
            'os.environ["PYTHONPATH"] = str(RUNTIME_SOURCE)',
            'os.environ["WANDB_MODE"] = "offline"',
            "dataclasses.replace(step, pip_dependency_groups=None)",
            "ExecutorMainConfig(",
            'description="Native Marin tokenization of locked official 1.2B/1x subset"',
        ),
        failures,
    )
    paloma_tokenization = check_text(
        tools / "run_native_paloma_tokenization.py",
        (
            'os.environ["PYTHONPATH"] = str(RUNTIME_SOURCE)',
            'os.environ["WANDB_MODE"] = "offline"',
            "dataclasses.replace(step, pip_dependency_groups=None)",
            "ExecutorMainConfig(",
            'description="Native Marin tokenization of the official 16-subset Paloma validation suite"',
        ),
        failures,
    )
    pipeline = check_text(
        tools / "run_marin_130_300_520_pipeline.sh",
        (
            "for model in 130m 300m 520m; do",
            "--model-size \"$model\" --executor-dry-run",
            'value.get("state")=="READY_EXECUTOR_DRY_RUN"',
            'value.get("state")=="EXECUTOR_RETURNED_SUCCESS"',
            "export CUDA_VISIBLE_DEVICES=0,1,2,3",
            "export WANDB_MODE=offline",
            r"printf 'model_evaluation\tDISABLED\n'",
        ),
        failures,
    )

    executor_path = runtime / "marin/execution/executor.py"
    training_impl_path = runtime / "marin/training/training.py"
    executor_text = executor_path.read_text()
    training_impl_text = training_impl_path.read_text()
    official_executor_contract = {
        "ray_pip_runtime_is_default_when_step_declares_dependencies": (
            "runtime_env = RuntimeEnv(pip=pip_dependencies)" in executor_text
        ),
        "executor_waits_for_all_steps": "ray.get(list(self.refs.values()))" in executor_text,
        "gpu_task_uses_resource_remote_kwargs": (
            "@ray.remote(**hw_config.as_remote_kwargs(), max_calls=1)" in training_impl_text
        ),
        "local_gpu_task_waits_for_completion": "return ray.get(train_lm_task.remote())" in training_impl_text,
    }
    if not all(official_executor_contract.values()):
        failures.append("pinned Marin executor completion or GPU scheduling contract mismatch")

    report = {
        "state": "READY_LOCAL_FROZEN_VENV_GPU4_CHAIN" if not failures else "ERROR",
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "files": {
            "training_entrypoint": training,
            "tokenization_entrypoint": tokenization,
            "paloma_tokenization_entrypoint": paloma_tokenization,
            "tmux_pipeline": pipeline,
            "official_executor": {"path": str(executor_path), "sha256": sha256(executor_path)},
            "official_training_impl": {
                "path": str(training_impl_path),
                "sha256": sha256(training_impl_path),
            },
        },
        "official_executor_contract": official_executor_contract,
        "ray_step_pip_runtime_disabled": True,
        "frozen_marin_environment_reused": "./envs/marin-97cfef-cuda12",
        "gpu_ids": [0, 1, 2, 3],
        "model_order": ["130m", "300m", "520m"],
        "executor_dry_run_required_before_each_model": True,
        "model_evaluation_run": False,
        "training_run": False,
        "failures": failures,
    }
    atomic_json(Path(args.output).resolve(), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
