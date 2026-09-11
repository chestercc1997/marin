#!/usr/bin/env python3
"""Render, but never execute, the staged V100 acceptance sequence."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
sys.path.insert(0, str(TOOL_DIR))

from validate_v100_32gpu_cluster import validate_manifest  # noqa: E402


DEFAULT_LAUNCHER = REPO_ROOT / "training/tools/run_official_1x_v100_ray32.py"


def _command(
    python: Path,
    launcher: Path,
    manifest: Path,
    ray_address: str,
    stage: str,
    scope: str,
) -> dict[str, Any]:
    argv = [
        str(python),
        str(launcher),
        "--manifest",
        str(manifest),
        "--ray-address",
        ray_address,
        "--scope",
        scope,
        "--stage",
        stage,
        "--execute",
    ]
    return {
        "stage": stage,
        "scope": scope,
        "command": shlex.join(argv),
        "stop_on_nonzero_exit": True,
        "review_provenance_before_next": True,
    }


def _phase(
    name: str,
    pairs: list[tuple[str, str]],
    *,
    python: Path,
    launcher: Path,
    manifest: Path,
    ray_address: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "sequential": True,
        "commands": [
            _command(python, launcher, manifest, ray_address, stage, scope)
            for stage, scope in pairs
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--ray-address")
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    validation = validate_manifest(manifest)
    if validation["state"] != "READY":
        raise RuntimeError("manifest is not launch-ready: " + "; ".join(validation["failures"]))

    marin_root = Path(manifest["storage"]["marin_root"])
    # Keep the venv entrypoint itself. Path.resolve() dereferences bin/python
    # to the base interpreter and can therefore discard the pinned venv.
    python = Path(os.path.abspath(args.python or marin_root / "envs/marin-v100-jax052/bin/python"))
    launcher = args.launcher.resolve()
    coordinator_ip = next(
        node["private_ip"] for node in manifest["nodes"] if node["alias"] == manifest["coordinator"]["alias"]
    )
    ray_address = args.ray_address or f"{coordinator_ip}:6379"

    phases = [
        {
            "name": "single_gpu_attention_selection",
            "sequential": True,
            "commands": [
                {
                    "stage": "attention_benchmark",
                    "scope": "k39-1gpu",
                    "command": shlex.join(
                        [
                            "env",
                            "CUDA_VISIBLE_DEVICES=0",
                            "JAX_PLATFORMS=cuda",
                            str(python),
                            str(marin_root / "training/tools/benchmark_v100_attention.py"),
                            "--execute",
                            "--node-alias",
                            "zju-k39",
                        ]
                    ),
                    "stop_on_nonzero_exit": True,
                    "review_provenance_before_next": True,
                    "must_run_on": "zju-k39 with no active Ray actor or other GPU workload",
                }
            ],
        },
        _phase(
            "worker_preflight",
            [("preflight", scope) for scope in (
                "k39-1gpu", "k39-8gpu", "k39-k42-2gpu", "k39-k42-16gpu", "all-32gpu"
            )],
            python=python, launcher=launcher, manifest=manifest_path, ray_address=ray_address,
        ),
        _phase(
            "jax_nccl_collective",
            [("collective", scope) for scope in (
                "k39-1gpu", "k39-8gpu", "k39-k42-2gpu", "k39-k42-16gpu", "all-32gpu"
            )],
            python=python, launcher=launcher, manifest=manifest_path, ray_address=ray_address,
        ),
        _phase(
            "shared_checkpoint_io",
            [("checkpoint_io", scope) for scope in (
                "k39-k42-2gpu", "k39-k42-16gpu", "all-32gpu"
            )],
            python=python, launcher=launcher, manifest=manifest_path, ray_address=ray_address,
        ),
        _phase(
            "trainer_smoke_and_resume",
            [
                ("smoke10", "k39-1gpu"),
                ("smoke10", "k39-8gpu"),
                ("smoke10", "k39-k42-2gpu"),
                ("smoke10", "k39-k42-16gpu"),
                ("smoke100", "k39-k42-16gpu"),
                ("smoke10", "all-32gpu"),
                ("smoke100", "all-32gpu"),
            ],
            python=python, launcher=launcher, manifest=manifest_path, ray_address=ray_address,
        ),
    ]
    full = _command(python, launcher, manifest_path, ray_address, "full", "all-32gpu")
    full.update(
        {
            "state": "INTENTIONALLY_INCOMPLETE_COMMAND",
            "required_additional_flag_after_explicit_confirmation": "--confirm-full-run",
            "why_incomplete": "The launcher must refuse the full run until the final human gate is confirmed.",
        }
    )
    output = {
        "state": "COMMANDS_RENDERED_NOT_EXECUTED",
        "manifest": str(manifest_path),
        "manifest_sha256": validation["manifest_sha256"],
        "ray_address": ray_address,
        "rules": [
            "Run from the Ray head only after all Ray nodes are READY.",
            "Run commands strictly in listed order; never fan out stages.",
            "Stop at the first nonzero exit and review its provenance record.",
            "Do not add the full-run confirmation flag until every prior gate is accepted.",
            "Training defaults to --attention-backend auto and must match the recorded single-GPU benchmark.",
        ],
        "phases": phases,
        "full_run_gate": full,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
