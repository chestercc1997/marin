#!/usr/bin/env python3
"""Atomically synchronize the VertiKV training bundle to every Ray node.

This avoids depending on login-shell SSH configuration during a multi-day run.
Only an explicit allowlist below can be written, and every node verifies the
resulting SHA-256 digest before the script reports success.
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import hashlib
import os
from pathlib import Path

import ray


ROOT = repo_path('')
FILES = (
    "vertikv_marin/__init__.py",
    "vertikv_marin/model.py",
    "vertikv_marin/optimizer.py",
    "training/tests/test_vertikv_marin.py",
    "training/tools/run_official_1x_v100_ray32.py",
    "training/tools/run_vertikv_ours_v100_ray32.py",
    "training/tools/run_vertikv_downstream_family.py",
    "training/tools/run_vertikv_downstream_ray.py",
    "training/tools/run_vertikv_downstream.sh",
    "training/tools/aggregate_vertikv_downstream.py",
    "training/tools/run_vertikv_marin_core_ray.py",
    "training/tools/run_vertikv_marin_core.sh",
    "training/tools/aggregate_vertikv_marin_core.py",
    "training/tools/eval_vertikv_paloma_c4_en.py",
    "training/tools/run_vertikv_training_pipeline.sh",
    "training/tools/start_vertikv_pipeline_via_ray.py",
    "training/tools/run_vertikv_stage.sh",
    "training/tools/vertikv_k39_tmux_via_ray.py",
    "training/tools/sync_vertikv_sources_via_ray.py",
    "training/tools/test_vertikv_v100_contracts.py",
    "training/recipes/VERTIKV_OURS_MARIN_CONTRACT.json",
    "training/authorizations/TRAIN_VERTIKV_130M_300M_V100_4NODE_32GPU_20260823.json",
    "training/VERTIKV_OURS_130M_300M_RUNBOOK_20260824.md",
)
NODE_RESOURCES = {
    "zju-k39": "zju_k39",
    "zju-k42": "zju_k42",
    "zju-k51": "zju_k51",
    "zju-k53": "zju_k53",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@ray.remote(num_cpus=0.1)
def install_bundle(bundle: dict[str, tuple[bytes, int]]) -> dict[str, object]:
    written: dict[str, str] = {}
    for relative, (payload, mode) in bundle.items():
        if relative not in FILES or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise RuntimeError(f"refusing non-allowlisted path: {relative!r}")
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + f".sync-{os.getpid()}.partial")
        temporary.write_bytes(payload)
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
        actual = _sha256(destination.read_bytes())
        expected = _sha256(payload)
        if actual != expected:
            raise RuntimeError(f"post-write hash mismatch: {destination}")
        written[relative] = actual
    return {"hostname": os.uname().nodename, "files": written}


def main() -> int:
    bundle = {
        relative: ((ROOT / relative).read_bytes(), (ROOT / relative).stat().st_mode & 0o777)
        for relative in FILES
    }
    ray.init(address="auto", namespace="marin-vertikv-sync")
    futures = {
        alias: install_bundle.options(resources={resource: 0.001}).remote(bundle)
        for alias, resource in NODE_RESOURCES.items()
    }
    results = {alias: ray.get(future) for alias, future in futures.items()}
    expected_hashes = {relative: _sha256(payload) for relative, (payload, _) in bundle.items()}
    failures = []
    for alias, result in results.items():
        if result["files"] != expected_hashes:
            failures.append(f"{alias}: hash set mismatch")
    ray.shutdown()
    if failures:
        raise RuntimeError("; ".join(failures))
    for alias in sorted(results):
        print(f"SYNCED {alias} hostname={results[alias]['hostname']} files={len(expected_hashes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
