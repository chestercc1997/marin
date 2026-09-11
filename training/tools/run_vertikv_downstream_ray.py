#!/usr/bin/env python3
"""Run the ten paper downstream families concurrently on free Ray GPUs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import ray


ROOT = Path("/root/marin")
FAMILY_RUNNER = ROOT / "training/tools/run_vertikv_downstream_family.py"
FAMILIES = (
    "piqa",
    "hellaswag",
    "winogrande",
    "openbookqa",
    "sciq",
    "arc_easy",
    "commonsense_qa",
    "social_iqa",
    "mmlu",
    "arithmetic",
)


@ray.remote(num_cpus=2, num_gpus=1, resources={"zju_k53": 1}, max_retries=0)
def evaluate_family(model: str, family: str, checkpoint: str, output: str, limit: int | None):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DATASETS_OFFLINE"):
        environment.pop(name, None)
    environment["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
    environment["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    environment["HF_HUB_ETAG_TIMEOUT"] = "60"
    environment.update({
        "HTTP_PROXY": "http://127.0.0.1:6000",
        "HTTPS_PROXY": "http://127.0.0.1:6000",
        "ALL_PROXY": "socks5://127.0.0.1:6000",
        "http_proxy": "http://127.0.0.1:6000",
        "https_proxy": "http://127.0.0.1:6000",
        "all_proxy": "socks5://127.0.0.1:6000",
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "no_proxy": "localhost,127.0.0.1,::1",
    })
    destination = Path(output) / family
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "run.log"
    command = [
        str(ROOT / "envs/marin-v100-jax052/bin/python"),
        str(FAMILY_RUNNER),
        "--model",
        model,
        "--family",
        family,
        "--checkpoint",
        checkpoint,
        "--output",
        str(destination),
        "--precision",
        "bf16",
    ]
    if limit is not None:
        command.extend(("--limit", str(limit)))
    with log_path.open("a") as log:
        completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    return {
        "family": family,
        "returncode": completed.returncode,
        "output": str(destination),
        "log": str(log_path),
        "complete": (destination / "COMPLETE").is_file(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("130m", "300m", "520m"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    metadata_path = args.checkpoint / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError(f"checkpoint metadata is missing: {args.checkpoint}")
    metadata = json.loads(metadata_path.read_text())
    expected_step = {"130m": 5120, "300m": 11520, "520m": 10240}[args.model]
    if metadata.get("step") != expected_step or metadata.get("is_temporary") is not False:
        raise RuntimeError(
            f"checkpoint metadata mismatch: step={metadata.get('step')!r}, "
            f"is_temporary={metadata.get('is_temporary')!r}, expected_step={expected_step}"
        )
    ray.init(address="auto", namespace="marin-vertikv-downstream")
    pending_families = [
        family for family in FAMILIES
        if not (args.output / family / "COMPLETE").is_file()
    ]
    print(f"pending_families={pending_families}")
    futures = [
        evaluate_family.remote(
            args.model, family, str(args.checkpoint), str(args.output), args.limit
        )
        for family in pending_families
    ]
    results = ray.get(futures)
    ray.shutdown()
    failures = [result for result in results if result["returncode"] != 0 or not result["complete"]]
    for result in results:
        print(result)
    if failures:
        raise RuntimeError(f"downstream failures: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
