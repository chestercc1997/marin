#!/usr/bin/env python3
"""Evaluate a native VertiKV checkpoint on Marin's exact CORE_TASKS suite."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import ray


ROOT = Path("/root/marin")
FAMILY_RUNNER = ROOT / "training/tools/run_vertikv_downstream_family.py"
TASKS = (
    "marin_agieval_lsat_ar_3shot",
    "marin_arc_easy_10shot",
    "marin_arc_challenge_10shot",
    "marin_boolq_10shot",
    "marin_commonsense_qa_10shot",
    "marin_copa_0shot",
    "marin_hellaswag_0shot",
    "marin_hellaswag_10shot",
    "marin_lambada_openai_0shot",
    "marin_openbookqa_0shot",
    "marin_piqa_10shot",
    "marin_wsc273_0shot",
    "marin_winogrande_0shot",
)


@ray.remote(num_cpus=2, num_gpus=1, resources={"zju_k53": 1}, max_retries=0)
def evaluate_task(model: str, task: str, checkpoint: str, output: str, limit: int | None):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DATASETS_OFFLINE"):
        environment.pop(name, None)
    environment["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
    environment["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    environment["HF_HUB_ETAG_TIMEOUT"] = "60"
    # Ray workers were launched without the shell proxy variables.  Every
    # cluster node exposes the same local proxy endpoint, while direct Hub
    # access from the workers times out.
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
    destination = Path(output) / task
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        str(ROOT / "envs/marin-v100-jax052/bin/python"),
        str(FAMILY_RUNNER),
        "--model", model,
        "--family", task,
        "--checkpoint", checkpoint,
        "--output", str(destination),
        "--precision", "bf16",
    ]
    if limit is not None:
        command.extend(("--limit", str(limit)))
    log_path = destination / "run.log"
    with log_path.open("a") as log:
        completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    return {
        "task": task,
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
    args.output.mkdir(parents=True, exist_ok=True)
    print("eval_precision=p=f32,c=bfloat16", flush=True)
    ray.init(address="auto", namespace="marin-vertikv-core-downstream")
    pending = [task for task in TASKS if not (args.output / task / "COMPLETE").is_file()]
    print(f"pending_tasks={pending}", flush=True)
    futures = [
        evaluate_task.remote(args.model, task, str(args.checkpoint), str(args.output), args.limit)
        for task in pending
    ]
    results = ray.get(futures)
    ray.shutdown()
    failures = [result for result in results if result["returncode"] != 0 or not result["complete"]]
    for result in results:
        print(result, flush=True)
    if failures:
        raise RuntimeError(f"Marin CORE_TASKS failures: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
