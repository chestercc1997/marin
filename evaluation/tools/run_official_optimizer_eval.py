#!/usr/bin/env python3
"""Run one prepared official optimizer-paper evaluation suite.

The default action is plan-only. ``--execute`` is fail-closed and additionally
requires an explicit authorization JSON created after the user asks to run
model evaluation.
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path


ROOT = repo_path()
CONTRACT = ROOT / "evaluation/protocols/BENCHMARK_PROTOCOL_CONTRACT.json"
AUTHORIZATION = ROOT / "evaluation/authorizations/MODEL_EVALUATION_APPROVED.json"
PAPER_PYTHON = ROOT / "envs/marin-97cfef-cuda12/bin/python"
PAPER_HARNESS = ROOT / "code/lm-eval-0ba88df"
COMPAT_ENTRY = ROOT / "evaluation/tools/lm_eval_0ba88df_compat.py"
CACHE = ROOT / "data/evaluation/hf_cache"
PLAN_ROOT = ROOT / "evaluation/plans/official_optimizer_paper"


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def authorized(model: str) -> bool:
    if not AUTHORIZATION.is_file():
        return False
    value = read_json(AUTHORIZATION)
    return value.get("model_evaluation_authorized") is True and model in value.get("models", [])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", required=True, choices=("130m", "300m", "520m"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--batch-size", default="8")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    plan_path = PLAN_ROOT / f"{args.model_size}.json"
    if not plan_path.is_file():
        raise SystemExit(f"missing prepared plan: {plan_path}")
    plan = read_json(plan_path)
    if plan.get("state") != "READY":
        print(json.dumps({"state": "WAITING_TRAINING", "plan": str(plan_path)}, indent=2))
        return 3 if args.execute else 0
    model_path = Path(plan["model_artifact"]["hf_model_path"])
    contract = read_json(CONTRACT)["optimizer_paper"]
    result_root = ROOT / "evaluation/results/official_optimizer_paper" / args.model_size
    commands = []
    for index, task in enumerate(contract["tasks"]):
        label = f"{index:02d}_{task['task']}_{task['shots']}shot"
        output = result_root / label
        commands.append(
            [
                str(PAPER_PYTHON),
                str(COMPAT_ENTRY),
                "--model",
                "hf",
                "--model_args",
                f"pretrained={model_path},dtype=bfloat16",
                "--tasks",
                task["task"],
                "--num_fewshot",
                str(task["shots"]),
                "--batch_size",
                args.batch_size,
                "--device",
                "cuda:0",
                "--output_path",
                str(output),
                "--verbosity",
                "INFO",
            ]
        )

    preview = {
        "state": "AUTHORIZED_TO_RUN" if authorized(args.model_size) else "PLAN_ONLY_NOT_AUTHORIZED",
        "model_size": args.model_size,
        "model_path": str(model_path),
        "gpu": args.gpu,
        "task_count": len(commands),
        "commands": commands,
    }
    print(json.dumps(preview, indent=2))
    if not args.execute:
        return 0
    if not authorized(args.model_size):
        print(f"refusing model evaluation: missing authorization {AUTHORIZATION}")
        return 4

    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        HF_HOME=str(CACHE),
        HF_HUB_CACHE=str(CACHE / "hub"),
        HF_DATASETS_CACHE=str(CACHE / "datasets"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_XET="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="offline",
        PYTHONPATH=str(PAPER_HARNESS),
    )
    result_root.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    for command in commands:
        output = Path(command[command.index("--output_path") + 1])
        if (output / "COMPLETE").is_file():
            continue
        output.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(command, env=env, check=False)
        if completed.returncode != 0:
            write_json(result_root / "RUN_STATUS.json", {"state": "ERROR", "command": command, "returncode": completed.returncode})
            return completed.returncode
        (output / "COMPLETE").touch()
    write_json(
        result_root / "RUN_STATUS.json",
        {"state": "COMPLETE", "started_at_utc": started, "finished_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
