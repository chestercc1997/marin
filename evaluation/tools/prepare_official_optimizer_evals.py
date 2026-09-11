#!/usr/bin/env python3
"""Prepare fail-closed post-training plans for the official Marin eval suites.

This command never imports a model backend and never runs model evaluation.
Actual evaluation is delegated to ``run_official_optimizer_eval.py`` and is
blocked until a separate model-evaluation authorization file exists.
"""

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


ROOT = repo_path()
CONTRACT = ROOT / "evaluation/protocols/BENCHMARK_PROTOCOL_CONTRACT.json"
PLAN_ROOT = ROOT / "evaluation/plans/official_optimizer_paper"
STATUS = ROOT / "provenance/evaluation/OFFICIAL_OPTIMIZER_EVAL_PREPARATION.json"
MODEL_ROOT = ROOT / "training/runs/official_1x_adamw_subset_v1"
MODELS = ("130m", "300m", "520m")


def read_json(path: Path):
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def step_number(path: Path) -> int:
    try:
        return int(path.name.split("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def model_artifact(model: str) -> dict:
    root = MODEL_ROOT / model
    success = root / "PIPELINE_STAGE_SUCCESS.json"
    candidates = sorted(
        (path for path in (root / "hf").glob("step-*") if path.is_dir()),
        key=step_number,
    )
    selected = candidates[-1] if candidates else None
    required = ("config.json", "model.safetensors", "tokenizer.json")
    missing = [] if selected is not None else ["hf/step-*"]
    if selected is not None:
        missing.extend(name for name in required if not (selected / name).is_file())
    state = "READY" if success.is_file() and selected is not None and not missing else "WAITING_TRAINING"
    return {
        "state": state,
        "pipeline_success_marker": str(success),
        "pipeline_success_present": success.is_file(),
        "hf_model_path": str(selected) if selected else None,
        "hf_step": step_number(selected) if selected else None,
        "missing": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if root != ROOT:
        raise SystemExit(f"--root must match MARIN_ROOT: {ROOT}")

    contract = read_json(CONTRACT)
    paper = contract["optimizer_paper"]
    paper_manifest_path = ROOT / "evaluation/manifests/paper_lm_eval_0ba88df.json"
    paper_manifest = read_json(paper_manifest_path)
    paper_ready = len(paper_manifest) == 10 and all(item.get("state") == "READY" for item in paper_manifest)

    models = {model: model_artifact(model) for model in MODELS}
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    for model, artifact in models.items():
        plan = {
            "state": artifact["state"],
            "generated_at_utc": generated_at,
            "model_size": model,
            "model_artifact": artifact,
            "primary_suite": "optimizer_paper_appendix_b4_10_tasks",
            "tasks": paper["tasks"],
            "aggregate_policy": paper["aggregate_policy"],
            "harness_commit": paper["harness_commit"],
            "harness_root": paper["harness_root"],
            "dataset_cache": str(ROOT / "data/evaluation/hf_cache"),
            "result_root": str(ROOT / "evaluation/results/official_optimizer_paper" / model),
            "execution_authorized": False,
            "model_evaluation_run": False,
        }
        write_json(PLAN_ROOT / f"{model}.json", plan)

    paloma = read_json(ROOT / "provenance/OFFICIAL_EMBEDDED_EVALUATION_GATE.json")
    result = {
        "state": "READY_DOWNSTREAM_DATA_ONLY" if paper_ready else "ERROR",
        "generated_at_utc": generated_at,
        "source_commit": paper["marin_source_commit"],
        "training_configuration_changed": False,
        "training_process_touched": False,
        "model_evaluation_authorized": False,
        "model_evaluation_run": False,
        "paper_downstream": {
            "state": "READY" if paper_ready else "ERROR",
            "setting_count": len(paper["tasks"]),
            "manifest": str(paper_manifest_path),
            "manifest_sha256": sha256(paper_manifest_path),
            "harness_commit": paper["harness_commit"],
        },
        "paloma_validation": {
            "state": "READY" if paloma.get("paloma_raw_ready") else "BLOCKED_AUTH",
            "repo_id": paloma.get("official_recipe_behavior", {}).get("paloma_repo_id"),
            "revision": paloma.get("official_recipe_behavior", {}).get("paloma_resolved_commit"),
            "subset_count": paloma.get("official_recipe_behavior", {}).get("paloma_subset_count"),
            "reason": None if paloma.get("paloma_raw_ready") else "accepted-access HF token is unavailable",
        },
        "models": models,
        "plans": {model: str(PLAN_ROOT / f"{model}.json") for model in MODELS},
        "runner": str(ROOT / "evaluation/tools/run_official_optimizer_eval.py"),
        "failures": [] if paper_ready else ["optimizer-paper task manifest is not fully ready"],
    }
    write_json(STATUS, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] == "READY_DOWNSTREAM_DATA_ONLY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
