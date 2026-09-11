#!/usr/bin/env python3
"""Prove which official repository files Marin treats as pretraining input."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import ast
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any


SOURCE_COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
DATASETS = {
    "dclm_baseline": ("mlfoundations/dclm-baseline-1.0", "a3b142c"),
    "starcoderdata": ("bigcode/starcoderdata", "9fc30b5"),
    "proofpile_2": ("EleutherAI/proof-pile-2", "901a927"),
}


def call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def keyword_value(call: ast.Call, name: str) -> ast.AST | None:
    return next((item.value for item in call.keywords if item.arg == name), None)


def constant_string(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def assigned_call(module: ast.Module, target_name: str) -> ast.Call | None:
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == target_name for target in node.targets):
            continue
        return node.value if isinstance(node.value, ast.Call) else None
    return None


def unwrap_executor_step(call: ast.Call | None) -> ast.Call | None:
    if call is None:
        return None
    if call_name(call.func) == "ExecutorStep":
        return call
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "cd"
        and isinstance(call.func.value, ast.Call)
        and call_name(call.func.value.func) == "ExecutorStep"
    ):
        return call.func.value
    return None


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output", default="./provenance/OFFICIAL_RAW_INPUT_SCOPE_AUDIT.json"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    source = root / f"code/marin-{SOURCE_COMMIT}"
    failures: list[str] = []

    pretraining_path = source / "experiments/pretraining_datasets.py"
    tokenize_path = source / "experiments/dclm/tokenize_dclm.py"
    defaults_path = source / "experiments/defaults.py"
    downloader_path = source / "marin/download/huggingface/download.py"
    modules = {
        "pretraining": ast.parse(pretraining_path.read_text()),
        "tokenize": ast.parse(tokenize_path.read_text()),
    }

    raw_contracts: dict[str, Any] = {}
    for name, (repo_id, revision) in DATASETS.items():
        step = unwrap_executor_step(assigned_call(modules["pretraining"], name))
        config = keyword_value(step, "config") if step is not None else None
        config_ok = isinstance(config, ast.Call) and call_name(config.func) == "DownloadConfig"
        observed_repo = constant_string(keyword_value(config, "hf_dataset_id")) if config_ok else None
        observed_revision = constant_string(keyword_value(config, "revision")) if config_ok else None
        explicit_globs = keyword_value(config, "hf_urls_glob") if config_ok else None
        ok = (
            step is not None
            and call_name(step.func) == "ExecutorStep"
            and config_ok
            and observed_repo == repo_id
            and observed_revision == revision
            and explicit_globs is None
        )
        if not ok:
            failures.append(f"official raw download contract mismatch: {name}")
        raw_contracts[name] = {
            "repo_id": observed_repo,
            "revision": observed_revision,
            "hf_urls_glob_explicitly_set": explicit_globs is not None,
            "uses_default_repository_wide_scope": explicit_globs is None,
            "contract_ok": ok,
        }

    tokenize_assignment = assigned_call(modules["tokenize"], "dclm_components_llama3")
    # The assignment is a dict, not a call; find all official default_tokenize calls in its value.
    official_dict = None
    for node in modules["tokenize"].body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "dclm_components_llama3"
            for target in node.targets
        ):
            official_dict = node.value
            break
    tokenize_contracts: dict[str, Any] = {}
    if not isinstance(official_dict, ast.Dict):
        failures.append("official dclm_components_llama3 dictionary is missing")
    else:
        for name in DATASETS:
            value = next(
                (
                    value
                    for key, value in zip(official_dict.keys, official_dict.values)
                    if constant_string(key) == name
                ),
                None,
            )
            calls = [
                node
                for node in ast.walk(value) if isinstance(node, ast.Call) and call_name(node.func) == "default_tokenize"
            ] if value is not None else []
            call = calls[0] if len(calls) == 1 else None
            dataset_name = call_name(keyword_value(call, "dataset")) if call is not None else None
            validation_value = keyword_value(call, "is_validation") if call is not None else None
            is_validation = (
                validation_value.value
                if isinstance(validation_value, ast.Constant) and isinstance(validation_value.value, bool)
                else False
            )
            ok = call is not None and dataset_name == name and is_validation is False
            if not ok:
                failures.append(f"official tokenization train-path contract mismatch: {name}")
            tokenize_contracts[name] = {
                "dataset_symbol": dataset_name,
                "is_validation": is_validation,
                "entire_raw_root_is_train_path": ok,
                "contract_ok": ok,
            }

    defaults_text = defaults_path.read_text()
    downloader_text = downloader_path.read_text()
    default_scope_ok = (
        "hf_urls_glob: list[str] = dataclasses.field(default_factory=list)" in downloader_text
        and "download_hf_dataset(" in downloader_text
        and "cfg.hf_urls_glob" in downloader_text
    )
    tokenizer_scope_ok = (
        "train_paths=[dataset] if not is_validation else []" in defaults_text
        and "validation_paths=[dataset] if is_validation else []" in defaults_text
    )
    if not default_scope_ok:
        failures.append("official empty-glob repository-wide download behavior not found")
    if not tokenizer_scope_ok:
        failures.append("official raw-root-to-train_paths behavior not found")

    subset = json.loads((root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json").read_text())
    proof_paths = [item["path"] for item in subset.get("components", {}).get("proofpile_2", {}).get("files", [])]
    proof_split_labels = sorted(
        {
            label
            for path in proof_paths
            for label in ("train", "validation", "test")
            if f"/{label}/" in f"/{path}"
        }
    )
    report = {
        "state": "READY_OFFICIAL_REPOSITORY_WIDE_TRAIN_SCOPE" if not failures else "ERROR",
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "raw_download_contracts": raw_contracts,
        "tokenization_contracts": tokenize_contracts,
        "empty_hf_urls_glob_means_repository_wide_download": default_scope_ok,
        "raw_dataset_root_is_passed_as_train_paths": tokenizer_scope_ok,
        "proofpile_selected_repository_directory_labels": proof_split_labels,
        "interpretation": (
            "Marin pins and downloads the full Proof-Pile-2 repository without hf_urls_glob, then "
            "passes that raw root to default_tokenize with is_validation=False. Therefore repository "
            "directory names such as validation or test remain part of the official pretraining raw "
            "scope; they are not Marin evaluation splits. The locked subset samples from that same scope."
        ),
        "model_evaluation_run": False,
        "training_run": False,
        "failures": failures,
    }
    atomic_json(Path(args.output).resolve(), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
