#!/usr/bin/env python3
"""Resolve Marin's official lm-eval tasks and validate dataset splits only.

This script intentionally never imports a model backend and never calls the
lm-eval evaluator.  Constructing the task objects is enough to resolve their
official dataset builders into the isolated Hugging Face cache.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


PAPER_TASKS = (
    "lambada_openai",
    "openbookqa",
    "winogrande",
    "piqa",
    "boolq",
    "wsc273",
    "hellaswag",
    "arc_challenge",
    "arc_easy",
    "copa",
)

COMMUNITY_CORE_TASKS = (
    "agieval_lsat_ar",
    "arc_easy",
    "arc_challenge",
    "boolq",
    "commonsense_qa",
    "copa",
    "hellaswag",
    "lambada_openai",
    "openbookqa",
    "piqa",
    "wsc273",
    "winogrande",
)

COMMUNITY_EXTENDED_TASKS = (
    "leaderboard_bbh",
    "leaderboard_gpqa",
    "mmlu",
    "leaderboard_mmlu_pro",
    "bbh_cot_fewshot",
    "gsm8k_cot",
    "nq_open",
    "triviaqa",
)


def flatten_tasks(value: Any):
    if isinstance(value, Mapping):
        for child in value.values():
            yield from flatten_tasks(child)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for child in value:
            yield from flatten_tasks(child)
    elif hasattr(value, "dataset"):
        yield value


def split_counts(task_dict: Any) -> dict[str, int]:
    totals: dict[str, int] = {}
    for task in flatten_tasks(task_dict):
        dataset = getattr(task, "dataset", None)
        if dataset is None:
            continue
        if isinstance(dataset, Mapping) or hasattr(dataset, "items"):
            for split, rows in dataset.items():
                try:
                    count = len(rows)
                except TypeError:
                    count = -1
                totals[str(split)] = totals.get(str(split), 0) + count
    return totals


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--suite",
        choices=("paper", "community-core", "community-extended", "all"),
        default="all",
    )
    parser.add_argument("--harness-commit", required=True)
    args = parser.parse_args()

    cache = Path(args.cache).resolve()
    manifest_path = Path(args.manifest).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    # Marin 97cfef3 locks datasets==3.6.0 while its historical harness still
    # passes ``trust_remote_code``. Datasets 3.6 removed that keyword entirely.
    # Dropping only this obsolete loader flag preserves dataset path/config/
    # split and makes the historical task data resolvable without changing the
    # benchmark definition.
    import datasets as hf_datasets

    original_load_dataset = hf_datasets.load_dataset

    def load_dataset_without_removed_kwarg(*load_args, **load_kwargs):
        load_kwargs.pop("trust_remote_code", None)
        return original_load_dataset(*load_args, **load_kwargs)

    hf_datasets.load_dataset = load_dataset_without_removed_kwarg

    from lm_eval.tasks import TaskManager, get_task_dict

    suites = {
        "paper": PAPER_TASKS,
        "community-core": COMMUNITY_CORE_TASKS,
        "community-extended": COMMUNITY_EXTENDED_TASKS,
    }
    selected = suites if args.suite == "all" else {args.suite: suites[args.suite]}
    manager = TaskManager()
    entries: list[dict[str, object]] = []

    for suite, tasks in selected.items():
        for task_name in tasks:
            started = time.time()
            entry: dict[str, object] = {
                "suite": suite,
                "task": task_name,
                "harness_commit": args.harness_commit,
                "compatibility_shim": "drop_removed_datasets_trust_remote_code_kwarg",
                "state": "ERROR",
            }
            try:
                task_dict = get_task_dict([task_name], task_manager=manager)
                counts = split_counts(task_dict)
                if not counts:
                    raise RuntimeError("task resolved without an inspectable dataset split")
                if not any(count > 0 for count in counts.values()):
                    raise RuntimeError(f"all task dataset splits are empty: {counts}")
                entry.update(state="READY", split_rows=counts)
            except Exception as error:  # isolate failures so missing tasks are explicit
                entry["error"] = f"{type(error).__name__}: {error}"
            entry["elapsed_seconds"] = round(time.time() - started, 3)
            entries.append(entry)
            temporary = manifest_path.with_suffix(manifest_path.suffix + ".partial")
            temporary.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
            temporary.replace(manifest_path)
            print(json.dumps(entry, sort_keys=True), flush=True)

    ready = sum(entry["state"] == "READY" for entry in entries)
    print(f"READY={ready}/{len(entries)} MANIFEST={manifest_path}", flush=True)
    return 0 if ready == len(entries) else 2


if __name__ == "__main__":
    raise SystemExit(main())
