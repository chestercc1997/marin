"""Export the pinned harness datasets into a portable, verified offline bundle.

Run where the historical Hugging Face datasets cache is accessible, or with
network access. Task prompts and documents are preserved, never substituted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from .eval_model import ROOT, sha256
from .evaluate import install_datasets_compat, verify_harness
from .train import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("paper10", "core13", "v100_10", "all"), default="all")
    parser.add_argument("--source-map", type=Path, help="explicit dataset load arguments, keyed by JSON [path,name]; recorded in manifest")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "DATA_MANIFEST.json"
    if manifest_path.exists():
        raise ValueError("bundle already finalized; choose a new output directory")
    install_datasets_compat()
    verify_harness()
    import datasets
    from lm_eval.tasks import TaskManager
    original = datasets.load_dataset
    source_map = json.loads(args.source_map.read_text()) if args.source_map else {}
    records = {}

    def export(*load_args, **kwargs):
        path = kwargs.get("path", load_args[0] if load_args else None)
        name = kwargs.get("name", load_args[1] if len(load_args) > 1 else None)
        key = json.dumps([path, name])
        relative = "datasets/" + hashlib.sha256(key.encode()).hexdigest()[:20]
        target = args.output / relative
        metadata = target.with_suffix(".json")
        source = source_map.get(key)
        if metadata.exists():
            record = json.loads(metadata.read_text())
            if record["key"] != key or record["source_override"] != source:
                raise ValueError(f"changed dataset source on resume: {key}")
            dataset = datasets.load_from_disk(str(target))
        else:
            if source:
                dataset = original(**source)
            else:
                dataset = original(*load_args, **kwargs)
            if not isinstance(dataset, datasets.DatasetDict):
                raise ValueError(f"expected all dataset splits for {key}")
            temporary = target.with_suffix(".partial")
            dataset.save_to_disk(str(temporary))
            os.replace(temporary, target)
            record = {"key": key, "path": relative, "source_override": source,
                      "original_load_kwargs": kwargs,
                      "splits": {split: {"rows": len(rows), "fingerprint": rows._fingerprint}
                                 for split, rows in dataset.items()}}
            atomic_json(metadata, record)
        records[key] = record
        return dataset

    datasets.load_dataset = export
    protocol = json.loads((ROOT / "configs/evaluation.json").read_text())
    suites = list(protocol["suites"]) if args.suite == "all" else [args.suite]
    tasks = sorted({item["task"] for suite in suites for item in protocol["suites"][suite]["tasks"]})
    manager = TaskManager()
    expected_counts = json.loads((ROOT / "configs/eval_expected_counts.json").read_text())
    def validate_counts(task_dict):
        for name, task in task_dict.items():
            if isinstance(task, dict):
                validate_counts(task)
            else:
                expected = expected_counts.get(task.config.task)
                if expected is None:
                    raise ValueError(f"missing historical sample count: {name}")
                actual = len(task.eval_docs)
                if actual != expected:
                    raise ValueError(f"{name}: {actual} evaluation rows, expected historical {expected}")
    failures = {}
    for task in tasks:
        try:
            task_dict = manager.load_task_or_group([task])
            validate_counts(task_dict)
            print(f"READY {task}", flush=True)
        except Exception as error:
            failures[task] = f"{type(error).__name__}: {error}"
            print(f"FAILED {task}: {error}", flush=True)
    atomic_json(args.output / "PREPARATION_STATUS.json", {"tasks": tasks, "failures": failures})
    if failures:
        raise RuntimeError("evaluation data incomplete; see PREPARATION_STATUS.json; retry reuses exported datasets")
    files = {p.relative_to(args.output).as_posix(): sha256(p)
             for p in sorted((args.output / "datasets").rglob("*")) if p.is_file()}
    atomic_json(manifest_path, {"schema_version": 1, "state": "READY", "suites": suites,
                               "tasks": tasks, "datasets": records, "files": files})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
