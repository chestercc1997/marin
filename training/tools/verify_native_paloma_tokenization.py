#!/usr/bin/env python3
"""Verify all official Marin Paloma validation caches without model evaluation."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import json
from pathlib import Path


PALOMA_COMMIT = "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output", default="./provenance/PALOMA_TOKENIZATION_VERIFICATION.json"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    failures: list[str] = []
    raw = read_json(root / "data/manifests/paloma_65cd6fc.json")
    plan = read_json(root / "provenance/PALOMA_TOKENIZATION_PLAN.json")
    if not (
        raw.get("state") == "READY"
        and raw.get("repo_id") == "allenai/paloma"
        and raw.get("resolved_commit") == PALOMA_COMMIT
        and not raw.get("failures")
    ):
        failures.append("Paloma exact raw manifest is not READY")
    if plan.get("state") != "READY" or plan.get("blockers"):
        failures.append("Paloma tokenization plan was not READY at execution time")
    if plan.get("subset_count") != 16 or len(plan.get("steps", {})) != 16:
        failures.append("Paloma plan does not contain the official 16 subsets")

    try:
        import numpy as np
        from levanter.store import TreeCache
    except Exception as error:
        np = None
        TreeCache = None
        failures.append(f"Levanter cache validation imports failed: {type(error).__name__}: {error}")

    results = {}
    for name, step in sorted(plan.get("steps", {}).items()):
        raw_glob = Path(step.get("raw_glob", ""))
        actual_inputs = sorted(raw_glob.parent.glob(raw_glob.name)) if raw_glob.name else []
        actual_relative = [str(path.relative_to(root / "data/raw/paloma_65cd6fc")) for path in actual_inputs]
        inventory_ok = (
            actual_relative == step.get("matched_files")
            and len(actual_inputs) == step.get("matched_file_count")
            and sum(path.stat().st_size for path in actual_inputs)
            == step.get("matched_regular_file_bytes")
            and bool(actual_inputs)
        )
        if not inventory_ok:
            failures.append(f"{name} raw validation inventory mismatch")
        cache_root = Path(step.get("output", ""))
        ledger = cache_root / "validation/shard_ledger.json"
        incomplete = sorted(
            str(path.relative_to(cache_root))
            for path in cache_root.rglob("*")
            if path.is_file() and path.name.endswith((".partial", ".part", ".incomplete"))
        ) if cache_root.is_dir() else []
        if not ledger.is_file():
            failures.append(f"{name} validation/shard_ledger.json is missing")
        if incomplete:
            failures.append(f"{name} contains incomplete cache files")
        data_size = None
        load_error = None
        if TreeCache is not None and ledger.is_file():
            try:
                cache = TreeCache.load(
                    str(cache_root / "validation"),
                    exemplar={"input_ids": np.array([0, 1, 2], dtype=np.int32)},
                )
                data_size = int(cache.store.tree["input_ids"].data_size)
                if data_size <= 0:
                    failures.append(f"{name} validation cache is empty")
            except Exception as error:
                load_error = f"{type(error).__name__}: {error}"
                failures.append(f"{name} TreeCache load failed: {load_error}")
        results[name] = {
            "input_inventory_ok": inventory_ok,
            "input_file_count": len(actual_inputs),
            "ledger_present": ledger.is_file(),
            "input_ids_data_size": data_size,
            "tree_cache_load_error": load_error,
            "incomplete_files": incomplete,
        }

    report = {
        "state": "READY" if not failures else "ERROR",
        "source_commit": "97cfef3590679c41908f5b9432d853b0228aac8c",
        "paloma_resolved_commit": PALOMA_COMMIT,
        "subset_count": len(results),
        "model_evaluation_run": False,
        "subsets": results,
        "failures": failures,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    print(json.dumps({"state": report["state"], "failures": failures}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
