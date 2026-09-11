#!/usr/bin/env python3
"""Verify completed native Marin/Levanter token caches before training can be enabled."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


OUTPUT_NAMES = {
    "dclm_baseline": "dclm_baseline-0206f1",
    "starcoderdata": "starcoderdata-12f018",
    "proofpile_2": "proofpile_2-4a35c7",
}
FORBIDDEN = ("ABC-LLM_data", "dolma17", "pes2o", "recipe_port")
TOKENIZABLE_SUFFIXES = (
    ".json.gz",
    ".json.zst",
    ".json.zstd",
    ".jsonl.gz",
    ".jsonl.zst",
    ".jsonl.zstd",
    ".parquet",
    ".json",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output", default="./provenance/NATIVE_TOKENIZATION_VERIFICATION.json"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    failures: list[str] = []

    plan = read_json(root / "provenance/NATIVE_TOKENIZATION_PLAN.json") or {}
    tokenizer = read_json(root / "provenance/LLAMA31_TOKENIZER_EQUIVALENCE.json") or {}
    subset_contract = read_json(root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json") or {}
    subset_verification = read_json(
        root / "provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
    ) or {}
    plan_text = json.dumps(plan, sort_keys=True)
    if plan.get("state") != "READY" or plan.get("blockers"):
        failures.append("native tokenization plan was not READY at execution time")
    if plan.get("source_commit") != "97cfef3590679c41908f5b9432d853b0228aac8c":
        failures.append("native tokenization source commit mismatch")
    if plan.get("mixture_weights") != {
        "dclm_baseline": 3.8,
        "starcoderdata": 0.25,
        "proofpile_2": 0.055,
    }:
        failures.append("native tokenization mixture weights mismatch")
    if any(value in plan_text for value in FORBIDDEN):
        failures.append("native tokenization plan contains a prohibited legacy reference")
    if tokenizer.get("state") != "READY_BEHAVIOR_EQUIVALENT":
        failures.append("training tokenizer is not behavior-equivalent to official references")

    cache_results: dict[str, Any] = {}
    try:
        import numpy as np
        from levanter.store import TreeCache
    except Exception as error:
        np = None
        TreeCache = None
        failures.append(f"Levanter cache validation imports failed: {type(error).__name__}: {error}")

    for name, output_name in OUTPUT_NAMES.items():
        component = subset_contract.get("components", {}).get(name, {})
        expected = {
            "output": f"data/tokenized/official_1p2b_1x_subset_v1/{output_name}",
            "text_key": "content" if name == "starcoderdata" else "text",
            "tokenizable_files": component.get("selected_file_count", -1),
            "tokenizable_bytes": component.get("selected_regular_file_bytes", -1),
            "required_tokens": subset_contract.get("component_token_budgets", {})
            .get(name, {})
            .get("required_tokens_with_25pct_margin", -1),
        }
        raw_ok = (
            subset_verification.get("components", {}).get(name, {}).get("state") == "READY"
        )
        if not raw_ok:
            failures.append(f"{name} locked official subset is not READY")

        raw_root = root / "data/views/official_1p2b_1x_subset_v1" / name
        tokenizable_inputs = sorted(
            path
            for path in raw_root.rglob("*")
            if path.is_file() and path.name.lower().endswith(TOKENIZABLE_SUFFIXES)
        ) if raw_root.is_dir() else []
        tokenizable_input_bytes = sum(path.stat().st_size for path in tokenizable_inputs)
        input_inventory_ok = (
            len(tokenizable_inputs) == expected["tokenizable_files"]
            and tokenizable_input_bytes == expected["tokenizable_bytes"]
        )
        if not input_inventory_ok:
            failures.append(f"{name} tokenizable input inventory mismatch")

        planned = plan.get("steps", {}).get(name, {})
        expected_output = root / expected["output"]
        contract_ok = (
            planned.get("output") == str(expected_output)
            and planned.get("text_key") == expected["text_key"]
            and planned.get("validation_paths") == []
            and planned.get("allow_test_in_train") is (name == "proofpile_2")
            and planned.get("expected_tokenizable_input_files") == expected["tokenizable_files"]
            and planned.get("expected_tokenizable_input_bytes") == expected["tokenizable_bytes"]
        )
        if not contract_ok:
            failures.append(f"{name} tokenization step contract mismatch")

        train = expected_output / "train"
        ledger = train / "shard_ledger.json"
        incomplete = sorted(
            str(path.relative_to(expected_output))
            for path in expected_output.rglob("*")
            if path.is_file() and path.name.endswith((".partial", ".incomplete", ".part"))
        ) if expected_output.is_dir() else []
        load_error = None
        data_size = None
        if not ledger.is_file():
            failures.append(f"{name} train/shard_ledger.json is missing")
        if incomplete:
            failures.append(f"{name} contains incomplete cache files")
        if TreeCache is not None and ledger.is_file():
            try:
                cache = TreeCache.load(
                    str(train), exemplar={"input_ids": np.array([0, 1, 2], dtype=np.int32)}
                )
                data_size = int(cache.store.tree["input_ids"].data_size)
                if data_size <= 0:
                    failures.append(f"{name} input_ids cache is empty")
                if data_size < int(expected["required_tokens"]):
                    failures.append(
                        f"{name} token count {data_size} is below required 1.2B/1x margin "
                        f"{expected['required_tokens']}"
                    )
            except Exception as error:
                load_error = f"{type(error).__name__}: {error}"
                failures.append(f"{name} TreeCache load failed: {load_error}")

        files = [path for path in expected_output.rglob("*") if path.is_file()] if expected_output.is_dir() else []
        cache_results[name] = {
            "raw_manifest_ready": raw_ok,
            "raw_subset_contract": str(
                root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json"
            ),
            "raw_root": str(raw_root),
            "tokenizable_input_inventory_ok": input_inventory_ok,
            "tokenizable_input_file_count": len(tokenizable_inputs),
            "tokenizable_input_bytes": tokenizable_input_bytes,
            "expected_tokenizable_input_file_count": expected["tokenizable_files"],
            "expected_tokenizable_input_bytes": expected["tokenizable_bytes"],
            "step_contract_ok": contract_ok,
            "allow_test_in_train": planned.get("allow_test_in_train"),
            "output": str(expected_output),
            "ledger": str(ledger),
            "ledger_present": ledger.is_file(),
            "cache_file_count": len(files),
            "cache_regular_file_bytes": sum(path.stat().st_size for path in files),
            "input_ids_data_size": data_size,
            "required_tokens_with_25pct_margin": expected["required_tokens"],
            "token_count_ready": (
                data_size is not None and data_size >= int(expected["required_tokens"])
            ),
            "tree_cache_load_error": load_error,
            "incomplete_files": incomplete,
        }

    report = {
        "state": "READY" if not failures else "ERROR",
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source_commit": "97cfef3590679c41908f5b9432d853b0228aac8c",
        "plan": str(root / "provenance/NATIVE_TOKENIZATION_PLAN.json"),
        "tokenizer_equivalence": str(root / "provenance/LLAMA31_TOKENIZER_EQUIVALENCE.json"),
        "components": cache_results,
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
