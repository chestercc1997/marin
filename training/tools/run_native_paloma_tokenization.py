#!/usr/bin/env python3
"""Fail-closed materialization of official Marin Paloma validation caches."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = repo_path()
RUNTIME_SOURCE = ROOT / "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime"
RAW = ROOT / "data/raw/paloma_65cd6fc"
RAW_MANIFEST = ROOT / "data/manifests/paloma_65cd6fc.json"
TOKENIZER = ROOT / "data/tokenizer/llama3_1_8b"
ENV_STATUS = ROOT / "provenance/env_status/marin-97cfef-cuda12.status.tsv"
PLAN = ROOT / "provenance/PALOMA_TOKENIZATION_PLAN.json"
VERIFICATION = ROOT / "provenance/PALOMA_TOKENIZATION_VERIFICATION.json"
PALOMA_COMMIT = "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6"
SUBSETS = {
    "4chan": "4chan_meta_sep",
    "c4_100_domains": "c4_100_domains",
    "c4_en": "c4_en",
    "dolma-v1_5": "dolma-v1_5",
    "dolma_100_programing_languages": "dolma_100_programing_languages",
    "dolma_100_subreddits": "dolma_100_subreddits",
    "falcon-refinedweb": "falcon-refinedweb",
    "gab": "gab",
    "m2d2_s2orc_unsplit": "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit": "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep": "manosphere_meta_sep",
    "mc4": "mc4",
    "ptb": "ptb",
    "redpajama": "redpajama",
    "twitterAAE_HELM_fixed": "twitterAAE_HELM_fixed",
    "wikitext_103": "wikitext_103",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def read_status(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, separator, value = line.partition("\t")
            if separator:
                result[key] = value
    return result


def matched_inputs(path_part: str) -> list[Path]:
    return sorted((RAW / path_part / "val").glob("val*.jsonl.gz"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    blockers: list[str] = []
    raw = read_json(RAW_MANIFEST)
    if not (
        raw.get("state") == "READY"
        and raw.get("repo_id") == "allenai/paloma"
        and raw.get("resolved_commit") == PALOMA_COMMIT
        and not raw.get("failures")
    ):
        blockers.append("paloma_raw=NOT_READY_EXACT_OFFICIAL_SNAPSHOT")
    if read_status(ENV_STATUS).get("state") != "READY":
        blockers.append("environment=NOT_READY")
    tokenizer = read_json(ROOT / "provenance/LLAMA31_TOKENIZER_EQUIVALENCE.json")
    if tokenizer.get("state") != "READY_BEHAVIOR_EQUIVALENT":
        blockers.append("tokenizer=NOT_READY_BEHAVIOR_EQUIVALENT")
    for label in ("OFFICIAL_1X_CONTRACT_VERIFICATION.json", "OFFICIAL_1X_RUNTIME_CONTRACT_VERIFICATION.json"):
        if read_json(ROOT / "provenance" / label).get("strict_contract_ok") is not True:
            blockers.append(f"contract={label}:NOT_READY")

    steps = {}
    for name, path_part in SUBSETS.items():
        inputs = matched_inputs(path_part) if RAW.is_dir() else []
        if raw.get("state") == "READY" and not inputs:
            blockers.append(f"paloma_subset={name}:NO_VALIDATION_INPUTS")
        steps[name] = {
            "raw_glob": str(RAW / path_part / "val/val*.jsonl.gz"),
            "matched_files": [str(path.relative_to(RAW)) for path in inputs],
            "matched_file_count": len(inputs),
            "matched_regular_file_bytes": sum(path.stat().st_size for path in inputs),
            "output": str(ROOT / "data/tokenized/paloma" / name),
            "split": "validation",
            "text_key": "text",
        }
    plan = {
        "state": "BLOCKED_INPUTS" if blockers else "READY",
        "blockers": blockers,
        "source_commit": "97cfef3590679c41908f5b9432d853b0228aac8c",
        "paloma_repo_id": "allenai/paloma",
        "paloma_revision": "65cd6fc",
        "paloma_resolved_commit": PALOMA_COMMIT,
        "tokenizer": str(TOKENIZER),
        "subset_count": len(SUBSETS),
        "steps": steps,
    }
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    temporary = PLAN.with_suffix(PLAN.suffix + ".partial")
    temporary.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    temporary.replace(PLAN)
    print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
    if blockers:
        return 23
    if args.dry_run:
        return 0

    os.environ["MARIN_PREFIX"] = str(ROOT)
    os.environ["PYTHONPATH"] = str(RUNTIME_SOURCE)
    os.environ["WANDB_MODE"] = "offline"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(RUNTIME_SOURCE))
    from experiments.defaults import default_tokenize
    from marin.execution.executor import ExecutorMainConfig, executor_main

    components = []
    for name, path_part in SUBSETS.items():
        step = default_tokenize(
            name=f"paloma/{name}",
            dataset=str(RAW / path_part / "val/val*.jsonl.gz"),
            tokenizer=str(TOKENIZER),
            is_validation=True,
        ).with_output_path(str(ROOT / "data/tokenized/paloma" / name))
        components.append(dataclasses.replace(step, pip_dependency_groups=None))
    executor_main(
        ExecutorMainConfig(
            prefix=str(ROOT),
            executor_info_base_path=str(ROOT / "training/executor_records"),
            force_run_failed=False,
        ),
        steps=components,
        description="Native Marin tokenization of the official 16-subset Paloma validation suite",
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "training/tools/verify_native_paloma_tokenization.py"),
            "--root",
            str(ROOT),
            "--output",
            str(VERIFICATION),
        ],
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
