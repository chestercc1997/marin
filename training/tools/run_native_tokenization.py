#!/usr/bin/env python3
"""Fail-closed local materialization of the pinned Marin DCLM mixture caches."""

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
GATE = ROOT / "data/manifests/TRAINING_DATA_GATE_20260810.json"
SUBSET_CONTRACT = ROOT / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json"
SUBSET_VERIFICATION = ROOT / "provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
ENV_STATUS = ROOT / "provenance/env_status/marin-97cfef-cuda12.status.tsv"
SOURCE_CONTRACT = ROOT / "provenance/OFFICIAL_1X_CONTRACT_VERIFICATION.json"
RUNTIME_CONTRACT = ROOT / "provenance/OFFICIAL_1X_RUNTIME_CONTRACT_VERIFICATION.json"
PLAN = ROOT / "provenance/NATIVE_TOKENIZATION_PLAN.json"
VERIFICATION = ROOT / "provenance/NATIVE_TOKENIZATION_VERIFICATION.json"
TOKENIZER = ROOT / "data/tokenizer/llama3_1_8b"
SOURCE_RAW = {
    "dclm_baseline": ROOT / "data/raw/dclm_baseline_official_a3b142c",
    "starcoderdata": ROOT / "data/raw/starcoderdata_9fc30b5",
    "proofpile_2": ROOT / "data/raw/proof_pile_2_901a927",
}
RAW = {
    name: ROOT / "data/views/official_1p2b_1x_subset_v1" / name
    for name in SOURCE_RAW
}
TOKENIZED = {
    "dclm_baseline": ROOT / "data/tokenized/official_1p2b_1x_subset_v1/dclm_baseline-0206f1",
    "starcoderdata": ROOT / "data/tokenized/official_1p2b_1x_subset_v1/starcoderdata-12f018",
    "proofpile_2": ROOT / "data/tokenized/official_1p2b_1x_subset_v1/proofpile_2-4a35c7",
}


def read_status(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    result = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("\t")
        if separator:
            result[key] = value
    return result


def readiness() -> tuple[dict, list[str]]:
    gate = json.loads(GATE.read_text())
    subset = json.loads(SUBSET_VERIFICATION.read_text()) if SUBSET_VERIFICATION.is_file() else {}
    blockers = []
    for component in SOURCE_RAW:
        state = subset.get("components", {}).get(component, {}).get("state", "MISSING")
        if state != "READY":
            blockers.append(f"{component}={state}")
    if gate["tokenizer"]["state"] != "READY_BEHAVIOR_EQUIVALENT":
        blockers.append(f"tokenizer={gate['tokenizer']['state']}")
    environment = read_status(ENV_STATUS)
    if environment.get("state") != "READY":
        blockers.append(f"environment={environment.get('state', 'MISSING')}")
    for label, path in (("source_contract", SOURCE_CONTRACT), ("runtime_contract", RUNTIME_CONTRACT)):
        value = json.loads(path.read_text()) if path.is_file() else {}
        if value.get("strict_contract_ok") is not True:
            blockers.append(f"{label}={value.get('state', 'MISSING')}")
    for name, path in SOURCE_RAW.items():
        if not path.is_dir():
            blockers.append(f"missing_raw_path:{name}:{path}")
    return gate, blockers


def ensure_subset_views(contract: dict) -> None:
    for name, source_root in SOURCE_RAW.items():
        view_root = RAW[name]
        expected_relatives = {Path(item["path"]) for item in contract["components"][name]["files"]}
        view_root.mkdir(parents=True, exist_ok=True)
        existing = {
            path.relative_to(view_root)
            for path in view_root.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        unexpected = sorted(existing - expected_relatives)
        if unexpected:
            raise RuntimeError(f"subset view {name} contains unexpected files: {unexpected[:10]}")
        for relative in sorted(expected_relatives):
            source = source_root / relative
            destination = view_root / relative
            if not source.is_file():
                raise RuntimeError(f"locked subset source missing: {source}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_symlink():
                if destination.resolve() != source.resolve():
                    raise RuntimeError(f"subset view symlink mismatch: {destination}")
            elif destination.exists():
                raise RuntimeError(f"subset view path is not a symlink: {destination}")
            else:
                destination.symlink_to(source)


def plan() -> dict:
    contract = json.loads(SUBSET_CONTRACT.read_text())
    return {
        "state": "CONTRACT_ONLY",
        "source_commit": "97cfef3590679c41908f5b9432d853b0228aac8c",
        "runtime_source": str(RUNTIME_SOURCE),
        "tokenizer": str(TOKENIZER),
        "tokenizer_policy": (
            "Local behavior-equivalent export of meta-llama/Meta-Llama-3.1-8B; "
            "equivalence evidence is mandatory."
        ),
        "mixture_weights": {"dclm_baseline": 3.8, "starcoderdata": 0.25, "proofpile_2": 0.055},
        "subset_contract": str(SUBSET_CONTRACT),
        "subset_policy": "official pinned shard subset for Marin optimizer-study 1.2B/1x upper bound",
        "total_training_tokens_upper_bound": contract["total_training_tokens"],
        "steps": {
            name: {
                "source_raw": str(SOURCE_RAW[name]),
                "raw": str(RAW[name]),
                "output": str(TOKENIZED[name]),
                "text_key": "content" if name == "starcoderdata" else "text",
                "validation_paths": [],
                "allow_test_in_train": name == "proofpile_2",
                "expected_tokenizable_input_files": contract["components"][name]["selected_file_count"],
                "expected_tokenizable_input_bytes": contract["components"][name]["selected_regular_file_bytes"],
                "required_tokens_with_25pct_margin": contract["component_token_budgets"][name][
                    "required_tokens_with_25pct_margin"
                ],
            }
            for name in RAW
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    _, blockers = readiness()
    value = plan() | {"state": "BLOCKED_INPUTS" if blockers else "READY", "blockers": blockers}
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    temporary = PLAN.with_suffix(PLAN.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(PLAN)
    print(json.dumps(value, indent=2, sort_keys=True), flush=True)
    if blockers:
        return 23
    if args.dry_run:
        return 0

    ensure_subset_views(json.loads(SUBSET_CONTRACT.read_text()))

    os.environ.setdefault("MARIN_PREFIX", str(ROOT))
    os.environ["PYTHONPATH"] = str(RUNTIME_SOURCE)
    os.environ["WANDB_MODE"] = "offline"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(RUNTIME_SOURCE))
    from levanter.data.text import TextLmDatasetFormat

    from experiments.defaults import default_tokenize
    from marin.execution.executor import ExecutorMainConfig, executor_main

    components_with_default_ray_pip = {
        "dclm_baseline": default_tokenize(
            name="dclm_baseline",
            dataset=str(RAW["dclm_baseline"]),
            tokenizer=str(TOKENIZER),
        ).with_output_path(str(TOKENIZED["dclm_baseline"])),
        "starcoderdata": default_tokenize(
            name="starcoderdata",
            dataset=str(RAW["starcoderdata"]),
            tokenizer=str(TOKENIZER),
            format=TextLmDatasetFormat(text_key="content"),
        ).with_output_path(str(TOKENIZED["starcoderdata"])),
        "proofpile_2": default_tokenize(
            name="proofpile_2",
            dataset=str(RAW["proofpile_2"]),
            tokenizer=str(TOKENIZER),
        ).with_output_path(str(TOKENIZED["proofpile_2"])),
    }
    # The pinned official ProofPile-2 corpus includes its own arXiv
    # ``test``/``validation`` directory names as pretraining material.  Marin's
    # URL guard requires this narrowly scoped, explicit opt-in when rebuilding
    # the official cache from raw files.
    proofpile_step = components_with_default_ray_pip["proofpile_2"]
    components_with_default_ray_pip["proofpile_2"] = dataclasses.replace(
        proofpile_step,
        config=dataclasses.replace(proofpile_step.config, allow_test_in_train=True),
    )
    components = {
        name: dataclasses.replace(step, pip_dependency_groups=None)
        for name, step in components_with_default_ray_pip.items()
    }
    executor_main(
        ExecutorMainConfig(
            prefix=str(ROOT),
            executor_info_base_path=str(ROOT / "training/executor_records"),
            # Deterministic cache steps may be retried after an interrupted or
            # fail-closed attempt; completed caches still remain idempotent.
            force_run_failed=True,
        ),
        steps=list(components.values()),
        description="Native Marin tokenization of locked official 1.2B/1x subset",
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "training/tools/verify_native_tokenization.py"),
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
