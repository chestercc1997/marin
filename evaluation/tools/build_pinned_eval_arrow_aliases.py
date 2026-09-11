#!/usr/bin/env python3
"""Build task-ready Arrow caches from already verified pinned HF snapshots."""

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import json
import shutil
from pathlib import Path

from datasets import load_dataset


ROOT = repo_path()
CACHE = ROOT / "data/evaluation/hf_cache"
BUILD = ROOT / "tmp/pinned_eval_arrow_build_20260810"

BBH_COMMIT = "b5306be6f827cfafbb545ff5a51f96916029b0fd"
MMLU_PRO_COMMIT = "3373e0b32277875b8db2aa555a333b78a08477ea"

BBH_CONFIGS = (
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "movie_recommendation",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
    "word_sorting",
)


def materialize(
    snapshot: Path,
    config: str | None,
    target_dataset: str,
    arrow_prefix: str,
    commit: str,
):
    dataset = load_dataset(str(snapshot), config, cache_dir=str(BUILD))
    first_cache = Path(next(iter(dataset.cache_files.values()))[0]["filename"])
    source = first_cache.parent
    target_config = config or "default"
    target = CACHE / "datasets" / target_dataset / target_config / "0.0.0" / commit
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, dirs_exist_ok=True)
    for split, files in dataset.cache_files.items():
        source_arrow = target / Path(files[0]["filename"]).name
        target_arrow = target / f"{arrow_prefix}-{split}.arrow"
        if source_arrow != target_arrow:
            source_arrow.replace(target_arrow)
    return {
        "config": target_config,
        "rows": {split: len(rows) for split, rows in dataset.items()},
        "source_snapshot": str(snapshot),
        "target_cache": str(target),
    }


def main():
    bbh_snapshot = CACHE / "hub/datasets--SaylorTwift--bbh/snapshots" / BBH_COMMIT
    mmlu_pro_snapshot = CACHE / "hub/datasets--TIGER-Lab--MMLU-Pro/snapshots" / MMLU_PRO_COMMIT
    entries = [
        materialize(bbh_snapshot, config, "SaylorTwift___bbh", "bbh", BBH_COMMIT)
        for config in BBH_CONFIGS
    ]
    entries.append(
        materialize(
            mmlu_pro_snapshot,
            None,
            "TIGER-Lab___mmlu-pro",
            "mmlu-pro",
            MMLU_PRO_COMMIT,
        )
    )
    manifest = ROOT / "evaluation/manifests/pinned_arrow_aliases.json"
    manifest.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(f"READY={len(entries)}/{len(entries)} MANIFEST={manifest}")


if __name__ == "__main__":
    main()
