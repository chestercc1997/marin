#!/usr/bin/env python3
"""Verify the training tokenizer against all three official Marin references."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REFERENCE_NAMES = ("adamw_130m_1", "adamw_300m_1", "adamw_520m_1")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_merges(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        if isinstance(value, list) and len(value) == 2:
            result.append(" ".join(value))
        elif isinstance(value, str):
            result.append(value)
        else:
            raise ValueError(f"unsupported merge representation: {value!r}")
    return result


def special_content(value: Any) -> Any:
    return value.get("content") if isinstance(value, dict) else value


def compare(training_dir: Path, reference_dir: Path) -> dict[str, Any]:
    training = json.loads((training_dir / "tokenizer.json").read_text())
    reference = json.loads((reference_dir / "tokenizer.json").read_text())
    training_model = dict(training["model"])
    reference_model = dict(reference["model"])
    training_merges = normalized_merges(training_model.pop("merges"))
    reference_merges = normalized_merges(reference_model.pop("merges"))
    training_config = json.loads((training_dir / "tokenizer_config.json").read_text())
    reference_config = json.loads((reference_dir / "tokenizer_config.json").read_text())
    training_special = json.loads((training_dir / "special_tokens_map.json").read_text())
    reference_special = json.loads((reference_dir / "special_tokens_map.json").read_text())

    config_differences = {
        key: [training_config.get(key), reference_config.get(key)]
        for key in sorted(set(training_config) | set(reference_config))
        if training_config.get(key) != reference_config.get(key)
    }
    allowed_config_differences = {"extra_special_tokens"}
    checks = {
        "top_level_components": {key: training.get(key) for key in training if key != "model"}
        == {key: reference.get(key) for key in reference if key != "model"},
        "model_except_merge_representation": training_model == reference_model,
        "normalized_merges": training_merges == reference_merges,
        "merge_count": len(training_merges) == 280147,
        "base_vocab_count": len(training_model["vocab"]) == 128000,
        "added_token_count": len(training["added_tokens"]) == 256,
        "effective_vocab_size": len(training_model["vocab"]) + len(training["added_tokens"]) == 128256,
        "tokenizer_config_only_allowed_difference": set(config_differences) <= allowed_config_differences,
        "bos_token": special_content(training_special.get("bos_token"))
        == special_content(reference_special.get("bos_token")),
        "eos_token": special_content(training_special.get("eos_token"))
        == special_content(reference_special.get("eos_token")),
    }
    return {
        "reference": str(reference_dir),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "training_tokenizer_sha256": sha256(training_dir / "tokenizer.json"),
        "reference_tokenizer_sha256": sha256(reference_dir / "tokenizer.json"),
        "config_differences": config_differences,
        "merge_representation": {
            "training": type(training["model"]["merges"][0]).__name__,
            "reference": type(reference["model"]["merges"][0]).__name__,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-tokenizer", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    references = {
        name: compare(args.training_tokenizer, args.reference_root / name) for name in REFERENCE_NAMES
    }
    failures = [name for name, result in references.items() if not result["all_checks_pass"]]
    report = {
        "state": "READY_BEHAVIOR_EQUIVALENT" if not failures else "ERROR",
        "claim": "Behavior-equivalent to every official published Marin optimizer-paper tokenizer export; not byte-identical.",
        "training_tokenizer": str(args.training_tokenizer),
        "references": references,
        "failures": failures,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".partial")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    print(rendered, end="")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
