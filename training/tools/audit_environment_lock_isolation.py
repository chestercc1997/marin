#!/usr/bin/env python3
"""Audit the pinned Marin environment lock for external local-path contamination."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any


COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
EXPECTED_GIT = {
    "datatrove": "https://github.com/nelson-liu/datatrove?rev=ray_executor_dedup_logging#e98176e5b7d9e253f4388b5e79b6e45c37af5dab",
    "kenlm": "https://github.com/FredHaa/kenlm?rev=fix-build-with-cmake-4.0#78f664fb3dafe1468d868d71faf19534530698d5",
    "lm-eval": "https://github.com/stanford-crfm/lm-evaluation-harness.git#0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c",
    "scalax": "https://github.com/Sea-Snell/scalax.git#8cf9ceabe30d4c4274df3c09aae2f66b59fbce3c",
    "warcio": "https://github.com/nelson-liu/warcio?rev=brotlicffi#04f78f47def4ee4539cd3112956513a763d41612",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    lock_path = source_root / "uv.lock"
    pyproject_path = source_root / "pyproject.toml"
    lock_text = lock_path.read_text()
    pyproject_text = pyproject_path.read_text()
    lock = tomllib.loads(lock_text)
    packages = lock.get("package", [])
    failures: list[str] = []
    source_counts: Counter[str] = Counter()
    git_sources: dict[str, str] = {}
    editable_sources: dict[str, str] = {}
    registry_sources: set[str] = set()
    unexpected_sources: list[dict[str, Any]] = []

    for package in packages:
        name = package.get("name")
        source = package.get("source", {})
        if len(source) != 1:
            unexpected_sources.append({"name": name, "source": source})
            continue
        kind, value = next(iter(source.items()))
        source_counts[kind] += 1
        if kind == "registry":
            registry_sources.add(value)
        elif kind == "git":
            git_sources[name] = value
        elif kind == "editable":
            editable_sources[name] = value
        else:
            unexpected_sources.append({"name": name, "source": source})

    dolma = next((package for package in packages if package.get("name") == "dolma"), {})
    if len(packages) != 401:
        failures.append(f"package count changed: {len(packages)}")
    if source_counts != Counter({"registry": 395, "git": 5, "editable": 1}):
        failures.append(f"source counts changed: {dict(source_counts)}")
    if registry_sources != {"https://pypi.org/simple"}:
        failures.append(f"unexpected registry sources: {sorted(registry_sources)}")
    if git_sources != EXPECTED_GIT:
        failures.append("Git source allowlist or pinned commits changed")
    if editable_sources != {"marin": "."}:
        failures.append(f"editable sources are not only Marin '.': {editable_sources}")
    if unexpected_sources:
        failures.append("unexpected package source kinds are present")
    combined = lock_text + "\n" + pyproject_text
    prohibited_references = [
        value
        for value in (
            "ABC-LLM_data",
            "olmo_ddp",
            "marin-legacy-quarantine",
            "recipe_port",
        )
        if value in combined
    ]
    if prohibited_references:
        failures.append(f"prohibited external references: {prohibited_references}")
    if dolma.get("version") != "1.0.8" or dolma.get("source") != {
        "registry": "https://pypi.org/simple"
    }:
        failures.append("official Dolma tooling dependency changed")

    result = {
        "state": "READY_LOCK_ISOLATED" if not failures else "ERROR",
        "source_commit": COMMIT,
        "source_root": str(source_root),
        "uv_lock_sha256": sha256(lock_path),
        "pyproject_sha256": sha256(pyproject_path),
        "package_count": len(packages),
        "source_counts": dict(source_counts),
        "registry_sources": sorted(registry_sources),
        "git_sources": git_sources,
        "editable_sources": editable_sources,
        "unexpected_sources": unexpected_sources,
        "prohibited_external_references": prohibited_references,
        "official_dolma_tooling_dependency": {
            "name": dolma.get("name"),
            "version": dolma.get("version"),
            "source": dolma.get("source"),
            "classification": (
                "official Marin software dependency; not evidence of Dolma17 or peS2o training data"
            ),
        },
        "install_contract": {
            "frozen": True,
            "extras": ["cuda12", "tokenize-train"],
            "default_groups": False,
            "environment_path": "./envs/marin-97cfef-cuda12",
        },
        "failures": failures,
    }
    write_json(Path(args.output), result)
    print(json.dumps({"state": result["state"], "failure_count": len(failures)}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
