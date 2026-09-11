#!/usr/bin/env python3
"""Quarantine non-Marin metadata from the isolated benchmark cache.

This intentionally leaves all dataset payloads and validated Arrow caches in place.
Only unrelated root markers and stale zero-byte lock files encoding the old
ABC-LLM/OLMES cache path are moved outside ..
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--quarantine",
        default="../marin-legacy-quarantine/evaluation_cache_metadata",
    )
    parser.add_argument(
        "--output",
        default="./provenance/evaluation/BENCHMARK_CACHE_SANITIZATION.json",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    cache = root / "data/evaluation/hf_cache"
    quarantine = Path(args.quarantine).resolve()
    output = Path(args.output).resolve()

    candidates = [cache / ".agent_harnesses.json", cache / "PREFETCH_COMPLETE"]
    datasets = cache / "datasets"
    candidates.extend(datasets.glob("*_lpai_ABC-LLM_data_olmes_hf_cache_5a51f5_*.lock"))
    candidates.extend(datasets.glob("*_tmp_marin-hf-fetch.*.lock"))

    moved: list[dict[str, object]] = []
    for source in sorted(set(candidates)):
        if not source.is_file():
            continue
        relative = source.relative_to(cache)
        destination = quarantine / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"quarantine destination already exists: {destination}")
        record = {
            "source": str(source),
            "destination": str(destination),
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
        shutil.move(str(source), str(destination))
        moved.append(record)

    remaining_old_path_locks = sorted(
        str(path.relative_to(cache))
        for path in datasets.glob("*_lpai_ABC-LLM_data_olmes_hf_cache_5a51f5_*.lock")
    )
    remaining_temp_locks = sorted(
        str(path.relative_to(cache)) for path in datasets.glob("*_tmp_marin-hf-fetch.*.lock")
    )
    failures = []
    if (cache / ".agent_harnesses.json").exists():
        failures.append("unrelated .agent_harnesses.json remains")
    if (cache / "PREFETCH_COMPLETE").exists():
        failures.append("old OLMES PREFETCH_COMPLETE remains")
    if remaining_old_path_locks:
        failures.append("old ABC-LLM/OLMES path lock files remain")
    if remaining_temp_locks:
        failures.append("temporary fetch lock files remain")

    manifest = {
        "state": "READY_SANITIZED_METADATA_ONLY" if not failures else "ERROR",
        "checked_at_utc": dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
        "cache": str(cache),
        "quarantine": str(quarantine),
        "policy": (
            "Preserve all dataset payloads and task-validated Arrow caches; move only "
            "unrelated root markers and stale lock metadata encoding old workspace paths."
        ),
        "moved_count": len(moved),
        "moved_bytes": sum(int(item["bytes"]) for item in moved),
        "moved": moved,
        "remaining_old_path_locks": remaining_old_path_locks,
        "remaining_temp_locks": remaining_temp_locks,
        "failures": failures,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    print(
        json.dumps(
            {
                "state": manifest["state"],
                "moved_count": manifest["moved_count"],
                "moved_bytes": manifest["moved_bytes"],
                "failures": failures,
            },
            indent=2,
        )
    )
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
