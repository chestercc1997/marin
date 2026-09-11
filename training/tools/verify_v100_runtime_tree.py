#!/usr/bin/env python3
"""Create or verify the immutable Marin runtime source-tree manifest."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))


import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


IGNORED_DIRECTORY_NAMES = {".git", ".mypy_cache", ".pytest_cache", "__pycache__"}
IGNORED_FILE_SUFFIXES = (".pyc", ".pyo")
INCOMPLETE_FILE_SUFFIXES = (".partial", ".part", ".tmp")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def inventory(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[str] = []
    files: list[dict[str, Any]] = []
    if not root.is_dir():
        return [], [f"runtime root is not a directory: {root}"]
    for path in sorted(root.rglob("*")):
        relative_path = path.relative_to(root)
        if any(part in IGNORED_DIRECTORY_NAMES for part in relative_path.parts):
            continue
        if path.is_symlink():
            failures.append(f"runtime symlink is forbidden: {relative_path.as_posix()}")
            continue
        if not path.is_file() or path.name.endswith(IGNORED_FILE_SUFFIXES):
            continue
        relative = relative_path.as_posix()
        if path.name.endswith(INCOMPLETE_FILE_SUFFIXES):
            failures.append(f"incomplete runtime file suffix: {relative}")
        files.append({"path": relative, "size": path.stat().st_size, "sha256": sha256_file(path)})
    if not files:
        failures.append("runtime tree contains no regular source files")
    return files, failures


def build_record(root: Path) -> dict[str, Any]:
    files, failures = inventory(root)
    pin_path = root / "PINNED_COMMIT"
    pinned_commit = pin_path.read_text().strip() if pin_path.is_file() else None
    if not isinstance(pinned_commit, str) or len(pinned_commit) != 40:
        failures.append("PINNED_COMMIT is missing or invalid")
    return {
        "schema_version": 1,
        "state": "READY" if not failures else "ERROR",
        "root_contract": "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime",
        "pinned_commit": pinned_commit,
        "file_count": len(files),
        "total_bytes": sum(entry["size"] for entry in files),
        "tree_sha256": canonical_sha256(files),
        "ignored_generated_paths": sorted(IGNORED_DIRECTORY_NAMES),
        "ignored_generated_suffixes": list(IGNORED_FILE_SUFFIXES),
        "files": files,
        "failures": failures,
    }


def verify(root: Path, manifest_path: Path) -> dict[str, Any]:
    try:
        expected = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return {"state": "ERROR", "failures": [f"cannot read runtime manifest: {error}"]}
    actual = build_record(root)
    failures = list(actual["failures"])
    if expected.get("schema_version") != 1 or expected.get("state") != "READY":
        failures.append("reference runtime manifest is not schema_version=1 and READY")
    for field in ("root_contract", "pinned_commit", "file_count", "total_bytes", "tree_sha256", "files"):
        if actual.get(field) != expected.get(field):
            failures.append(f"runtime manifest mismatch: {field}")
    return {
        "state": "READY" if not failures else "ERROR",
        "root": str(root.resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "pinned_commit": actual.get("pinned_commit"),
        "file_count": actual.get("file_count"),
        "total_bytes": actual.get("total_bytes"),
        "tree_sha256": actual.get("tree_sha256"),
        "failures": failures,
    }


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest.resolve()
    if args.create:
        if manifest.exists():
            parser.error(f"refusing to overwrite existing manifest: {manifest}")
        record = build_record(root)
        record["created_at_utc"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
        if record["state"] == "READY":
            atomic_json(manifest, record)
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0 if record["state"] == "READY" else 2
    result = verify(root, manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] == "READY" else 2


if __name__ == "__main__":
    sys.exit(main())
