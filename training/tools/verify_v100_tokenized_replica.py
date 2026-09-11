#!/usr/bin/env python3
"""Create or verify a strict file manifest for the three tokenized caches."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))


import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any


COMPONENTS = (
    "dclm_baseline-0206f1",
    "starcoderdata-12f018",
    "proofpile_2-4a35c7",
)
NODE_ALIASES = ("zju-k39", "zju-k42", "zju-k51", "zju-k53")
ROOT_CONTRACT = "data/tokenized/official_1p2b_1x_subset_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[str] = []
    files: list[dict[str, Any]] = []
    if not root.is_dir():
        return [], [f"tokenized root is not a directory: {root}"]
    present_components = sorted(path.name for path in root.iterdir() if path.is_dir())
    if present_components != sorted(COMPONENTS):
        failures.append(f"component directories={present_components!r}, expected={sorted(COMPONENTS)!r}")
    for component in COMPONENTS:
        component_root = root / component
        if not component_root.is_dir():
            continue
        for path in sorted(component_root.rglob("*")):
            if path.is_symlink():
                failures.append(f"symlink is forbidden in cache replica: {path.relative_to(root)}")
            elif path.is_file():
                relative = path.relative_to(root).as_posix()
                if path.name.endswith((".partial", ".part", ".tmp")):
                    failures.append(f"incomplete file suffix in cache replica: {relative}")
                files.append(
                    {
                        "path": relative,
                        "size": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
    if not files:
        failures.append("tokenized cache contains no files")
    return files, failures


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _create(root: Path, manifest_path: Path) -> int:
    if manifest_path.exists():
        raise RuntimeError(f"refusing to overwrite existing manifest: {manifest_path}")
    files, failures = _inventory(root)
    record = {
        "schema_version": 1,
        "state": "READY" if not failures else "ERROR",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "root_contract": ROOT_CONTRACT,
        "components": list(COMPONENTS),
        "file_count": len(files),
        "total_bytes": sum(entry["size"] for entry in files),
        "files": files,
        "failures": failures,
    }
    if failures:
        print(json.dumps(record, indent=2, sort_keys=True))
        return 2
    _atomic_json(manifest_path, record)
    print(json.dumps({**record, "manifest": str(manifest_path)}, indent=2, sort_keys=True))
    return 0


def verify(root: Path, manifest_path: Path) -> dict[str, Any]:
    failures = []
    try:
        expected = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        expected = {}
        failures.append(f"cannot read reference manifest: {error}")
    if expected.get("schema_version") != 1 or expected.get("state") != "READY":
        failures.append("reference manifest is not schema_version=1 and READY")
    if expected.get("components") != list(COMPONENTS):
        failures.append("reference manifest component contract mismatch")
    if expected.get("root_contract") != ROOT_CONTRACT:
        failures.append("reference manifest root contract mismatch")
    actual_files, inventory_failures = _inventory(root)
    failures.extend(inventory_failures)
    expected_files = expected.get("files")
    if not isinstance(expected_files, list):
        failures.append("reference manifest files is not an array")
        expected_files = []
    expected_by_path: dict[str, dict[str, Any]] = {}
    expected_total_bytes = 0
    for entry in expected_files:
        if not isinstance(entry, dict):
            failures.append("reference manifest contains a non-object file entry")
            continue
        relative = entry.get("path")
        size = entry.get("size")
        digest = entry.get("sha256")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            failures.append(f"reference manifest has an unsafe file path: {relative!r}")
            continue
        if relative in expected_by_path:
            failures.append(f"reference manifest has a duplicate file path: {relative}")
            continue
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            failures.append(f"reference manifest has an invalid size: {relative}")
            continue
        if not isinstance(digest, str) or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            failures.append(f"reference manifest has an invalid SHA-256: {relative}")
            continue
        expected_by_path[relative] = entry
        expected_total_bytes += size
    if expected.get("file_count") != len(expected_files) or len(expected_by_path) != len(expected_files):
        failures.append("reference manifest file_count does not match its unique valid file entries")
    if expected.get("total_bytes") != expected_total_bytes:
        failures.append("reference manifest total_bytes does not match its file entries")
    actual_by_path = {entry["path"]: entry for entry in actual_files}
    missing = sorted(set(expected_by_path) - set(actual_by_path))
    extra = sorted(set(actual_by_path) - set(expected_by_path))
    if missing:
        failures.append(f"missing files: {missing[:20]!r}" + (" ..." if len(missing) > 20 else ""))
    if extra:
        failures.append(f"extra files: {extra[:20]!r}" + (" ..." if len(extra) > 20 else ""))
    mismatches = []
    for relative in sorted(set(expected_by_path) & set(actual_by_path)):
        expected_entry = expected_by_path[relative]
        actual_entry = actual_by_path[relative]
        if expected_entry.get("size") != actual_entry["size"] or expected_entry.get("sha256") != actual_entry["sha256"]:
            mismatches.append(relative)
    if mismatches:
        failures.append(f"size/hash mismatches: {mismatches[:20]!r}" + (" ..." if len(mismatches) > 20 else ""))
    return {
        "state": "READY" if not failures else "ERROR",
        "root": str(root.resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else None,
        "file_count": len(actual_files),
        "total_bytes": sum(entry["size"] for entry in actual_files),
        "failures": failures,
    }


def _verify(root: Path, manifest_path: Path, status_path: Path | None, node_alias: str | None) -> int:
    result = {
        **verify(root, manifest_path),
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "alias": node_alias,
        "hostname": socket.gethostname(),
    }
    if status_path is not None:
        _atomic_json(status_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] == "READY" else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--status-out", type=Path)
    parser.add_argument("--node-alias", choices=NODE_ALIASES)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest.resolve()
    if args.create and args.status_out is not None:
        parser.error("--status-out is valid only with --verify")
    if args.create and args.node_alias is not None:
        parser.error("--node-alias is valid only with --verify")
    if args.verify and args.status_out is not None and args.node_alias is None:
        parser.error("--verify with --status-out requires --node-alias")
    status_out = args.status_out.resolve() if args.status_out is not None else None
    return _create(root, manifest) if args.create else _verify(root, manifest, status_out, args.node_alias)


if __name__ == "__main__":
    sys.exit(main())
