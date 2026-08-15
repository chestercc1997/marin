#!/usr/bin/env python3
"""Create a zero-copy raw-data view from one exact Hugging Face cache snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def hashes(path: Path) -> tuple[str, str, int]:
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1()
    git_sha1.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return sha256.hexdigest(), git_sha1.hexdigest(), size


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--requested-revision", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--required-glob", action="append", default=[])
    args = parser.parse_args()

    cache = Path(args.cache).resolve()
    repo_root = cache / "hub" / ("datasets--" + args.repo_id.replace("/", "--"))
    snapshot = repo_root / "snapshots" / args.expected_commit
    blobs = repo_root / "blobs"
    target = Path(args.target).resolve()
    manifest = Path(args.manifest).resolve()
    failures: list[str] = []
    entries: list[dict[str, Any]] = []

    if not snapshot.is_dir():
        failures.append(f"exact snapshot directory missing: {snapshot}")
    else:
        for logical in sorted(snapshot.rglob("*")):
            if logical.is_dir():
                continue
            relative = logical.relative_to(snapshot)
            physical = logical.resolve(strict=False)
            if not physical.is_file() or not under(physical, blobs):
                failures.append(f"invalid snapshot entry: {relative}")
                continue
            sha256, git_sha1, size = hashes(physical)
            blob_name = physical.name
            if HEX64.fullmatch(blob_name):
                address_type = "lfs_sha256"
                address_ok = sha256 == blob_name
            elif HEX40.fullmatch(blob_name):
                address_type = "git_blob_sha1"
                address_ok = git_sha1 == blob_name
            else:
                address_type = "unknown"
                address_ok = False
            if not address_ok:
                failures.append(f"content-address mismatch: {relative} -> {blob_name}")
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_symlink():
                if destination.resolve(strict=False) != physical:
                    failures.append(f"existing view link mismatch: {destination}")
            elif destination.exists():
                failures.append(f"existing view entry is not a symlink: {destination}")
            else:
                destination.symlink_to(physical)
            entries.append(
                {
                    "path": relative.as_posix(),
                    "bytes": size,
                    "sha256": sha256,
                    "git_blob_sha1": git_sha1,
                    "blob_name": blob_name,
                    "blob_address_type": address_type,
                    "view_path": str(destination),
                }
            )

    actual = {
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file() or path.is_symlink()
    } if target.is_dir() else set()
    expected = {entry["path"] for entry in entries}
    missing_required_globs = [
        pattern
        for pattern in args.required_glob
        if not any(candidate.is_file() for candidate in snapshot.glob(pattern))
    ]
    unexpected = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unexpected:
        failures.append(f"unexpected view entries: {unexpected[:20]}")
    if missing:
        failures.append(f"missing view entries: {missing[:20]}")
    if missing_required_globs:
        failures.append(f"missing required dataset globs: {missing_required_globs}")

    report = {
        "state": "READY" if not failures and entries else "ERROR",
        "repo_type": "dataset",
        "repo_id": args.repo_id,
        "requested_revision": args.requested_revision,
        "resolved_commit": args.expected_commit,
        "source_snapshot": str(snapshot),
        "local_dir": str(target),
        "storage_policy": "zero-copy symlink view into content-addressed Hugging Face cache blobs",
        "verified_file_count": len(entries),
        "verified_regular_file_bytes": sum(entry["bytes"] for entry in entries),
        "unexpected_view_entries": unexpected,
        "missing_view_entries": missing,
        "required_globs": args.required_glob,
        "missing_required_globs": missing_required_globs,
        "entries": entries,
        "model_evaluation_run": False,
        "training_run": False,
        "failures": failures,
    }
    atomic_json(manifest, report)
    print(json.dumps({k: report[k] for k in ("state", "repo_id", "resolved_commit", "verified_file_count", "verified_regular_file_bytes", "failures")}, indent=2))
    return 0 if report["state"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
