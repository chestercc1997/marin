#!/usr/bin/env python3
"""Verify exact removed-revision HF snapshots already present in the isolated cache."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED = {
    "Rowan/hellaswag": {
        "short_revision": "50441ce",
        "commit": "016085f3f2c0b225d4585dc1693bf67099e32cd2",
        "cache_repo": "datasets--Rowan--hellaswag",
        "snapshot_files": 5,
        "task_commit": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "task_data_glob": "data/*.parquet",
        "task_data_files": 3,
    },
    "allenai/winogrande": {
        "short_revision": "ebf71e3",
        "commit": "842317713a586435c16bf62cfdd77183503f833a",
        "cache_repo": "datasets--allenai--winogrande",
        "snapshot_files": 20,
        "task_commit": "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "task_data_glob": "winogrande_xl/*.parquet",
        "task_data_files": 3,
    },
}


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def git_blob_sha1(path: Path) -> str:
    value = hashlib.sha1()
    size = path.stat().st_size
    value.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output",
        default="./provenance/evaluation/PINNED_HF_LOCAL_REUSE_AUDIT.json",
    )
    parser.add_argument(
        "--effective-manifest",
        default="./evaluation/manifests/pinned_hf_effective_snapshots.json",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    hub = root / "data/evaluation/hf_cache/hub"
    original_path = root / "evaluation/manifests/pinned_hf_snapshots.json"
    original = json.loads(original_path.read_text())
    failures: list[str] = []
    repositories: dict[str, Any] = {}

    for repo_id, expected in EXPECTED.items():
        repo = hub / expected["cache_repo"]
        ref = repo / "refs" / expected["short_revision"]
        snapshot = repo / "snapshots" / expected["commit"]
        task_snapshot = repo / "snapshots" / expected["task_commit"]
        ref_value = ref.read_text().strip() if ref.is_file() else None
        snapshot_links = sorted(path for path in snapshot.rglob("*") if path.is_symlink()) if snapshot.is_dir() else []
        entries = []
        checked_blobs: dict[str, dict[str, Any]] = {}
        for link in snapshot_links:
            resolved = link.resolve(strict=False)
            blob_ok = resolved.is_file() and resolved.parent == repo / "blobs"
            name = resolved.name
            hash_kind = None
            hash_value = None
            hash_ok = False
            if blob_ok and len(name) == 64:
                hash_kind = "sha256"
                hash_value = digest(resolved, "sha256")
                hash_ok = hash_value == name
            elif blob_ok and len(name) == 40:
                hash_kind = "git_blob_sha1"
                hash_value = git_blob_sha1(resolved)
                hash_ok = hash_value == name
            if not blob_ok or not hash_ok:
                failures.append(f"{repo_id}: invalid cached blob for {link.relative_to(snapshot)}")
            checked_blobs.setdefault(
                name,
                {
                    "path": str(resolved),
                    "bytes": resolved.stat().st_size if resolved.is_file() else None,
                    "hash_kind": hash_kind,
                    "actual_hash": hash_value,
                    "hash_ok": hash_ok,
                },
            )
            entries.append(
                {
                    "path": str(link.relative_to(snapshot)),
                    "target": str(resolved),
                    "blob_name": name,
                    "ok": blob_ok and hash_ok,
                }
            )
        pinned_task_data = {
            str(path.relative_to(snapshot)): path.resolve(strict=False).name
            for path in sorted(snapshot.glob(expected["task_data_glob"]))
            if path.is_symlink()
        }
        current_task_data = {
            str(path.relative_to(task_snapshot)): path.resolve(strict=False).name
            for path in sorted(task_snapshot.glob(expected["task_data_glob"]))
            if path.is_symlink()
        }
        task_data_equivalent = (
            len(pinned_task_data) == expected["task_data_files"]
            and pinned_task_data == current_task_data
        )
        repo_ok = (
            ref_value == expected["commit"]
            and snapshot.is_dir()
            and len(snapshot_links) == expected["snapshot_files"]
            and all(entry["ok"] for entry in entries)
            and task_data_equivalent
        )
        if not repo_ok:
            failures.append(f"{repo_id}: exact local snapshot contract failed")
        repositories[repo_id] = {
            "state": "READY_LOCAL_EXACT_SNAPSHOT" if repo_ok else "ERROR",
            "short_revision": expected["short_revision"],
            "expected_commit": expected["commit"],
            "ref_value": ref_value,
            "snapshot": str(snapshot),
            "snapshot_file_count": len(snapshot_links),
            "expected_snapshot_file_count": expected["snapshot_files"],
            "task_snapshot": str(task_snapshot),
            "task_data_glob": expected["task_data_glob"],
            "pinned_task_data_blobs": pinned_task_data,
            "current_task_data_blobs": current_task_data,
            "task_data_equivalent": task_data_equivalent,
            "entries": entries,
            "unique_blobs": checked_blobs,
        }

    effective = []
    for entry in original:
        replacement = repositories.get(entry.get("repo_id"))
        if replacement and replacement["state"] == "READY_LOCAL_EXACT_SNAPSHOT":
            effective.append(
                {
                    **entry,
                    "state": "READY",
                    "availability": "LOCAL_EXACT_SNAPSHOT_REUSED",
                    "resolved_commit": replacement["expected_commit"],
                    "local_reuse_audit": str(Path(args.output).resolve()),
                    "original_remote_probe_state": entry.get("state"),
                    "original_remote_probe_error": entry.get("error"),
                }
            )
        else:
            effective.append(entry)

    report = {
        "state": "READY" if not failures else "ERROR",
        "original_manifest": str(original_path),
        "effective_manifest": str(Path(args.effective_manifest).resolve()),
        "repositories": repositories,
        "failures": failures,
        "model_evaluation_run": False,
    }
    write_json(Path(args.output).resolve(), report)
    write_json(Path(args.effective_manifest).resolve(), effective)
    print(
        json.dumps(
            {
                "state": report["state"],
                "failures": failures,
                "effective_ready": sum(item.get("state") == "READY" for item in effective),
                "effective_total": len(effective),
            },
            indent=2,
        )
    )
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
