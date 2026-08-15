#!/usr/bin/env python3
"""Offline content-address audit for every ready Marin benchmark snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REMOVED_REVISION_REUSE = {
    "Rowan/hellaswag": "016085f3f2c0b225d4585dc1693bf67099e32cd2",
    "allenai/winogrande": "842317713a586435c16bf62cfdd77183503f833a",
}
REQUIRED_GATED_GLOBS = {
    "Idavidrein/gpqa": ["gpqa_diamond.csv", "gpqa_experts.csv", "gpqa_extended.csv"],
    "allenai/paloma": [
        "4chan_meta_sep/val/val*.jsonl.gz",
        "c4_100_domains/val/val*.jsonl.gz",
        "c4_en/val/val*.jsonl.gz",
        "dolma-v1_5/val/val*.jsonl.gz",
        "dolma_100_programing_languages/val/val*.jsonl.gz",
        "dolma_100_subreddits/val/val*.jsonl.gz",
        "falcon-refinedweb/val/val*.jsonl.gz",
        "gab/val/val*.jsonl.gz",
        "m2d2_s2orc_unsplit/val/val*.jsonl.gz",
        "m2d2_wikipedia_unsplit/val/val*.jsonl.gz",
        "manosphere_meta_sep/val/val*.jsonl.gz",
        "mc4/val/val*.jsonl.gz",
        "ptb/val/val*.jsonl.gz",
        "redpajama/val/val*.jsonl.gz",
        "twitterAAE_HELM_fixed/val/val*.jsonl.gz",
        "wikitext_103/val/val*.jsonl.gz",
    ],
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def hash_file(path: Path) -> tuple[str, str, int]:
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1()
    git_sha1.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return sha256.hexdigest(), git_sha1.hexdigest(), size


def under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--effective-manifest", required=True)
    parser.add_argument("--local-reuse-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cache = Path(args.cache).resolve()
    hub = cache / "hub"
    entries = read_json(Path(args.effective_manifest))
    local_reuse = read_json(Path(args.local_reuse_audit))
    failures: list[str] = []
    snapshots: list[dict[str, Any]] = []
    blob_hash_cache: dict[str, tuple[str, str, int]] = {}
    ready_entries = [entry for entry in entries if entry.get("state") == "READY"]
    blocked_entries = [entry for entry in entries if entry.get("state") != "READY"]

    gated = {
        ("Idavidrein/gpqa", "90b8e5b"),
        ("allenai/paloma", "65cd6fc"),
    }
    blocked_set = {
        (entry.get("repo_id"), entry.get("requested_revision")) for entry in blocked_entries
    }
    if len(entries) != 22 or not 20 <= len(ready_entries) <= 22:
        failures.append(f"expected 20-22/22 ready snapshots, found {len(ready_entries)}/{len(entries)}")
    if not blocked_set.issubset(gated):
        failures.append("blocked snapshot set contains a non-gated repository")
    if local_reuse.get("state") != "READY" or local_reuse.get("failures"):
        failures.append("removed-revision local reuse audit is not READY")

    for entry in ready_entries:
        repo_id = entry["repo_id"]
        requested_revision = entry["requested_revision"]
        commit = entry["resolved_commit"]
        repo_dir = hub / ("datasets--" + repo_id.replace("/", "--"))
        snapshot_dir = repo_dir / "snapshots" / commit
        snapshot_failures: list[str] = []
        logical_files: list[dict[str, Any]] = []
        total_bytes = 0

        if not HEX40.fullmatch(commit):
            snapshot_failures.append(f"resolved commit is not full Git SHA: {commit}")
        expected_removed_commit = REMOVED_REVISION_REUSE.get(repo_id)
        if expected_removed_commit:
            reuse_record = local_reuse.get("repositories", {}).get(repo_id, {})
            if (
                commit != expected_removed_commit
                or reuse_record.get("state") != "READY_LOCAL_EXACT_SNAPSHOT"
                or reuse_record.get("expected_commit") != expected_removed_commit
                or reuse_record.get("ref_value") != expected_removed_commit
            ):
                snapshot_failures.append("removed-revision exact local reuse evidence mismatch")
        elif not commit.startswith(requested_revision):
            snapshot_failures.append(
                f"resolved commit {commit} does not match requested revision {requested_revision}"
            )
        if not snapshot_dir.is_dir():
            snapshot_failures.append(f"snapshot directory missing: {snapshot_dir}")
        else:
            for pattern in REQUIRED_GATED_GLOBS.get(repo_id, []):
                if not any(candidate.is_file() for candidate in snapshot_dir.glob(pattern)):
                    snapshot_failures.append(f"required official dataset glob missing: {pattern}")
            for logical in sorted(snapshot_dir.rglob("*")):
                if logical.is_dir():
                    continue
                relative = str(logical.relative_to(snapshot_dir))
                if logical.is_symlink() and not logical.exists():
                    snapshot_failures.append(f"broken symlink: {relative}")
                    continue
                if not logical.is_file():
                    snapshot_failures.append(f"non-file snapshot entry: {relative}")
                    continue
                physical = logical.resolve()
                if not under(physical, repo_dir / "blobs"):
                    snapshot_failures.append(f"snapshot entry does not resolve inside repo blobs: {relative}")
                cache_key = str(physical)
                if cache_key not in blob_hash_cache:
                    blob_hash_cache[cache_key] = hash_file(physical)
                sha256, git_sha1, size = blob_hash_cache[cache_key]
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
                    snapshot_failures.append(
                        f"content-address mismatch: {relative} -> {blob_name} ({address_type})"
                    )
                logical_files.append(
                    {
                        "path": relative,
                        "bytes": size,
                        "sha256": sha256,
                        "blob_name": blob_name,
                        "blob_address_type": address_type,
                        "blob_address_ok": address_ok,
                    }
                )
                total_bytes += size

        digest = hashlib.sha256()
        for record in logical_files:
            digest.update(
                f"{record['path']}\0{record['bytes']}\0{record['sha256']}\n".encode()
            )
        snapshots.append(
            {
                "repo_id": repo_id,
                "requested_revision": requested_revision,
                "resolved_commit": commit,
                "snapshot_dir": str(snapshot_dir),
                "file_count": len(logical_files),
                "logical_bytes": total_bytes,
                "logical_content_manifest_sha256": digest.hexdigest(),
                "files": logical_files,
                "failures": snapshot_failures,
            }
        )
        failures.extend(f"{repo_id}: {failure}" for failure in snapshot_failures)

    result = {
        "state": (
            f"READY_{len(ready_entries)}_OF_22_CONTENT_ADDRESSED" if not failures else "ERROR"
        ),
        "cache": str(cache),
        "network_accessed": False,
        "data_downloaded": False,
        "model_evaluation_run": False,
        "ready_snapshot_count": len(ready_entries),
        "total_snapshot_count": len(entries),
        "blocked": [
            {
                "repo_id": entry.get("repo_id"),
                "requested_revision": entry.get("requested_revision"),
                "state": entry.get("state"),
            }
            for entry in blocked_entries
        ],
        "unique_physical_blob_count": len(blob_hash_cache),
        "snapshots": snapshots,
        "failures": failures,
    }
    write_json(Path(args.output), result)
    print(
        json.dumps(
            {
                "state": result["state"],
                "ready": len(ready_entries),
                "total": len(entries),
                "unique_physical_blobs": len(blob_hash_cache),
                "failure_count": len(failures),
            },
            indent=2,
        )
    )
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
