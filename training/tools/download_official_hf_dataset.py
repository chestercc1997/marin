#!/usr/bin/env python3
"""Resume an exact Hugging Face dataset snapshot and verify its file inventory.

This helper is intentionally source-agnostic: repository, revision, destination,
and output manifest must all be explicit. Existing matching files are reused by
``snapshot_download``; the script never substitutes another revision.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    local_dir = Path(args.local_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.dataset_info(args.repo_id, revision=args.revision, files_metadata=True)
    resolved_commit = info.sha
    if not resolved_commit.startswith(args.revision):
        raise RuntimeError(
            f"requested revision {args.revision!r} resolved to unexpected commit {resolved_commit!r}"
        )

    started = time.time()
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=resolved_commit,
        local_dir=str(local_dir),
        max_workers=args.max_workers,
    )

    expected = {}
    for sibling in info.siblings or ():
        path = sibling.rfilename
        size = sibling.size
        if size is None and sibling.lfs is not None:
            size = sibling.lfs.get("size")
        expected[path] = int(size or 0)

    missing = []
    size_mismatches = []
    verified_bytes = 0
    for relative_path, expected_size in sorted(expected.items()):
        local_path = local_dir / relative_path
        if not local_path.is_file():
            missing.append(relative_path)
            continue
        actual_size = local_path.stat().st_size
        if expected_size and actual_size != expected_size:
            size_mismatches.append(
                {"path": relative_path, "expected": expected_size, "actual": actual_size}
            )
        verified_bytes += actual_size

    manifest = {
        "state": "READY" if not missing and not size_mismatches else "ERROR",
        "repo_id": args.repo_id,
        "requested_revision": args.revision,
        "resolved_commit": resolved_commit,
        "local_dir": str(local_dir),
        "expected_file_count": len(expected),
        "expected_regular_file_bytes": sum(expected.values()),
        "verified_regular_file_bytes": verified_bytes,
        "missing": missing,
        "size_mismatches": size_mismatches,
        "elapsed_seconds": round(time.time() - started, 3),
        "reuse_policy": "snapshot_download local_dir resume; no alternate revision",
    }
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".partial")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, manifest_path)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0 if manifest["state"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
