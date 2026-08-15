#!/usr/bin/env python3
"""Reuse or download one exact Hugging Face dataset snapshot.

The tool is deliberately single-repository and fail-closed. It first checks
the exact full commit locally. Network access is used only when that snapshot
is absent or incomplete, and authentication is read only from the process
environment. It never imports a model or runs evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


def snapshot_stats(path: Path, required_globs: list[str]) -> dict[str, Any]:
    files = 0
    total_bytes = 0
    broken_symlinks: list[str] = []
    for item in path.rglob("*"):
        if item.is_symlink() and not item.exists():
            broken_symlinks.append(str(item.relative_to(path)))
        elif item.is_file():
            files += 1
            total_bytes += item.stat().st_size
    missing_required_globs = [
        pattern
        for pattern in required_globs
        if not any(candidate.is_file() for candidate in path.glob(pattern))
    ]
    return {
        "file_count": files,
        "regular_file_bytes": total_bytes,
        "broken_symlinks": broken_symlinks,
        "required_globs": required_globs,
        "missing_required_globs": missing_required_globs,
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--requested-revision", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--required-glob", action="append", default=[])
    args = parser.parse_args()

    cache = Path(args.cache).resolve()
    manifest = Path(args.manifest).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    result: dict[str, Any] = {
        "state": "ERROR",
        "repo_type": "dataset",
        "repo_id": args.repo_id,
        "requested_revision": args.requested_revision,
        "expected_commit": args.expected_commit,
        "required_globs": args.required_glob,
        "cache": str(cache),
        "network_download_attempted": False,
        "model_evaluation_run": False,
        "started_at_unix": time.time(),
    }

    resolved_path: Path | None = None
    try:
        local = snapshot_download(
            repo_id=args.repo_id,
            revision=args.expected_commit,
            repo_type="dataset",
            cache_dir=str(cache / "hub"),
            local_files_only=True,
        )
        candidate = Path(local).resolve()
        stats = snapshot_stats(candidate, args.required_glob)
        if candidate.name != args.expected_commit:
            raise RuntimeError(
                f"local snapshot resolved to {candidate.name}, expected {args.expected_commit}"
            )
        if (
            stats["file_count"] == 0
            or stats["broken_symlinks"]
            or stats["missing_required_globs"]
        ):
            raise RuntimeError(f"local exact snapshot is incomplete: {stats}")
        resolved_path = candidate
        result.update(state="READY_REUSED_LOCAL_EXACT", resolution="local_exact")
    except Exception as local_error:
        result["local_exact_check"] = f"{type(local_error).__name__}: {local_error}"

    if resolved_path is None:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            result.update(
                state="BLOCKED_AUTH",
                blocker=(
                    "Exact snapshot is not locally complete and no Hugging Face token is "
                    "available in HF_TOKEN or HUGGING_FACE_HUB_TOKEN."
                ),
            )
            result["finished_at_unix"] = time.time()
            write_json(manifest, result)
            print(json.dumps({"state": result["state"], "manifest": str(manifest)}, indent=2))
            return 3
        try:
            result["network_download_attempted"] = True
            downloaded = snapshot_download(
                repo_id=args.repo_id,
                revision=args.expected_commit,
                repo_type="dataset",
                cache_dir=str(cache / "hub"),
                token=token,
                local_files_only=False,
            )
            candidate = Path(downloaded).resolve()
            if candidate.name != args.expected_commit:
                raise RuntimeError(
                    f"download resolved to {candidate.name}, expected {args.expected_commit}"
                )
            resolved_path = candidate
            result.update(state="READY_DOWNLOADED_EXACT", resolution="downloaded_exact")
        except Exception as download_error:
            result.update(
                state="ERROR",
                error=f"{type(download_error).__name__}: {download_error}",
            )

    if resolved_path is not None:
        stats = snapshot_stats(resolved_path, args.required_glob)
        result.update(stats)
        result["resolved_snapshot"] = str(resolved_path)
        result["resolved_commit"] = resolved_path.name
        if (
            stats["file_count"] == 0
            or stats["broken_symlinks"]
            or stats["missing_required_globs"]
        ):
            result.update(state="ERROR", error=f"snapshot integrity check failed: {stats}")

    result["finished_at_unix"] = time.time()
    write_json(manifest, result)
    print(json.dumps({"state": result["state"], "manifest": str(manifest)}, indent=2))
    return 0 if str(result["state"]).startswith("READY_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
