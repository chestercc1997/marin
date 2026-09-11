#!/usr/bin/env python3
"""Download one exact Hugging Face dataset or model tree without substitution.

The server's global HF endpoint may be an artifact proxy that rewrites dataset
revisions to auto-converted parquet commits. This tool deliberately talks to
the official Hub API and resolve URLs, verifies the returned full commit, reuses
same-size local files, and checks every available LFS SHA256 before declaring
the snapshot ready.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


HUB = "https://huggingface.co"
USER_AGENT = "marin-pinned-hf-tree-downloader/1.1"


def is_unretryable_authorization_error(error: Exception) -> bool:
    return isinstance(error, urllib.error.HTTPError) and error.code in (401, 403)


def authorization_error(repo_id: str, error: Exception) -> RuntimeError:
    return RuntimeError(
        f"official Hugging Face access to {repo_id!r} requires authorization ({error}); "
        "accept any repository terms with the intended Hugging Face account and pass its token only via HF_TOKEN"
    )


def request(url: str, token: str | None = None, range_start: int | None = None):
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if range_start:
        headers["Range"] = f"bytes={range_start}-"
    return urllib.request.Request(url, headers=headers)


def read_json(url: str, token: str | None) -> tuple[Any, Any]:
    last_error: Exception | None = None
    for attempt in range(1, 11):
        try:
            with urllib.request.urlopen(request(url, token), timeout=180) as response:
                return json.load(response), response.headers
        except Exception as error:
            last_error = error
            if is_unretryable_authorization_error(error) or attempt == 10:
                break
            time.sleep(min(30, 2 * attempt))
    if last_error is not None and is_unretryable_authorization_error(last_error):
        raise authorization_error(url, last_error) from last_error
    raise RuntimeError(f"failed official Hub metadata request after 10 attempts: {url}: {last_error}")


def resolve_tree(repo_type: str, repo_id: str, revision: str, token: str | None):
    quoted_repo = urllib.parse.quote(repo_id, safe="/")
    api_collection = "datasets" if repo_type == "dataset" else "models"
    info_url = f"{HUB}/api/{api_collection}/{quoted_repo}/revision/{urllib.parse.quote(revision, safe='')}"
    info, _ = read_json(info_url, token)
    commit = info["sha"]
    if not commit.startswith(revision):
        raise RuntimeError(f"revision {revision!r} resolved to unexpected commit {commit!r}")

    tree_url = (
        f"{HUB}/api/{api_collection}/{quoted_repo}/tree/{commit}"
        "?recursive=true&expand=false&limit=1000"
    )
    entries: list[dict[str, Any]] = []
    while tree_url:
        page, headers = read_json(tree_url, token)
        entries.extend(entry for entry in page if entry.get("type") == "file")
        tree_url = None
        link = headers.get("Link", "")
        for candidate, relation in re.findall(r'<([^>]+)>;\s*rel="([^"]+)"', link):
            if relation == "next":
                tree_url = candidate
                break
    if not entries:
        raise RuntimeError("official revision tree contains no files")
    return commit, entries


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def expected_sha256(entry: dict[str, Any]) -> str | None:
    lfs = entry.get("lfs")
    if not lfs:
        return None
    value = lfs.get("oid")
    return value if isinstance(value, str) and len(value) == 64 else None


def quarantine_invalid_file(
    path: Path,
    relative: Path,
    quarantine_root: Path | None,
    reason: str,
) -> str:
    if quarantine_root is None:
        raise RuntimeError(
            f"refusing to remove invalid {relative}: --invalid-quarantine-dir is required"
        )
    destination = quarantine_root / relative
    destination = destination.with_name(
        f"{destination.name}.invalid-{reason}-{time.time_ns()}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(path, destination)
    return str(destination)


def download_file(
    download_base: str,
    repo_type: str,
    repo_id: str,
    commit: str,
    entry: dict[str, Any],
    local_dir: Path,
    token: str | None,
    hash_existing: bool,
    invalid_quarantine_dir: Path | None,
) -> dict[str, Any]:
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"unsafe repository path: {relative}")
    destination = local_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(entry.get("size") or 0)
    expected_hash = expected_sha256(entry)
    replaced_existing: dict[str, Any] | None = None

    if destination.is_file():
        existing_size = destination.stat().st_size
        if expected_size and existing_size != expected_size:
            replaced_existing = {
                "reason": "size_mismatch",
                "actual_bytes": existing_size,
                "expected_bytes": expected_size,
            }
            replaced_existing["quarantined_path"] = quarantine_invalid_file(
                destination,
                relative,
                invalid_quarantine_dir,
                "size",
            )
        else:
            if expected_hash and hash_existing:
                actual_hash = sha256_file(destination)
                if actual_hash != expected_hash:
                    replaced_existing = {
                        "reason": "sha256_mismatch",
                        "actual_sha256": actual_hash,
                        "expected_sha256": expected_hash,
                        "bytes": existing_size,
                    }
                    replaced_existing["quarantined_path"] = quarantine_invalid_file(
                        destination,
                        relative,
                        invalid_quarantine_dir,
                        "sha256",
                    )
                else:
                    return {
                        "path": str(relative),
                        "bytes": existing_size,
                        "sha256": expected_hash,
                        "disposition": "reused_verified",
                    }
            else:
                return {
                    "path": str(relative),
                    "bytes": existing_size,
                    "sha256": expected_hash,
                    "disposition": "reused_verified",
                }

    partial = destination.with_name(destination.name + ".part")
    quoted_repo = urllib.parse.quote(repo_id, safe="/")
    quoted_path = urllib.parse.quote(str(relative), safe="/")
    repo_prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"{download_base.rstrip('/')}/{repo_prefix}{quoted_repo}/resolve/{commit}/{quoted_path}?download=true"
    last_error: Exception | None = None
    recovered_invalid_partials: list[dict[str, Any]] = []
    for attempt in range(1, 11):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            try:
                response = urllib.request.urlopen(request(url, token, offset), timeout=90)
            except urllib.error.HTTPError as error:
                if error.code == 416 and expected_size and offset == expected_size:
                    response = None
                else:
                    raise
            if response is not None:
                status = getattr(response, "status", response.getcode())
                mode = "ab" if offset and status == 206 else "wb"
                with response, partial.open(mode) as output:
                    while chunk := response.read(8 * 1024 * 1024):
                        output.write(chunk)
            actual_size = partial.stat().st_size
            if expected_size and actual_size != expected_size:
                if actual_size > expected_size:
                    recovered_invalid_partials.append(
                        {
                            "reason": "oversize",
                            "actual_bytes": actual_size,
                            "expected_bytes": expected_size,
                            "quarantined_path": quarantine_invalid_file(
                                partial,
                                relative,
                                invalid_quarantine_dir,
                                "partial-size",
                            ),
                        }
                    )
                raise RuntimeError(
                    f"size mismatch for {relative}: expected {expected_size}, got {actual_size}"
                )
            if expected_hash:
                actual_hash = sha256_file(partial)
                if actual_hash != expected_hash:
                    recovered_invalid_partials.append(
                        {
                            "reason": "sha256_mismatch",
                            "actual_sha256": actual_hash,
                            "expected_sha256": expected_hash,
                            "bytes": actual_size,
                            "quarantined_path": quarantine_invalid_file(
                                partial,
                                relative,
                                invalid_quarantine_dir,
                                "partial-sha256",
                            ),
                        }
                    )
                    raise RuntimeError(
                        f"SHA256 mismatch for {relative}: expected {expected_hash}, got {actual_hash}"
                    )
            os.replace(partial, destination)
            result = {
                "path": str(relative),
                "bytes": destination.stat().st_size,
                "sha256": expected_hash,
                "disposition": "downloaded_verified",
            }
            if replaced_existing is not None:
                result["replaced_invalid_existing"] = replaced_existing
            if recovered_invalid_partials:
                result["recovered_invalid_partials"] = recovered_invalid_partials
            return result
        except Exception as error:  # retry the same pinned URL only
            last_error = error
            if is_unretryable_authorization_error(error) or attempt == 10:
                break
            time.sleep(min(30, 2 * attempt))
    if last_error is not None and is_unretryable_authorization_error(last_error):
        raise authorization_error(repo_id, last_error) from last_error
    raise RuntimeError(f"failed pinned download for {relative}: {last_error}")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-type", choices=("dataset", "model"), default="dataset")
    parser.add_argument(
        "--download-base",
        default=HUB,
        help=(
            "Byte-transfer endpoint. Metadata always comes from the official Hub; "
            "all available LFS SHA256 values are verified."
        ),
    )
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--skip-existing-sha256", action="store_true")
    parser.add_argument(
        "--invalid-quarantine-dir",
        help=(
            "Required only when an existing target or completed partial fails the pinned "
            "size/SHA256 contract; the invalid bytes are atomically moved here before retry."
        ),
    )
    parser.add_argument("--paths-file")
    parser.add_argument("--paths-plan-manifest")
    parser.add_argument(
        "--paths-subset-contract",
        help="JSON subset contract containing components.<name>.files[].path",
    )
    parser.add_argument(
        "--subset-component",
        help="Component name to select from --paths-subset-contract",
    )
    parser.add_argument(
        "--tree-cache",
        help="Optional JSON cache for the exact official repository tree, including LFS hashes.",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    local_dir = Path(args.local_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    invalid_quarantine_dir = (
        Path(args.invalid_quarantine_dir).resolve()
        if args.invalid_quarantine_dir
        else None
    )
    started = time.time()
    tree_cache_path = Path(args.tree_cache).resolve() if args.tree_cache else None
    if tree_cache_path and tree_cache_path.is_file():
        cached_tree = json.loads(tree_cache_path.read_text())
        if cached_tree.get("repo_type") != args.repo_type or cached_tree.get("repo_id") != args.repo_id:
            raise RuntimeError("tree cache repository identity mismatch")
        if cached_tree.get("requested_revision") != args.revision:
            raise RuntimeError("tree cache requested revision mismatch")
        commit = cached_tree["resolved_commit"]
        if not commit.startswith(args.revision):
            raise RuntimeError("tree cache resolved commit mismatch")
        repository_entries = cached_tree["entries"]
    else:
        commit, repository_entries = resolve_tree(args.repo_type, args.repo_id, args.revision, token)
        if tree_cache_path:
            tree_cache_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(
                tree_cache_path,
                {
                    "state": "READY_OFFICIAL_TREE",
                    "repo_type": args.repo_type,
                    "repo_id": args.repo_id,
                    "requested_revision": args.revision,
                    "resolved_commit": commit,
                    "official_endpoint": HUB,
                    "file_count": len(repository_entries),
                    "regular_file_bytes": sum(int(entry.get("size") or 0) for entry in repository_entries),
                    "entries": repository_entries,
                },
            )
    entries = repository_entries
    path_selectors = [
        bool(args.paths_file),
        bool(args.paths_plan_manifest),
        bool(args.paths_subset_contract),
    ]
    if sum(path_selectors) > 1:
        raise RuntimeError(
            "use only one of --paths-file, --paths-plan-manifest, and --paths-subset-contract"
        )
    if bool(args.paths_subset_contract) != bool(args.subset_component):
        raise RuntimeError(
            "--paths-subset-contract and --subset-component must be supplied together"
        )
    if args.paths_file or args.paths_plan_manifest or args.paths_subset_contract:
        if args.paths_file:
            requested_paths = {
                line.strip()
                for line in Path(args.paths_file).read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            }
        elif args.paths_plan_manifest:
            plan = json.loads(Path(args.paths_plan_manifest).read_text())
            requested_paths = {item["path"] for item in plan["missing_or_wrong_size"]}
        else:
            contract = json.loads(Path(args.paths_subset_contract).read_text())
            try:
                component = contract["components"][args.subset_component]
                requested_paths = {item["path"] for item in component["files"]}
            except (KeyError, TypeError) as error:
                raise RuntimeError(
                    f"invalid subset component {args.subset_component!r}: {error}"
                ) from error
        by_path = {entry["path"]: entry for entry in repository_entries}
        unknown = sorted(requested_paths - by_path.keys())
        if unknown:
            raise RuntimeError(f"paths file contains entries absent from pinned tree: {unknown}")
        entries = [by_path[path] for path in sorted(requested_paths)]

    if args.plan_only:
        missing_or_wrong_size = []
        for entry in entries:
            path = local_dir / entry["path"]
            expected_size = int(entry.get("size") or 0)
            actual_size = path.stat().st_size if path.is_file() else None
            if actual_size is None or (expected_size and actual_size != expected_size):
                missing_or_wrong_size.append(
                    {"path": entry["path"], "expected_bytes": expected_size, "actual_bytes": actual_size}
                )
        manifest = {
            "state": "READY" if not missing_or_wrong_size else "INCOMPLETE",
            "mode": "plan_only_size_inventory",
            "repo_type": args.repo_type,
            "repo_id": args.repo_id,
            "requested_revision": args.revision,
            "resolved_commit": commit,
            "official_endpoint": HUB,
            "download_endpoint": args.download_base,
            "local_dir": str(local_dir),
            "repository_file_count": len(repository_entries),
            "repository_regular_file_bytes": sum(
                int(entry.get("size") or 0) for entry in repository_entries
            ),
            "selected_file_count": len(entries),
            "selected_regular_file_bytes": sum(int(entry.get("size") or 0) for entry in entries),
            "missing_or_wrong_size": missing_or_wrong_size,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        atomic_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in manifest.items()
                    if key != "missing_or_wrong_size"
                }
                | {"missing_or_wrong_size_count": len(missing_or_wrong_size)},
                indent=2,
            ),
            flush=True,
        )
        return 0 if manifest["state"] == "READY" else 2

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    lock = threading.Lock()

    def run(entry: dict[str, Any]):
        try:
            result = download_file(
                args.download_base,
                args.repo_type,
                args.repo_id,
                commit,
                entry,
                local_dir,
                token,
                hash_existing=not args.skip_existing_sha256,
                invalid_quarantine_dir=invalid_quarantine_dir,
            )
            with lock:
                results.append(result)
                completed = len(results) + len(failures)
                print(
                    f"[{completed}/{len(entries)}] {result['disposition']} "
                    f"{result['bytes']} {result['path']}",
                    flush=True,
                )
        except Exception as error:
            with lock:
                failures.append({"path": entry["path"], "error": f"{type(error).__name__}: {error}"})
                completed = len(results) + len(failures)
                print(f"[{completed}/{len(entries)}] ERROR {entry['path']}: {error}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        list(executor.map(run, entries))

    results.sort(key=lambda item: item["path"])
    failures.sort(key=lambda item: item["path"])
    manifest = {
        "state": "READY" if len(results) == len(entries) and not failures else "ERROR",
        "repo_type": args.repo_type,
        "repo_id": args.repo_id,
        "requested_revision": args.revision,
        "resolved_commit": commit,
        "official_endpoint": HUB,
        "download_endpoint": args.download_base,
        "local_dir": str(local_dir),
        "expected_file_count": len(entries),
        "repository_file_count": len(repository_entries),
        "expected_regular_file_bytes": sum(int(entry.get("size") or 0) for entry in entries),
        "verified_file_count": len(results),
        "verified_regular_file_bytes": sum(int(item["bytes"]) for item in results),
        "reused_file_count": sum(item["disposition"] == "reused_verified" for item in results),
        "downloaded_file_count": sum(item["disposition"] == "downloaded_verified" for item in results),
        "replaced_invalid_existing_file_count": sum(
            "replaced_invalid_existing" in item for item in results
        ),
        "recovered_invalid_partial_file_count": sum(
            bool(item.get("recovered_invalid_partials")) for item in results
        ),
        "invalid_quarantine_dir": (
            str(invalid_quarantine_dir) if invalid_quarantine_dir is not None else None
        ),
        "hash_policy": "verify all available LFS SHA256 values",
        "files": results,
        "failures": failures,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, indent=2), flush=True)
    return 0 if manifest["state"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
