#!/usr/bin/env python3
"""Promote exact local GPQA and Paloma snapshots into the effective benchmark manifest."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import json
import os
from pathlib import Path
from typing import Any


GATED = {
    "Idavidrein/gpqa": {
        "requested_revision": "90b8e5b",
        "commit": "90b8e5be2b1d3d2dbfe016cdab47981150600c4a",
        "download_manifest": "provenance/evaluation/GPQA_OFFICIAL_DOWNLOAD.json",
        "required_globs": ["gpqa_diamond.csv", "gpqa_experts.csv", "gpqa_extended.csv"],
    },
    "allenai/paloma": {
        "requested_revision": "65cd6fc",
        "commit": "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6",
        "download_manifest": "provenance/evaluation/PALOMA_OFFICIAL_DOWNLOAD.json",
        "required_globs": [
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
    },
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def snapshot_stats(snapshot: Path) -> tuple[int, int, list[str]]:
    files = 0
    total = 0
    broken = []
    if snapshot.is_dir():
        for path in snapshot.rglob("*"):
            if path.is_symlink() and not path.exists():
                broken.append(path.relative_to(snapshot).as_posix())
            elif path.is_file():
                files += 1
                total += path.stat().st_size
    return files, total, broken


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output", default="./provenance/evaluation/GATED_HF_LOCAL_REUSE_AUDIT.json"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    original_path = root / "evaluation/manifests/pinned_hf_snapshots.json"
    effective_path = root / "evaluation/manifests/pinned_hf_effective_snapshots.json"
    original = read_json(original_path) or []
    effective_existing = read_json(effective_path) or original
    by_repo = {entry.get("repo_id"): entry for entry in effective_existing}
    original_by_repo = {entry.get("repo_id"): entry for entry in original}
    records: dict[str, Any] = {}
    failures: list[str] = []

    for repo_id, expected in GATED.items():
        manifest = read_json(root / expected["download_manifest"]) or {}
        snapshot = (
            root
            / "data/evaluation/hf_cache/hub"
            / ("datasets--" + repo_id.replace("/", "--"))
            / "snapshots"
            / expected["commit"]
        )
        files, total, broken = snapshot_stats(snapshot)
        missing_required_globs = [
            pattern
            for pattern in expected["required_globs"]
            if not any(candidate.is_file() for candidate in snapshot.glob(pattern))
        ]
        ready = (
            str(manifest.get("state", "")).startswith("READY_")
            and manifest.get("resolved_commit") == expected["commit"]
            and snapshot.is_dir()
            and files > 0
            and not broken
            and not missing_required_globs
            and manifest.get("missing_required_globs") == []
        )
        records[repo_id] = {
            "state": "READY_LOCAL_EXACT_GATED_SNAPSHOT" if ready else "BLOCKED_AUTH",
            "requested_revision": expected["requested_revision"],
            "expected_commit": expected["commit"],
            "download_manifest": str(root / expected["download_manifest"]),
            "download_state": manifest.get("state"),
            "snapshot": str(snapshot),
            "file_count": files,
            "regular_file_bytes": total,
            "broken_symlinks": broken,
            "required_globs": expected["required_globs"],
            "missing_required_globs": missing_required_globs,
        }
        if ready:
            current = by_repo.get(repo_id, {})
            by_repo[repo_id] = {
                **current,
                "repo_id": repo_id,
                "requested_revision": expected["requested_revision"],
                "state": "READY",
                "availability": "LOCAL_EXACT_GATED_SNAPSHOT",
                "resolved_commit": expected["commit"],
                "gated_local_reuse_audit": str(Path(args.output).resolve()),
            }
        else:
            by_repo[repo_id] = original_by_repo[repo_id]

    ordered = [by_repo.get(entry.get("repo_id"), entry) for entry in original]
    if len(ordered) != 22 or len({entry.get("repo_id") for entry in ordered}) != 22:
        failures.append("effective benchmark manifest is not the exact 22-repository set")
    ready_count = sum(entry.get("state") == "READY" for entry in ordered)
    gated_ready = sum(record["state"] == "READY_LOCAL_EXACT_GATED_SNAPSHOT" for record in records.values())
    state = "READY" if gated_ready == 2 and not failures else ("BLOCKED_AUTH" if not failures else "ERROR")
    report = {
        "state": state,
        "original_manifest": str(original_path),
        "effective_manifest": str(effective_path),
        "repositories": records,
        "gated_ready": gated_ready,
        "gated_total": 2,
        "effective_ready": ready_count,
        "effective_total": len(ordered),
        "model_evaluation_run": False,
        "failures": failures,
    }
    atomic_json(effective_path, ordered)
    atomic_json(Path(args.output).resolve(), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if state in {"READY", "BLOCKED_AUTH"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
