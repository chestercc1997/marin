#!/usr/bin/env python3
"""Lock a small, reproducible official-data subset for Marin 1.2B/1x.

This deliberately does not claim bitwise equivalence with Marin's full-pool
shuffle.  It keeps the official repositories, commits, tokenizer and mixture
weights, while selecting only enough pinned shards for the largest requested
training budget.  Exact token counts are a later fail-closed gate: if a
component is short after native tokenization, the locked path list is extended
in deterministic hash order.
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
import os
from pathlib import Path
from typing import Any


SELECTION_SEED = "marin-official-1p2b-subset-v1"
MODEL_CORE_PARAMETERS = 1_207_959_552
TOTAL_TOKENS = MODEL_CORE_PARAMETERS * 20
MARGIN = 1.25
WEIGHTS = {
    "dclm_baseline": 3.8,
    "starcoderdata": 0.25,
    "proofpile_2": 0.055,
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def lfs_sha256(entry: dict[str, Any]) -> str | None:
    lfs = entry.get("lfs") or {}
    oid = lfs.get("oid")
    if isinstance(oid, str) and len(oid) == 64:
        return oid
    value = entry.get("sha256")
    if isinstance(value, str) and len(value) == 64:
        return value
    return None


def rank(path: str) -> bytes:
    return hashlib.sha256(f"{SELECTION_SEED}\0{path}".encode()).digest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def data_entries(tree: dict[str, Any], suffixes: tuple[str, ...]) -> list[dict[str, Any]]:
    return [entry for entry in tree["entries"] if entry["path"].endswith(suffixes)]


def manifest_entries(manifest: dict[str, Any], suffixes: tuple[str, ...]) -> list[dict[str, Any]]:
    return [entry for entry in manifest["files"] if entry["path"].endswith(suffixes)]


def local_complete(entries: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    complete = []
    for entry in entries:
        path = root / entry["path"]
        if path.is_file() and path.stat().st_size == int(entry.get("size") or entry.get("bytes") or 0):
            complete.append(entry)
    return complete


def select(entries: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if len(entries) < count:
        raise RuntimeError(f"need {count} eligible files, found {len(entries)}")
    return sorted(entries, key=lambda entry: rank(entry["path"]))[:count]


def summarize(
    name: str,
    repo_id: str,
    revision: str,
    commit: str,
    selected: list[dict[str, Any]],
    local_root: Path,
    selection_domain: str,
) -> dict[str, Any]:
    files = []
    local_ready = 0
    local_bytes = 0
    for entry in selected:
        expected_bytes = int(entry.get("size") or entry.get("bytes") or 0)
        local_path = local_root / entry["path"]
        ready = local_path.is_file() and local_path.stat().st_size == expected_bytes
        if ready:
            local_ready += 1
            local_bytes += expected_bytes
        files.append(
            {
                "path": entry["path"],
                "bytes": expected_bytes,
                "lfs_sha256": lfs_sha256(entry),
                "local_size_ready": ready,
            }
        )
    return {
        "name": name,
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_commit": commit,
        "selection_domain": selection_domain,
        "selection_seed": SELECTION_SEED,
        "selected_file_count": len(files),
        "selected_regular_file_bytes": sum(item["bytes"] for item in files),
        "local_size_ready_file_count": local_ready,
        "local_size_ready_bytes": local_bytes,
        "token_count_state": "PENDING_NATIVE_TOKENIZATION",
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output",
        default="./data/manifests/OFFICIAL_1P2B_1X_SUBSET.json",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()

    dclm_tree = read_json(root / "data/manifests/dclm_baseline_official_a3b142c_tree.json")
    star_tree = read_json(root / "data/manifests/starcoderdata_9fc30b5_tree.json")
    proof_manifest = read_json(root / "data/manifests/proof_pile_2_901a927.json")

    dclm_root = root / "data/raw/dclm_baseline_official_a3b142c"
    star_root = root / "data/raw/starcoderdata_9fc30b5"
    proof_root = root / "data/raw/proof_pile_2_901a927"

    all_dclm = data_entries(dclm_tree, (".jsonl.zst",))
    visible_dclm = local_complete(all_dclm, dclm_root)
    # The exact path list, commit, sizes and LFS hashes below are the portable
    # reproduction contract.  Restricting the initial rank domain to already
    # downloaded official files avoids another large DCLM transfer.
    selected_dclm = select(visible_dclm, 256)
    selected_star = select(data_entries(star_tree, (".parquet",)), 12)
    selected_proof = select(
        manifest_entries(proof_manifest, (".jsonl.zst", ".jsonl.gz", ".jsonl")),
        8,
    )

    sum_weights = sum(WEIGHTS.values())
    budgets = {}
    for name, weight in WEIGHTS.items():
        exact = TOTAL_TOKENS * weight / sum_weights
        budgets[name] = {
            "mixture_weight": weight,
            "required_training_tokens": int(exact),
            "required_tokens_with_25pct_margin": int(exact * MARGIN),
        }

    components = {
        "dclm_baseline": summarize(
            "dclm_baseline",
            dclm_tree["repo_id"],
            dclm_tree["requested_revision"],
            dclm_tree["resolved_commit"],
            selected_dclm,
            dclm_root,
            "hash rank over size-complete official files visible at lock time; exact path list is immutable",
        ),
        "starcoderdata": summarize(
            "starcoderdata",
            star_tree["repo_id"],
            star_tree["requested_revision"],
            star_tree["resolved_commit"],
            selected_star,
            star_root,
            "hash rank over all official parquet files at the pinned commit",
        ),
        "proofpile_2": summarize(
            "proofpile_2",
            proof_manifest["repo_id"],
            proof_manifest["requested_revision"],
            proof_manifest["resolved_commit"],
            selected_proof,
            proof_root,
            "hash rank over all official data files at the pinned commit",
        ),
    }

    value = {
        "state": "LOCKED_PENDING_TOKEN_COUNTS_AND_STARCODER_BYTES",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "policy": "official pinned shard subset; not a full-pool bitwise data-order reproduction",
        "source_commit_marin": "97cfef3590679c41908f5b9432d853b0228aac8c",
        "upper_bound_model": "Marin optimizer-study 1.2B",
        "core_parameters": MODEL_CORE_PARAMETERS,
        "chinchilla_multiplier": 1,
        "total_training_tokens": TOTAL_TOKENS,
        "safety_margin": MARGIN,
        "mixture_weights": WEIGHTS,
        "component_token_budgets": budgets,
        "components": components,
        "fail_closed_token_gate": (
            "After native Llama-3.1 tokenization, every component must meet its "
            "required_tokens_with_25pct_margin. Extend only that component in deterministic hash order if short."
        ),
    }
    atomic_json(Path(args.output).resolve(), value)
    print(
        json.dumps(
            {
                "state": value["state"],
                "total_training_tokens": TOTAL_TOKENS,
                "components": {
                    name: {
                        "files": component["selected_file_count"],
                        "bytes": component["selected_regular_file_bytes"],
                        "local_ready": component["local_size_ready_file_count"],
                    }
                    for name, component in components.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
