#!/usr/bin/env python3
"""Verify every locked Marin official-subset file by size and LFS SHA256."""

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


LOCAL_ROOTS = {
    "dclm_baseline": "data/raw/dclm_baseline_official_a3b142c",
    "starcoderdata": "data/raw/starcoderdata_9fc30b5",
    "proofpile_2": "data/raw/proof_pile_2_901a927",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--contract",
        default="./data/manifests/OFFICIAL_1P2B_1X_SUBSET.json",
    )
    parser.add_argument(
        "--output",
        default="./provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    contract_path = Path(args.contract).resolve()
    contract = json.loads(contract_path.read_text())

    components = {}
    global_failures = []
    for name, relative_root in LOCAL_ROOTS.items():
        component = contract["components"][name]
        local_root = root / relative_root
        failures = []
        verified_files = 0
        verified_bytes = 0
        for item in component["files"]:
            relative = Path(item["path"])
            path = local_root / relative
            expected_bytes = int(item["bytes"])
            expected_hash = item.get("lfs_sha256")
            if not path.is_file():
                failures.append({"path": item["path"], "reason": "missing"})
                continue
            actual_bytes = path.stat().st_size
            if actual_bytes != expected_bytes:
                failures.append(
                    {
                        "path": item["path"],
                        "reason": "size_mismatch",
                        "expected_bytes": expected_bytes,
                        "actual_bytes": actual_bytes,
                    }
                )
                continue
            if not expected_hash:
                failures.append({"path": item["path"], "reason": "missing_official_lfs_sha256"})
                continue
            actual_hash = sha256_file(path)
            if actual_hash != expected_hash:
                failures.append(
                    {
                        "path": item["path"],
                        "reason": "sha256_mismatch",
                        "expected_sha256": expected_hash,
                        "actual_sha256": actual_hash,
                    }
                )
                continue
            verified_files += 1
            verified_bytes += actual_bytes

        expected_files = int(component["selected_file_count"])
        expected_bytes = int(component["selected_regular_file_bytes"])
        ready = (
            not failures
            and verified_files == expected_files
            and verified_bytes == expected_bytes
        )
        state = "READY" if ready else "NOT_READY"
        components[name] = {
            "state": state,
            "local_root": str(local_root),
            "expected_files": expected_files,
            "expected_bytes": expected_bytes,
            "verified_files": verified_files,
            "verified_bytes": verified_bytes,
            "failures": failures,
        }
        if not ready:
            global_failures.append(name)

    value = {
        "state": "READY" if not global_failures else "NOT_READY",
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "contract": str(contract_path),
        "components": components,
        "blocking_components": global_failures,
        "model_evaluation_run": False,
        "tokenization_run": False,
        "training_run": False,
    }
    atomic_json(Path(args.output).resolve(), value)
    print(
        json.dumps(
            {
                "state": value["state"],
                "components": {
                    name: {
                        "state": component["state"],
                        "verified_files": component["verified_files"],
                        "expected_files": component["expected_files"],
                    }
                    for name, component in components.items()
                },
            },
            indent=2,
        )
    )
    return 0 if not global_failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
