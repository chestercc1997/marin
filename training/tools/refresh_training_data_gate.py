#!/usr/bin/env python3
"""Refresh the fail-closed Marin training-data gate from authoritative manifests."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


TOKENIZED_OUTPUTS = {
    "dclm_baseline": "dclm_baseline-0206f1",
    "starcoderdata": "starcoderdata-12f018",
    "proofpile_2": "proofpile_2-4a35c7",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def tokenized_component_is_materialized(root: Path, name: str, component: Any) -> bool:
    if not isinstance(component, dict):
        return False
    expected_output = (
        root / "data/tokenized/official_1p2b_1x_subset_v1" / TOKENIZED_OUTPUTS[name]
    ).resolve()
    recorded_output = component.get("output")
    if not isinstance(recorded_output, str):
        return False
    recorded_path = Path(recorded_output)
    if not recorded_path.is_absolute():
        recorded_path = root / recorded_path
    try:
        output_matches = recorded_path.resolve() == expected_output
    except OSError:
        return False
    ledger = expected_output / "train/shard_ledger.json"
    return (
        output_matches
        and expected_output.is_dir()
        and ledger.is_file()
        and component.get("ledger_present") is True
        and component.get("token_count_ready") is True
        and isinstance(component.get("cache_file_count"), int)
        and component["cache_file_count"] > 0
        and isinstance(component.get("cache_regular_file_bytes"), int)
        and component["cache_regular_file_bytes"] > 0
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--gate", default="./data/manifests/TRAINING_DATA_GATE_20260810.json"
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    gate_path = Path(args.gate).resolve()
    gate = json.loads(gate_path.read_text())

    subset_contract = read_json(
        root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json"
    ) or {}
    subset_verification = read_json(
        root / "provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
    ) or {}
    tokenizer = read_json(root / "provenance/LLAMA31_TOKENIZER_EQUIVALENCE.json") or {}
    tokenized = read_json(root / "provenance/NATIVE_TOKENIZATION_VERIFICATION.json") or {}
    component_states = {
        name: subset_verification.get("components", {}).get(name, {}).get("state", "NOT_READY")
        for name in ("dclm_baseline", "starcoderdata", "proofpile_2")
    }
    proof_ready = component_states["proofpile_2"] == "READY"
    dclm_ready = component_states["dclm_baseline"] == "READY"
    starcoder_ready = component_states["starcoderdata"] == "READY"
    tokenizer_ready = tokenizer.get("state") == "READY_BEHAVIOR_EQUIVALENT"
    tokenized_components = tokenized.get("components", {})
    tokenized_ready = (
        tokenized.get("state") == "READY"
        and not tokenized.get("failures")
        and isinstance(tokenized_components, dict)
        and set(tokenized_components) == set(TOKENIZED_OUTPUTS)
        and all(
            tokenized_component_is_materialized(root, name, tokenized_components.get(name))
            for name in TOKENIZED_OUTPUTS
        )
    )

    for name in component_states:
        selected = subset_contract.get("components", {}).get(name, {})
        gate["components"][name].update(
            {
                "state": component_states[name],
                "acquisition_policy": "OFFICIAL_PINNED_1P2B_1X_SUBSET_V1",
                "selected_files": selected.get("selected_file_count"),
                "selected_bytes": selected.get("selected_regular_file_bytes"),
                "resolved_commit": selected.get("resolved_commit"),
            }
        )
    gate["data_scope"] = {
        "policy": "official pinned subset sized for Marin optimizer-study 1.2B/1x plus 25 percent token margin",
        "contract": str(root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json"),
        "verification": str(
            root / "provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
        ),
        "not_claimed": "full-pool bitwise data-order reproduction",
        "user_authorized": True,
    }
    gate["native_tokenized_artifacts_ready"] = tokenized_ready
    gate["native_tokenized_verification"] = str(
        root / "provenance/NATIVE_TOKENIZATION_VERIFICATION.json"
    )
    gate["official_subset_training_allowed"] = (
        proof_ready and dclm_ready and starcoder_ready and tokenizer_ready and tokenized_ready
    )
    gate["strict_training_allowed"] = gate["official_subset_training_allowed"]
    gate["strict_full_snapshot_training_allowed"] = False
    blockers = []
    for name, ready in (
        ("proof_pile_2_raw", proof_ready),
        ("dclm_baseline_raw", dclm_ready),
        ("starcoderdata_raw", starcoder_ready),
        ("tokenizer_equivalence", tokenizer_ready),
        ("native_tokenized_mixture", tokenized_ready),
    ):
        if not ready:
            blockers.append(name)
    gate["blocking_components"] = blockers
    gate["gate"] = (
        "READY_OFFICIAL_1P2B_SUBSET_INPUTS"
        if gate["official_subset_training_allowed"]
        else "BLOCKED_OFFICIAL_1P2B_SUBSET_INPUTS"
    )
    gate["checked_at_utc"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    temporary = gate_path.with_suffix(gate_path.suffix + ".partial")
    temporary.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
    temporary.replace(gate_path)
    print(
        json.dumps(
            {
                "gate": gate["gate"],
                "strict_training_allowed": gate["strict_training_allowed"],
                "official_subset_training_allowed": gate[
                    "official_subset_training_allowed"
                ],
                "blocking_components": blockers,
            },
            indent=2,
        )
    )
    return 0 if gate["official_subset_training_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
