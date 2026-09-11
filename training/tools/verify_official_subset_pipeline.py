#!/usr/bin/env python3
"""Audit the user-authorized official-subset tmux training pipeline."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from typing import Any


MODELS = ["130m", "300m", "520m"]
TMUX_SESSIONS = ["marin_starcoder_1p2b_subset", "marin_official_130_300_520"]
FORBIDDEN = ("ABC-LLM_data", "dolma17", "pes2o", "recipe_port")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.is_file() else {}


def read_status(path: Path) -> dict[str, str]:
    result = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, separator, value = line.partition("\t")
            if separator:
                result[key] = value
    return result


def tmux_session(name: str) -> dict[str, Any]:
    completed = subprocess.run(
        ["tmux", "list-panes", "-t", name, "-F", "#{pane_pid}\t#{pane_dead}\t#{pane_current_command}"],
        text=True,
        capture_output=True,
        check=False,
    )
    panes = []
    if completed.returncode == 0:
        for line in completed.stdout.splitlines():
            pid, dead, command = line.split("\t", 2)
            panes.append({"pid": int(pid), "dead": dead == "1", "command": command})
    return {
        "name": name,
        "alive": completed.returncode == 0 and bool(panes) and not any(p["dead"] for p in panes),
        "panes": panes,
        "error": completed.stderr.strip() or None,
    }


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output",
        default="./provenance/OFFICIAL_SUBSET_PIPELINE_VERIFICATION.json",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    failures = []

    subset = read_json(root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json")
    subset_verification = read_json(
        root / "provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
    )
    gate = read_json(root / "data/manifests/TRAINING_DATA_GATE_20260810.json")
    authorization = read_json(
        root / "training/authorizations/TRAIN_130_300_520_20260810.json"
    )
    contracts = read_json(root / "training/recipes/official_1x_gpu4/INDEX.json")
    pipeline_status = read_status(
        root / "provenance/training/MARIN_130_300_520_PIPELINE.status.tsv"
    )
    star_status = read_status(
        root / "provenance/downloads/starcoderdata_1p2b_subset.status.tsv"
    )
    environment_status = read_status(
        root / "provenance/env_status/marin-97cfef-cuda12.status.tsv"
    )
    tmux = {name: tmux_session(name) for name in TMUX_SESSIONS}

    if subset.get("total_training_tokens") != 24_159_191_040:
        failures.append("1.2B/1x upper-bound token contract mismatch")
    if subset.get("mixture_weights") != {
        "dclm_baseline": 3.8,
        "starcoderdata": 0.25,
        "proofpile_2": 0.055,
    }:
        failures.append("official mixture weights mismatch")
    if subset.get("source_commit_marin") != "97cfef3590679c41908f5b9432d853b0228aac8c":
        failures.append("Marin source commit mismatch")
    for name in ("dclm_baseline", "starcoderdata", "proofpile_2"):
        component = subset.get("components", {}).get(name, {})
        if not component.get("files"):
            failures.append(f"empty subset component: {name}")
        for item in component.get("files", []):
            if not item.get("lfs_sha256"):
                failures.append(f"missing official LFS hash: {name}:{item.get('path')}")

    for name in ("dclm_baseline", "proofpile_2"):
        if subset_verification.get("components", {}).get(name, {}).get("state") != "READY":
            failures.append(f"already-local component is not hash READY: {name}")
    star_component_state = (
        subset_verification.get("components", {}).get("starcoderdata", {}).get("state")
    )
    if star_component_state not in {"READY", "NOT_READY"}:
        failures.append(f"unexpected StarCoderData component state: {star_component_state}")

    if authorization.get("training_authorized") is not True:
        failures.append("training authorization is missing")
    if authorization.get("scope", {}).get("models") != MODELS:
        failures.append("authorized model order mismatch")
    if authorization.get("scope", {}).get("gpu_count") != 4:
        failures.append("authorized GPU count mismatch")
    if authorization.get("model_evaluation_authorized") is not False:
        failures.append("model evaluation must remain unauthorized")
    if contracts.get("launch_authorized") is not True:
        failures.append("generated GPU4 contracts lost training authorization")
    if contracts.get("model_evaluation_authorized") is not False:
        failures.append("generated GPU4 contracts enabled model evaluation")

    if pipeline_status.get("state") not in {"WAITING", "RUNNING", "COMPLETE"}:
        failures.append(f"unexpected pipeline state: {pipeline_status.get('state')}")
    if pipeline_status.get("gpu_ids") != "0,1,2,3":
        failures.append("pipeline GPU IDs mismatch")
    if pipeline_status.get("model_evaluation") != "DISABLED":
        failures.append("pipeline model evaluation is not disabled")
    if star_status.get("state") not in {"WAITING_FOR_HF_TOKEN", "DOWNLOADING", "READY"}:
        failures.append(f"unexpected StarCoderData tmux state: {star_status.get('state')}")
    required_tmux = {
        "marin_official_130_300_520": pipeline_status.get("state") != "COMPLETE",
        "marin_starcoder_1p2b_subset": star_status.get("state") != "READY",
    }
    for name, state in tmux.items():
        if required_tmux[name] and not state["alive"]:
            failures.append(f"tmux session not alive while active: {name}")

    audited_files = [
        root / "training/tools/run_marin_130_300_520_pipeline.sh",
        root / "training/tools/run_official_1x_gpu4_train.py",
        root / "training/tools/run_native_tokenization.py",
        root / "training/authorizations/TRAIN_130_300_520_20260810.json",
        root / "data/manifests/OFFICIAL_1P2B_1X_SUBSET.json",
    ]
    for path in audited_files:
        if not path.is_file():
            failures.append(f"required pipeline file missing: {path}")
            continue
        text = path.read_text(errors="replace")
        for prohibited in FORBIDDEN:
            if prohibited in text:
                failures.append(f"pipeline file contains prohibited reference {prohibited}: {path}")

    complete = pipeline_status.get("state") == "COMPLETE"
    state = "ERROR" if failures else ("READY_COMPLETE" if complete else "IN_PROGRESS_VALID")
    report = {
        "state": state,
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "root": str(root),
        "subset_contract_state": subset.get("state"),
        "subset_verification_state": subset_verification.get("state"),
        "starcoderdata_component_state": star_component_state,
        "training_data_gate": gate.get("gate"),
        "environment_state": environment_status.get("state"),
        "pipeline_status": pipeline_status,
        "starcoderdata_status": star_status,
        "tmux": tmux,
        "training_authorized": authorization.get("training_authorized"),
        "model_evaluation_authorized": authorization.get("model_evaluation_authorized"),
        "failures": failures,
    }
    atomic_json(Path(args.output).resolve(), report)
    print(json.dumps({"state": state, "failures": failures}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
