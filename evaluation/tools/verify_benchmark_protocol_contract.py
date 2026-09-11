#!/usr/bin/env python3
"""Verify the Marin paper/community benchmark contract without model evaluation."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any


PAPER_TASKS = (
    "lambada_openai",
    "openbookqa",
    "winogrande",
    "piqa",
    "boolq",
    "wsc273",
    "hellaswag",
    "arc_challenge",
    "arc_easy",
    "copa",
)


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={path}", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def core_settings(path: Path) -> list[tuple[str, int]]:
    text = path.read_text()
    block = text.split("CORE_TASKS = (", 1)[1].split("\n)\n", 1)[0]
    block = "\n".join(
        line for line in block.splitlines() if not line.lstrip().startswith("#")
    )
    return [
        (name, int(shots))
        for name, shots in re.findall(r'EvalTaskConfig\("([^"]+)",\s*(\d+)', block)
    ]


def check(name: str, condition: bool, actual: Any, expected: Any) -> dict[str, Any]:
    return {"name": name, "ok": bool(condition), "actual": actual, "expected": expected}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument("--contract", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    contract_path = Path(args.contract).resolve()
    output = Path(args.output).resolve()
    contract = json.loads(contract_path.read_text())
    paper = contract["optimizer_paper"]
    community = contract["community_core"]

    paper_source = root / "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c"
    current_source = root / "code/marin-main"
    paper_harness = Path(paper["harness_root"])
    community_harness = Path(community["harness_root"])
    paper_manifest = json.loads(Path(paper["task_object_manifest"]).read_text())
    community_manifest = json.loads(Path(community["task_object_manifest"]).read_text())
    extended_manifest = json.loads(
        Path(contract["community_extended"]["task_object_manifest"]).read_text()
    )
    effective_snapshots = read_json(
        root / "evaluation/manifests/pinned_hf_effective_snapshots.json"
    )
    local_reuse_audit = read_json(
        root / "provenance/evaluation/PINNED_HF_LOCAL_REUSE_AUDIT.json"
    )

    paper_source_settings = core_settings(paper_source / "experiments/evals/task_configs.py")
    current_source_settings = core_settings(current_source / "experiments/evals/task_configs.py")
    paper_contract_settings = [(entry["task"], int(entry["shots"])) for entry in paper["tasks"]]
    community_contract_settings = [
        (entry["task"], int(entry["shots"])) for entry in community["settings"]
    ]

    checks: list[dict[str, Any]] = []
    checks.append(
        check(
            "paper_task_order",
            tuple(name for name, _ in paper_contract_settings) == PAPER_TASKS,
            [name for name, _ in paper_contract_settings],
            list(PAPER_TASKS),
        )
    )
    source_map = {}
    for name, shots in paper_source_settings:
        source_map.setdefault(name, set()).add(shots)
    checks.append(
        check(
            "paper_shots_source_derived",
            all(shots in source_map.get(name, set()) for name, shots in paper_contract_settings),
            paper_contract_settings,
            "each pair present in pinned Marin CORE_TASKS",
        )
    )
    checks.append(
        check(
            "paper_manifest_exact_10_ready",
            [entry["task"] for entry in paper_manifest] == list(PAPER_TASKS)
            and all(entry["state"] == "READY" for entry in paper_manifest),
            [(entry["task"], entry["state"]) for entry in paper_manifest],
            [(name, "READY") for name in PAPER_TASKS],
        )
    )
    checks.append(
        check(
            "paper_harness_commit",
            git_head(paper_harness) == paper["harness_commit"],
            git_head(paper_harness),
            paper["harness_commit"],
        )
    )
    checks.append(
        check(
            "community_harness_commit",
            git_head(community_harness) == community["harness_commit"],
            git_head(community_harness),
            community["harness_commit"],
        )
    )
    checks.append(
        check(
            "community_source_commit",
            git_head(current_source) == community["marin_source_commit"],
            git_head(current_source),
            community["marin_source_commit"],
        )
    )
    checks.append(
        check(
            "community_13_settings_source_derived",
            community_contract_settings == current_source_settings,
            community_contract_settings,
            current_source_settings,
        )
    )
    expected_community_tasks = sorted(set(name for name, _ in current_source_settings))
    checks.append(
        check(
            "community_manifest_12_unique_ready",
            sorted(entry["task"] for entry in community_manifest) == expected_community_tasks
            and all(entry["state"] == "READY" for entry in community_manifest),
            sorted((entry["task"], entry["state"]) for entry in community_manifest),
            [(name, "READY") for name in expected_community_tasks],
        )
    )
    expected_extended_ready = sorted(contract["community_extended"]["ready"])
    actual_extended_ready = sorted(
        entry["task"] for entry in extended_manifest if entry["state"] == "READY"
    )
    actual_extended_blocked = sorted(
        entry["task"] for entry in extended_manifest if entry["state"] != "READY"
    )
    checks.append(
        check(
            "community_extended_7_ready",
            actual_extended_ready == expected_extended_ready,
            actual_extended_ready,
            expected_extended_ready,
        )
    )
    checks.append(
        check(
            "community_extended_gpqa_only_blocker",
            actual_extended_blocked == ["leaderboard_gpqa"],
            actual_extended_blocked,
            ["leaderboard_gpqa"],
        )
    )
    ready_snapshots = [
        (entry["repo_id"], entry["requested_revision"])
        for entry in effective_snapshots
        if entry.get("state") == "READY"
    ]
    blocked_snapshots = sorted(
        (entry["repo_id"], entry["requested_revision"])
        for entry in effective_snapshots
        if entry.get("state") != "READY"
    )
    expected_blocked_snapshots = sorted(
        [
            ("Idavidrein/gpqa", "90b8e5b"),
            ("allenai/paloma", "65cd6fc"),
        ]
    )
    checks.append(
        check(
            "effective_pinned_hf_snapshots_20_of_22_ready",
            len(effective_snapshots) == 22
            and len(ready_snapshots) == 20
            and blocked_snapshots == expected_blocked_snapshots,
            {
                "total": len(effective_snapshots),
                "ready": len(ready_snapshots),
                "blocked": blocked_snapshots,
            },
            {"total": 22, "ready": 20, "blocked": expected_blocked_snapshots},
        )
    )
    checks.append(
        check(
            "removed_revision_local_reuse_audit",
            local_reuse_audit.get("state") == "READY"
            and local_reuse_audit.get("failures") == [],
            {
                "state": local_reuse_audit.get("state"),
                "failures": local_reuse_audit.get("failures"),
            },
            {"state": "READY", "failures": []},
        )
    )

    for entry in paper["tasks"]:
        config_path = paper_harness / entry["harness_config"]
        config_text = config_path.read_text()
        dependency_text = config_text
        include_match = re.search(r"(?m)^include:\s*(\S+)", config_text)
        if include_match:
            dependency_text += "\n" + (config_path.parent / include_match.group(1)).read_text()
        checks.append(
            check(
                f"paper_task_config:{entry['task']}",
                config_path.is_file()
                and f"{entry['evaluation_split']}_split:" in dependency_text
                and f"metric: {entry['primary_metric']}" in dependency_text,
                str(config_path),
                {
                    "split": entry["evaluation_split"],
                    "metric": entry["primary_metric"],
                },
            )
        )

    result_entries = list((root / "evaluation/results").iterdir())
    checks.append(
        check(
            "evaluation_not_authorized",
            contract["model_evaluation_authorized"] is False,
            contract["model_evaluation_authorized"],
            False,
        )
    )
    checks.append(
        check(
            "no_evaluation_results",
            not result_entries,
            [entry.name for entry in result_entries],
            [],
        )
    )

    failures = [item for item in checks if not item["ok"]]
    manifest = {
        "state": "READY_PROTOCOL_DATA_ONLY" if not failures else "ERROR",
        "contract": str(contract_path),
        "checks": checks,
        "failures": failures,
        "paper_task_count": len(paper_contract_settings),
        "community_setting_count": len(community_contract_settings),
        "community_unique_task_count": len(expected_community_tasks),
        "effective_pinned_snapshot_count": len(effective_snapshots),
        "effective_pinned_snapshot_ready_count": len(ready_snapshots),
        "model_evaluation_run": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    print(json.dumps({"state": manifest["state"], "failure_count": len(failures)}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
