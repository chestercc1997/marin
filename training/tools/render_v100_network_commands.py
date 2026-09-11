#!/usr/bin/env python3
"""Render the bounded K39-to-worker private-network acceptance matrix."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import resolve_cluster_paths, repo_path

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOL_DIR))

from validate_v100_32gpu_cluster import validate_manifest  # noqa: E402


BENCHMARK = repo_path('training/tools/benchmark_v100_private_link.py')


def _command(parts: list[str]) -> str:
    return shlex.join(parts)


def build_matrix(manifest_path: Path, manifest: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    root = Path(manifest["storage"]["marin_root"])
    checks = []
    for target in manifest["nodes"]:
        if target["alias"] == "zju-k39":
            continue
        for direction in ("forward", "reverse"):
            output = root / "provenance/network/v100" / f"zju-k39__{target['alias']}__{direction}.json"
            common = [
                "python3",
                str(BENCHMARK),
                str(manifest_path),
                "--source",
                "zju-k39",
                "--target",
                target["alias"],
                "--port",
                "5201",
            ]
            checks.append(
                {
                    "sequence": len(checks) + 1,
                    "source": "zju-k39",
                    "target": target["alias"],
                    "direction": direction,
                    "start_on_target_first": _command([*common, "--mode", "server", "--execute"]),
                    "then_run_on_k39": _command(
                        [
                            *common,
                            "--mode",
                            "client",
                            "--direction",
                            direction,
                            "--seconds",
                            "15",
                            "--parallel-streams",
                            "4",
                            "--output",
                            str(output),
                            "--execute",
                        ]
                    ),
                    "evidence_path": str(output),
                    "acceptance": {"minimum_receiver_gbps": 20, "maximum_median_rtt_ms": 2},
                }
            )
    return {
        "state": "COMMANDS_RENDERED_NOT_EXECUTED",
        "manifest_sha256": validation["manifest_sha256"],
        "strictly_sequential": True,
        "connection_fanout": False,
        "instructions": [
            "Run exactly one numbered check at a time.",
            "Start the one-off server on the named target, then run its paired client on zju-k39.",
            "Wait for both commands to exit before moving to the next check.",
            "Stop after the first timeout, identity mismatch, nonzero exit, or sub-threshold result.",
            "Do not install iperf3 without separate package-install approval.",
        ],
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = resolve_cluster_paths(json.loads(manifest_path.read_text()))
    validation = validate_manifest(manifest)
    if validation["state"] != "READY":
        raise RuntimeError("manifest is not launch-ready: " + "; ".join(validation["failures"]))
    print(json.dumps(build_matrix(manifest_path, manifest, validation), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
