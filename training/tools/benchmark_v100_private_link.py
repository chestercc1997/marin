#!/usr/bin/env python3
"""Run one bounded, sequential private-link benchmark between two cluster nodes.

This tool never fans out. Start ``server`` on exactly one target node, then run
one ``client`` from exactly one source node. Default mode only renders the
commands and makes no connection.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOL_DIR))
from validate_v100_32gpu_cluster import validate_manifest  # noqa: E402


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=timeout)


def _ping(source_ip: str, target_ip: str) -> dict[str, Any]:
    completed = _run(["ping", "-I", source_ip, "-c", "5", "-W", "1", target_ip], timeout=10)
    matches = [float(value) for value in re.findall(r"time=([0-9.]+)\s*ms", completed.stdout)]
    if len(matches) < 4:
        raise RuntimeError(f"private ping received only {len(matches)}/5 replies")
    return {
        "reply_count": len(matches),
        "minimum_ms": min(matches),
        "median_ms": statistics.median(matches),
        "maximum_ms": max(matches),
        "raw": completed.stdout,
    }


def _iperf_summary(payload: dict[str, Any]) -> dict[str, Any]:
    end = payload.get("end", {})
    received = end.get("sum_received", {})
    sent = end.get("sum_sent", {})
    bits_per_second = received.get("bits_per_second")
    if not isinstance(bits_per_second, (int, float)) or bits_per_second <= 0:
        raise RuntimeError("iperf3 JSON has no positive end.sum_received.bits_per_second")
    return {
        "receiver_gbps": bits_per_second / 1e9,
        "sender_gbps": sent.get("bits_per_second", 0) / 1e9,
        "retransmits": sent.get("retransmits"),
        "seconds": received.get("seconds"),
        "cpu_utilization_percent": end.get("cpu_utilization_percent"),
    }


def _node(manifest: dict[str, Any], alias: str) -> dict[str, Any]:
    return next(node for node in manifest["nodes"] if node["alias"] == alias)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--source", required=True, choices=("zju-k39", "zju-k42", "zju-k51", "zju-k53"))
    parser.add_argument("--target", required=True, choices=("zju-k39", "zju-k42", "zju-k51", "zju-k53"))
    parser.add_argument("--mode", choices=("plan", "server", "client"), default="plan")
    parser.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--port", type=int, default=5201)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--parallel-streams", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.source == args.target:
        parser.error("--source and --target must be different")
    if args.mode != "plan" and not args.execute:
        parser.error("server/client mode requires --execute")
    if args.mode == "plan" and args.execute:
        parser.error("--execute is invalid with plan mode")
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    if not 5 <= args.seconds <= 30:
        parser.error("--seconds must be between 5 and 30")
    if not 1 <= args.parallel_streams <= 8:
        parser.error("--parallel-streams must be between 1 and 8")
    return args


def main() -> int:
    args = _parse_args()
    manifest = json.loads(args.manifest.read_text())
    validation = validate_manifest(manifest)
    if validation["state"] != "READY":
        raise RuntimeError("manifest is not launch-ready: " + "; ".join(validation["failures"]))
    source = _node(manifest, args.source)
    target = _node(manifest, args.target)
    common = {
        "schema_version": 1,
        "manifest_sha256": validation["manifest_sha256"],
        "source": {"alias": args.source, "private_ip": source["private_ip"]},
        "target": {"alias": args.target, "private_ip": target["private_ip"]},
        "interface": manifest["network"]["interface"],
        "mtu": manifest["network"]["mtu"],
        "port": args.port,
        "direction": args.direction,
        "bounded": True,
        "fanout": False,
    }
    if args.mode == "plan":
        output_path = args.output or (
            Path(manifest["storage"]["marin_root"])
            / "provenance/network/v100"
            / f"{args.source}__{args.target}__{args.direction}.json"
        )
        output = {
            **common,
            "state": "PLAN_READY_NOT_EXECUTED",
            "start_first_on_target": (
                f"python3 {Path(__file__).resolve()} {args.manifest.resolve()} --source {args.source} "
                f"--target {args.target} --mode server --port {args.port} --execute"
            ),
            "then_run_on_source": (
                f"python3 {Path(__file__).resolve()} {args.manifest.resolve()} --source {args.source} "
                f"--target {args.target} --mode client --direction {args.direction} --port {args.port} "
                f"--seconds {args.seconds} --parallel-streams {args.parallel_streams} "
                f"--output {shlex.quote(str(output_path.resolve()))} --execute"
            ),
            "client_evidence_output": str(output_path.resolve()),
        }
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if shutil.which("iperf3") is None:
        raise RuntimeError("iperf3 is not installed; package installation requires separate authorization")
    if args.mode == "server":
        completed = _run(
            [
                "iperf3",
                "--server",
                "--one-off",
                "--bind",
                target["private_ip"],
                "--port",
                str(args.port),
                "--json",
            ],
            timeout=60,
        )
        payload = json.loads(completed.stdout)
        print(json.dumps({**common, "state": "SERVER_COMPLETED_ONE_CLIENT", "iperf3": payload}, indent=2, sort_keys=True))
        return 0

    ping = _ping(source["private_ip"], target["private_ip"])
    command = [
        "iperf3",
        "--client",
        target["private_ip"],
        "--bind",
        source["private_ip"],
        "--port",
        str(args.port),
        "--connect-timeout",
        "5000",
        "--time",
        str(args.seconds),
        "--omit",
        "2",
        "--parallel",
        str(args.parallel_streams),
        "--zerocopy",
        "--json",
    ]
    if args.direction == "reverse":
        command.append("--reverse")
    completed = _run(command, timeout=args.seconds + 15)
    payload = json.loads(completed.stdout)
    summary = _iperf_summary(payload)
    if summary["receiver_gbps"] >= 20 and ping["median_ms"] <= 2:
        state = "READY_FOR_EFFICIENT_32GPU_CANDIDATE"
    elif summary["receiver_gbps"] >= 8 and ping["median_ms"] <= 5:
        state = "CONDITIONAL_NETWORK_LIKELY_SCALING_LIMIT"
    else:
        state = "ERROR_NETWORK_TOO_SLOW_FOR_EFFICIENT_32GPU"
    output_path = args.output or (
        Path(manifest["storage"]["marin_root"])
        / "provenance/network/v100"
        / f"{args.source}__{args.target}__{args.direction}.json"
    )
    result = {
        **common,
        "state": state,
        "ping": ping,
        "summary": summary,
        "iperf3": payload,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
    }
    _atomic_json(output_path, result)
    print(json.dumps({**result, "evidence_path": str(output_path.resolve())}, indent=2, sort_keys=True))
    return 0 if state != "ERROR_NETWORK_TOO_SLOW_FOR_EFFICIENT_32GPU" else 1


if __name__ == "__main__":
    raise SystemExit(main())
