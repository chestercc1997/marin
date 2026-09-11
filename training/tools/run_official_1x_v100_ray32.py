#!/usr/bin/env python3
"""Plan, preflight, or launch the staged V100 Marin 130M run.

The driver deliberately uses Ray only for gang placement.  Validation scopes
grow from one GPU to the fixed four-node 32-GPU 8+8+8+8 layout; every selected actor
joins one ``jax.distributed`` job as a single-device process.  Running this
file without ``--execute`` is read-only and does not import Ray or JAX.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import socket
import subprocess
import shutil
import sys
import threading
import time
from pathlib import Path
import sys as _path_sys
_path_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marin_paths import repo_path, resolve_cluster_paths
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
sys.path.insert(0, str(TOOL_DIR))

from validate_v100_32gpu_cluster import EXPECTED_SLOTS, EXPECTED_WORLD_SIZE, validate_manifest  # noqa: E402
from verify_v100_runtime_tree import verify as verify_runtime_tree  # noqa: E402
from verify_v100_tokenized_replica import verify as verify_tokenized_replica  # noqa: E402


DEFAULT_MANIFEST = repo_path(os.environ.get('MARIN_CLUSTER_CONFIG', 'training/configs/V100_32GPU_CLUSTER.json'))
EXAMPLE_MANIFEST = REPO_ROOT / "training/configs/V100_32GPU_CLUSTER.example.json"
AUTHORIZATION_REL = Path("training/authorizations/TRAIN_130M_V100_4NODE_32GPU_20260823.json")
CONTRACT_REL = Path("training/recipes/OFFICIAL_1X_CONTRACTS.json")
TOKENIZATION_REL = Path("provenance/NATIVE_TOKENIZATION_VERIFICATION.json")
DATA_GATE_REL = Path("data/manifests/TRAINING_DATA_GATE_20260810.json")
RUNTIME_CONTRACT_REL = Path("provenance/OFFICIAL_1X_RUNTIME_CONTRACT_VERIFICATION.json")
ATTENTION_GATE_REL = Path("provenance/v100/V100_ATTENTION_BENCHMARK.json")
RUNTIME_SOURCE_REL = Path("code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime")
TOKENIZER_REL = Path("data/tokenizer/llama3_1_8b")
RAW_VIEW_REL = Path("data/views/official_1p2b_1x_subset_v1")

PROXY_VARIABLES = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
)
COMPONENT_CACHE_SUFFIXES = {
    "dclm_baseline": "dclm_baseline-0206f1",
    "starcoderdata": "starcoderdata-12f018",
    "proofpile_2": "proofpile_2-4a35c7",
}
STAGE_STEPS = {
    "smoke10": 10,
    "smoke100": 100,
    "strict100": 100,
    "strict1280": 1280,
    "full": 5120,
}
STRICT_PREFIX_STAGES = {"strict100", "strict1280"}
NON_TRAINING_STAGES = {"preflight", "collective", "checkpoint_io"}
SCOPE_GLOBAL_RANKS = {
    "k39-1gpu": [0],
    "k39-8gpu": list(range(8)),
    "k39-k42-2gpu": [0, 8],
    "k39-k42-16gpu": list(range(16)),
    "all-32gpu": list(range(32)),
}
SEQUENCES_PER_GPU_PER_UPDATE = 4
JAX_GPU_MEMORY_FRACTION = "0.98"
NON_TRAINING_SUCCESS_STATES = {
    "preflight": "PREFLIGHT_READY",
    "collective": "COLLECTIVE_READY",
    "checkpoint_io": "CHECKPOINT_IO_READY",
}
NETWORK_EVIDENCE_REL = Path("provenance/network/v100")
MINIMUM_PRIVATE_LINK_GBPS = 8.0
MINIMUM_MULTIGPU_COLLECTIVE_BUS_GBPS = MINIMUM_PRIVATE_LINK_GBPS * 0.5
ACCEPTABLE_PRIVATE_LINK_STATES = {
    "READY_FOR_EFFICIENT_32GPU_CANDIDATE",
    "CONDITIONAL_NETWORK_LIKELY_SCALING_LIMIT",
}


class _WaitAfterCheckpointHook:
    """Number checkpoints by completed updates and make async saves durable."""

    def __init__(self, delegate: Any, final_step: int | None = None):
        self._delegate = delegate
        self._final_step = final_step

    def on_step(self, info: Any, force: bool = False) -> None:
        # Levanter's StepInfo.step is zero-based (state.step - 1), while
        # checkpoint directories and this launcher's resume contract count
        # completed optimizer updates.  Present next_step to the checkpointer.
        checkpoint_info = type(
            "CompletedUpdateCheckpointInfo",
            (),
            {"step": info.next_step, "state": info.state},
        )()
        # Trainer registers ``checkpointer.on_step`` as a plain callable and
        # wraps it in LambdaCallback.  That wrapper does not forward Trainer's
        # final ``force=True`` flag, so make reaching the configured training
        # horizon an explicit force-save condition here.
        force = force or (
            self._final_step is not None and checkpoint_info.step >= self._final_step
        )
        # Do not rewrite a checkpoint that the regular cadence just committed.
        if force and getattr(self._delegate, "_last_save_step", None) == checkpoint_info.step:
            force = False
        self._delegate.on_step(checkpoint_info, force=force)
        self._delegate.wait_until_finished()

    def wait_until_finished(self) -> None:
        self._delegate.wait_until_finished()


@dataclasses.dataclass(frozen=True)
class _FixedScheduleOptimizerConfig:
    """Build an optimizer against the official horizon while executing a short prefix."""

    delegate: Any
    schedule_steps: int

    def build(self, _execution_steps: int) -> Any:
        return self.delegate.build(self.schedule_steps)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _load_and_validate_manifest(path: Path, *, allow_example: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = resolve_cluster_paths(_read_json(path))
    result = validate_manifest(manifest, allow_placeholders=allow_example)
    valid_states = {"READY", "EXAMPLE_READY"} if allow_example else {"READY"}
    if result["state"] not in valid_states:
        raise RuntimeError("cluster manifest is not launch-ready: " + "; ".join(result["failures"]))
    return manifest, result


def _selected_rank_map(validation: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    global_by_rank = {entry["rank"]: entry for entry in validation["rank_map"]}
    selected = []
    for process_rank, global_rank in enumerate(SCOPE_GLOBAL_RANKS[scope]):
        entry = dict(global_by_rank[global_rank])
        entry["global_rank"] = global_rank
        entry["rank"] = process_rank
        selected.append(entry)
    return selected


def _stage_checkpoint_root(manifest: dict[str, Any], scope: str, stage: str) -> Path:
    root = Path(manifest["storage"]["checkpoint_root"])
    if scope == "all-32gpu":
        return root / stage
    return root / "validation" / scope / stage


def _plan(manifest: dict[str, Any], validation: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    rank_map = _selected_rank_map(validation, args.scope)
    world_size = len(rank_map)
    bundles = []
    for entry in rank_map:
        bundles.append(
            {
                "bundle_index": entry["rank"],
                "rank": entry["rank"],
                "global_rank": entry["global_rank"],
                "alias": entry["alias"],
                "resources": {"CPU": 1, "GPU": 1, entry["ray_resource"]: 1},
            }
        )
    stage = args.stage
    steps = STAGE_STEPS.get(stage)
    global_batch_sequences = world_size * SEQUENCES_PER_GPU_PER_UPDATE
    gradient_accumulation = SEQUENCES_PER_GPU_PER_UPDATE
    checkpoint_path = None
    if stage not in NON_TRAINING_STAGES:
        checkpoint_path = str(_stage_checkpoint_root(manifest, args.scope, stage))
    return {
        "state": "PLAN_READY",
        "would_execute": bool(args.execute),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": validation["manifest_sha256"],
        "stage": stage,
        "scope": args.scope,
        "model": "130m",
        "steps": steps,
        "world_size": world_size,
        "processes_per_gpu": 1,
        "official_32gpu_global_batch_sequences": 128,
        "global_batch_sequences": global_batch_sequences,
        "per_device_parallelism": 1,
        "gradient_accumulation_steps": gradient_accumulation,
        "parallelism": {"data": world_size, "fsdp": None, "tensor": 1},
        "precision": args.precision,
        "attention_backend": args.attention_backend,
        "flash_block_size": args.flash_block_size if args.attention_backend == "jax_flash" else None,
        "coordinator_address": validation["coordinator_address"],
        "network": manifest["network"],
        "checkpoint_path": checkpoint_path,
        "checkpoint_every_steps": _checkpoint_every(stage),
        "collective": (
            {
                "payload_mib_per_rank": args.collective_mib,
                "warmup": args.collective_warmup,
                "iterations": args.collective_iterations,
                "operation": f"jax.pmap lax.psum across all {world_size} selected ranks",
            }
            if stage == "collective"
            else None
        ),
        "checkpoint_io": (
            {
                "payload_mib_per_rank": args.checkpoint_probe_mib,
                "writers": world_size,
                "checks": ["cross-node visibility", "content SHA-256", "atomic rename", "fsync"],
                "cleanup": "probe directory is removed after every rank verifies it",
            }
            if stage == "checkpoint_io"
            else None
        ),
        "placement_strategy": "PACK_WITH_EXACT_CUSTOM_NODE_RESOURCES",
        "bundles": bundles,
    }


def _checkpoint_every(stage: str) -> int | None:
    if stage == "smoke10":
        return 10
    if stage == "smoke100":
        return 100
    if stage == "strict100":
        return 100
    if stage == "strict1280":
        return 256
    if stage == "full":
        return 256
    return None


def _checkpoint_metadata(checkpoint_root: Path, step: int) -> dict[str, Any]:
    path = checkpoint_root / f"step-{step}" / "metadata.json"
    metadata = _read_json(path)
    if metadata.get("step") != step:
        raise RuntimeError(f"checkpoint metadata step mismatch at {path}: {metadata.get('step')!r}")
    timestamp = metadata.get("timestamp")
    if not isinstance(timestamp, str):
        raise RuntimeError(f"checkpoint metadata timestamp missing at {path}")
    try:
        dt.datetime.fromisoformat(timestamp)
    except ValueError as error:
        raise RuntimeError(f"checkpoint metadata timestamp invalid at {path}: {timestamp!r}") from error
    if not isinstance(metadata.get("is_temporary"), bool):
        raise RuntimeError(f"checkpoint metadata is_temporary must be boolean at {path}")
    return {"path": str(path), "sha256": _sha256_file(path), "metadata": metadata}


def _wait_for_checkpoint(checkpoint_root: Path, step: int, timeout_seconds: int) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            return _checkpoint_metadata(checkpoint_root, step)
        except (OSError, RuntimeError) as error:
            last_error = error
            time.sleep(2)
    raise RuntimeError(
        f"timed out after {timeout_seconds}s waiting for checkpoint step {step} under {checkpoint_root}: {last_error}"
    )


def _expected_training_run_contract(
    manifest: dict[str, Any],
    validation: dict[str, Any],
    plan: dict[str, Any],
    args: argparse.Namespace,
    gate_hashes: dict[str, Any],
) -> dict[str, Any]:
    rank_map = _selected_rank_map(validation, args.scope)
    recipe = _read_json(Path(manifest["storage"]["marin_root"]) / CONTRACT_REL)
    model_recipe = recipe["models"]["130m"]
    official_warmup_steps = model_recipe["warmup_steps"]
    optimizer_schedule_steps = (
        model_recipe["total_steps"] if args.stage in STRICT_PREFIX_STAGES else STAGE_STEPS[args.stage]
    )
    return {
        "schema_version": 1,
        "model": "130m",
        "stage": args.stage,
        "scope": args.scope,
        "run_id": f"official-1x-130m-v100-{args.scope}-{args.stage}",
        "manifest_sha256": validation["manifest_sha256"],
        "source_commit": manifest["environment"]["source_commit"],
        "world_size": plan["world_size"],
        "rank_map": [
            {
                "rank": entry["rank"],
                "global_rank": entry["global_rank"],
                "alias": entry["alias"],
                "private_ip": entry["private_ip"],
                "configured_gpu_id": entry["configured_gpu_id"],
            }
            for entry in rank_map
        ],
        "steps": STAGE_STEPS[args.stage],
        "execution_steps": STAGE_STEPS[args.stage],
        "optimizer_schedule_steps": optimizer_schedule_steps,
        "global_batch_sequences": plan["global_batch_sequences"],
        "per_device_parallelism": plan["per_device_parallelism"],
        "gradient_accumulation_steps": plan["gradient_accumulation_steps"],
        "official_optimizer_warmup_steps": official_warmup_steps,
        "effective_optimizer_warmup_steps": (
            official_warmup_steps
            if args.stage in STRICT_PREFIX_STAGES
            else _effective_optimizer_warmup_steps(STAGE_STEPS[args.stage], official_warmup_steps)
        ),
        "parallelism": plan["parallelism"],
        "precision": args.precision,
        "attention_backend": args.attention_backend,
        "flash_block_size": args.flash_block_size if args.attention_backend == "jax_flash" else None,
        "checkpoint_every_steps": _checkpoint_every(args.stage),
        "checkpoint_commit_mode": "completed_update_number_and_wait_after_hook",
        "gate_hashes": gate_hashes,
    }


def _ensure_training_run_contract(checkpoint_root: Path, expected: dict[str, Any]) -> dict[str, Any]:
    contract_path = checkpoint_root / "RUN_CONTRACT.json"
    if contract_path.is_file():
        actual = _read_json(contract_path)
        if actual != expected:
            raise RuntimeError(f"training run contract mismatch at {contract_path}")
        return {"state": "MATCHED_EXISTING", "path": str(contract_path), "sha256": _sha256_file(contract_path)}
    if checkpoint_root.exists():
        unexpected = sorted(path.name for path in checkpoint_root.iterdir())
        if unexpected:
            raise RuntimeError(
                f"checkpoint root has content but no RUN_CONTRACT.json: {checkpoint_root}: {unexpected[:20]!r}"
            )
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(contract_path, expected)
    return {"state": "CREATED", "path": str(contract_path), "sha256": _sha256_file(contract_path)}


def _verify_predecessor_run_contract(
    predecessor_root: Path, expected_successor: dict[str, Any]
) -> dict[str, Any]:
    contract_path = predecessor_root / "RUN_CONTRACT.json"
    predecessor = _read_json(contract_path)
    compatible_fields = (
        "schema_version",
        "model",
        "scope",
        "manifest_sha256",
        "source_commit",
        "world_size",
        "rank_map",
        "global_batch_sequences",
        "per_device_parallelism",
        "gradient_accumulation_steps",
        "parallelism",
        "precision",
        "attention_backend",
        "flash_block_size",
        "gate_hashes",
    )
    mismatches = [
        field for field in compatible_fields if predecessor.get(field) != expected_successor.get(field)
    ]
    if predecessor.get("stage") != "smoke10" or predecessor.get("steps") != 10:
        mismatches.append("smoke10_stage_and_steps")
    if mismatches:
        raise RuntimeError(f"smoke100 predecessor contract mismatch at {contract_path}: {mismatches!r}")
    return {"path": str(contract_path), "sha256": _sha256_file(contract_path)}


def _verify_strict_prefix_predecessor_run_contract(
    predecessor_root: Path, expected_successor: dict[str, Any]
) -> dict[str, Any]:
    contract_path = predecessor_root / "RUN_CONTRACT.json"
    predecessor = _read_json(contract_path)
    compatible_fields = (
        "schema_version",
        "model",
        "scope",
        "manifest_sha256",
        "source_commit",
        "world_size",
        "rank_map",
        "global_batch_sequences",
        "per_device_parallelism",
        "gradient_accumulation_steps",
        "parallelism",
        "precision",
        "attention_backend",
        "flash_block_size",
        "optimizer_schedule_steps",
        "official_optimizer_warmup_steps",
        "effective_optimizer_warmup_steps",
        "gate_hashes",
    )
    mismatches = [
        field for field in compatible_fields if predecessor.get(field) != expected_successor.get(field)
    ]
    if predecessor.get("stage") != "strict100" or predecessor.get("steps") != 100:
        mismatches.append("strict100_stage_and_steps")
    if mismatches:
        raise RuntimeError(
            f"strict1280 predecessor contract mismatch at {contract_path}: {mismatches!r}"
        )
    return {"path": str(contract_path), "sha256": _sha256_file(contract_path)}


def _checkpoint_progress(checkpoint_root: Path, target_step: int) -> dict[str, Any]:
    checkpoints = []
    if checkpoint_root.is_dir():
        for path in sorted(checkpoint_root.glob("step-*")):
            if not path.is_dir():
                continue
            suffix = path.name.removeprefix("step-")
            if not suffix.isdigit():
                raise RuntimeError(f"unexpected checkpoint directory name: {path}")
            step = int(suffix)
            if not (path / "metadata.json").is_file():
                raise RuntimeError(f"incomplete checkpoint directory has no metadata.json: {path}")
            checkpoints.append(_checkpoint_metadata(checkpoint_root, step))
    checkpoints.sort(key=lambda entry: entry["metadata"]["step"])
    steps = [entry["metadata"]["step"] for entry in checkpoints]
    if any(step > target_step for step in steps):
        raise RuntimeError(f"checkpoint step exceeds target {target_step}: {steps!r}")
    final = next((entry for entry in checkpoints if entry["metadata"]["step"] == target_step), None)
    return {"steps": steps, "latest_step": max(steps) if steps else None, "final": final}


def _resume_checkpoint_path(checkpoint_root: Path, progress: dict[str, Any]) -> str | None:
    latest_step = progress.get("latest_step")
    if latest_step is None:
        return None
    if not isinstance(latest_step, int) or isinstance(latest_step, bool) or latest_step < 0:
        raise RuntimeError(f"invalid latest checkpoint step: {latest_step!r}")
    path = checkpoint_root / f"step-{latest_step}"
    metadata = _checkpoint_metadata(checkpoint_root, latest_step)
    if Path(metadata["path"]).parent != path:
        raise RuntimeError(f"resolved resume checkpoint path mismatch: {path}")
    return str(path)


def _latest_nontraining_evidence(
    root: Path,
    validation: dict[str, Any],
    scope: str,
    stage: str,
) -> dict[str, Any]:
    expected_state = NON_TRAINING_SUCCESS_STATES[stage]
    scope_label = scope.upper().replace("-", "_")
    prefix = f"V100_{scope_label}_{stage.upper()}_"
    candidates: list[tuple[int, Path]] = []
    for path in (root / "provenance/training").glob(f"{prefix}*.json"):
        suffix = path.stem.removeprefix(prefix)
        if suffix.isdigit() and path.is_file() and not path.is_symlink():
            candidates.append((int(suffix), path))
    if not candidates:
        raise RuntimeError(f"missing {scope}/{stage} acceptance provenance")
    _, path = max(candidates, key=lambda item: item[0])
    record = _read_json(path)
    failures = []
    if record.get("state") != expected_state:
        failures.append(f"latest state={record.get('state')!r}, expected {expected_state!r}")
    if record.get("stage") != stage or record.get("scope") != scope:
        failures.append("stage/scope mismatch")
    if record.get("manifest_sha256") != validation["manifest_sha256"]:
        failures.append("cluster manifest SHA-256 mismatch")
    expected_world_size = len(SCOPE_GLOBAL_RANKS[scope])
    if record.get("world_size") != expected_world_size:
        failures.append(f"world_size={record.get('world_size')!r}, expected {expected_world_size}")
    probes = record.get("probes")
    if not isinstance(probes, list) or len(probes) != expected_world_size or any(
        probe.get("state") != "READY" for probe in probes if isinstance(probe, dict)
    ) or any(not isinstance(probe, dict) for probe in probes or []):
        failures.append("worker probe evidence is incomplete or not READY")
    completed_at = record.get("completed_at_utc")
    try:
        if not isinstance(completed_at, str):
            raise ValueError
        dt.datetime.fromisoformat(completed_at)
    except ValueError:
        failures.append("completed_at_utc is missing or invalid")
    if stage == "collective":
        collective = record.get("collective")
        rank_results = collective.get("rank_results") if isinstance(collective, dict) else None
        if (
            not isinstance(rank_results, list)
            or len(rank_results) != expected_world_size
            or any(not isinstance(entry, dict) or entry.get("state") != "READY" for entry in rank_results)
        ):
            failures.append("collective rank evidence is incomplete or not READY")
        bandwidth = collective.get("conservative_ring_bus_bandwidth_gbps") if isinstance(collective, dict) else None
        if not isinstance(bandwidth, (int, float)) or not math.isfinite(bandwidth) or bandwidth < 0:
            failures.append("collective conservative bus bandwidth is invalid")
        elif expected_world_size > 1 and bandwidth < MINIMUM_MULTIGPU_COLLECTIVE_BUS_GBPS:
            failures.append(
                f"collective conservative bus bandwidth={bandwidth:.3f} Gbit/s, "
                f"expected >={MINIMUM_MULTIGPU_COLLECTIVE_BUS_GBPS:.1f}"
            )
    if stage == "checkpoint_io":
        checkpoint_io = record.get("checkpoint_io")
        verify_results = checkpoint_io.get("verify_results") if isinstance(checkpoint_io, dict) else None
        cleanup = checkpoint_io.get("cleanup") if isinstance(checkpoint_io, dict) else None
        if (
            not isinstance(verify_results, list)
            or len(verify_results) != expected_world_size
            or any(not isinstance(entry, dict) or entry.get("state") != "READY" for entry in verify_results)
        ):
            failures.append("checkpoint verification evidence is incomplete or not READY")
        if not isinstance(cleanup, dict) or cleanup.get("state") != "CLEANED":
            failures.append("checkpoint probe cleanup is not CLEANED")
    if failures:
        raise RuntimeError(f"latest {scope}/{stage} evidence is not acceptable at {path}: " + "; ".join(failures))
    return {
        "kind": "nontraining_provenance",
        "scope": scope,
        "stage": stage,
        "path": str(path),
        "sha256": _sha256_file(path),
        "state": expected_state,
    }


def _completed_training_evidence(
    manifest: dict[str, Any],
    validation: dict[str, Any],
    scope: str,
    stage: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    checkpoint_root = _stage_checkpoint_root(manifest, scope, stage)
    progress = _checkpoint_progress(checkpoint_root, STAGE_STEPS[stage])
    if progress["final"] is None:
        raise RuntimeError(f"required completed training stage is missing: {scope}/{stage}")
    contract_path = checkpoint_root / "RUN_CONTRACT.json"
    contract = _read_json(contract_path)
    failures = []
    expected_fields = {
        "schema_version": 1,
        "model": "130m",
        "stage": stage,
        "scope": scope,
        "manifest_sha256": validation["manifest_sha256"],
        "source_commit": manifest["environment"]["source_commit"],
        "world_size": len(SCOPE_GLOBAL_RANKS[scope]),
        "precision": args.precision,
        "attention_backend": args.attention_backend,
        "flash_block_size": args.flash_block_size if args.attention_backend == "jax_flash" else None,
    }
    for field, expected in expected_fields.items():
        if contract.get(field) != expected:
            failures.append(f"{field}={contract.get(field)!r}, expected {expected!r}")
    if failures:
        raise RuntimeError(
            f"completed training contract is incompatible at {contract_path}: " + "; ".join(failures)
        )
    return {
        "kind": "completed_training_stage",
        "scope": scope,
        "stage": stage,
        "contract_path": str(contract_path),
        "contract_sha256": _sha256_file(contract_path),
        "checkpoint": progress["final"],
    }


def _require_private_network_evidence(
    manifest: dict[str, Any], validation: dict[str, Any], scope: str
) -> list[dict[str, Any]]:
    selected_aliases = {entry["alias"] for entry in _selected_rank_map(validation, scope)}
    targets = [
        node for node in manifest["nodes"]
        if node["alias"] in selected_aliases and node["alias"] != "zju-k39"
    ]
    if not targets:
        return []
    root = Path(manifest["storage"]["marin_root"])
    source = next(node for node in manifest["nodes"] if node["alias"] == "zju-k39")
    evidence = []
    for target in targets:
        for direction in ("forward", "reverse"):
            path = root / NETWORK_EVIDENCE_REL / f"zju-k39__{target['alias']}__{direction}.json"
            record = _read_json(path)
            failures = []
            if record.get("schema_version") != 1:
                failures.append("schema_version is not 1")
            link_state = record.get("state")
            if link_state not in ACCEPTABLE_PRIVATE_LINK_STATES:
                failures.append(f"state={link_state!r} is not a functional private-link result")
            if record.get("manifest_sha256") != validation["manifest_sha256"]:
                failures.append("cluster manifest SHA-256 mismatch")
            if record.get("source") != {"alias": "zju-k39", "private_ip": source["private_ip"]}:
                failures.append("source identity/private IP mismatch")
            if record.get("target") != {"alias": target["alias"], "private_ip": target["private_ip"]}:
                failures.append("target identity/private IP mismatch")
            if record.get("direction") != direction:
                failures.append("direction mismatch")
            if record.get("interface") != manifest["network"]["interface"]:
                failures.append("interface mismatch")
            if record.get("mtu") != manifest["network"]["mtu"]:
                failures.append("MTU mismatch")
            receiver_gbps = record.get("summary", {}).get("receiver_gbps")
            median_ms = record.get("ping", {}).get("median_ms")
            if (
                not isinstance(receiver_gbps, (int, float))
                or not math.isfinite(receiver_gbps)
                or receiver_gbps < MINIMUM_PRIVATE_LINK_GBPS
            ):
                failures.append(
                    f"receiver throughput={receiver_gbps!r} Gbit/s, "
                    f"expected >={MINIMUM_PRIVATE_LINK_GBPS:.1f}"
                )
            if not isinstance(median_ms, (int, float)) or not math.isfinite(median_ms) or median_ms > 2:
                failures.append(f"median RTT={median_ms!r} ms, expected <=2")
            completed_at = record.get("completed_at_utc")
            try:
                if not isinstance(completed_at, str):
                    raise ValueError
                dt.datetime.fromisoformat(completed_at)
            except ValueError:
                failures.append("completed_at_utc is missing or invalid")
            if failures:
                raise RuntimeError(f"private network gate failed at {path}: " + "; ".join(failures))
            evidence.append(
                {
                    "kind": "private_network",
                    "source": "zju-k39",
                    "target": target["alias"],
                    "direction": direction,
                    "path": str(path),
                    "sha256": _sha256_file(path),
                    "receiver_gbps": receiver_gbps,
                    "median_ms": median_ms,
                    "qualification": (
                        "efficient"
                        if link_state == "READY_FOR_EFFICIENT_32GPU_CANDIDATE"
                        else "functional_scaling_limited"
                    ),
                }
            )
    return evidence


def _require_stage_dependencies(
    manifest: dict[str, Any],
    validation: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    root = Path(manifest["storage"]["marin_root"])
    evidence: list[dict[str, Any]] = []
    if args.stage != "preflight":
        evidence.extend(_require_private_network_evidence(manifest, validation, args.scope))
    nontraining_requirements: list[tuple[str, str]] = []
    if args.stage == "collective":
        nontraining_requirements = [(args.scope, "preflight")]
    elif args.stage == "checkpoint_io":
        nontraining_requirements = [(args.scope, "preflight"), (args.scope, "collective")]
    elif args.stage not in {"preflight"}:
        nontraining_requirements = [(args.scope, "preflight"), (args.scope, "collective")]
        if args.scope in {"k39-k42-2gpu", "k39-k42-16gpu", "all-32gpu"}:
            nontraining_requirements.append((args.scope, "checkpoint_io"))
    for scope, stage in nontraining_requirements:
        evidence.append(_latest_nontraining_evidence(root, validation, scope, stage))

    predecessor_by_scope = {
        "k39-8gpu": ("k39-1gpu", "smoke10"),
        "k39-k42-2gpu": ("k39-8gpu", "smoke10"),
        "k39-k42-16gpu": ("k39-k42-2gpu", "smoke10"),
        "all-32gpu": ("k39-k42-16gpu", "smoke100"),
    }
    if args.stage == "smoke10" and args.scope in predecessor_by_scope:
        scope, stage = predecessor_by_scope[args.scope]
        evidence.append(_completed_training_evidence(manifest, validation, scope, stage, args))
    if args.stage == "smoke100":
        evidence.append(_completed_training_evidence(manifest, validation, args.scope, "smoke10", args))
    if args.stage == "full":
        required_training = (
            ("k39-1gpu", "smoke10"),
            ("k39-8gpu", "smoke10"),
            ("k39-k42-2gpu", "smoke10"),
            ("k39-k42-16gpu", "smoke10"),
            ("k39-k42-16gpu", "smoke100"),
            ("all-32gpu", "smoke10"),
            ("all-32gpu", "smoke100"),
        )
        evidence.extend(
            _completed_training_evidence(manifest, validation, scope, stage, args)
            for scope, stage in required_training
        )
    return evidence


def _require_training_gates(root: Path) -> dict[str, Any]:
    failures: list[str] = []
    authorization = _read_json(root / AUTHORIZATION_REL)
    contract = _read_json(root / CONTRACT_REL)
    tokenization = _read_json(root / TOKENIZATION_REL)
    data_gate = _read_json(root / DATA_GATE_REL)
    runtime_contract = _read_json(root / RUNTIME_CONTRACT_REL)

    allocation = authorization.get("scope", {}).get("node_gpu_allocation")
    if authorization.get("training_authorized") is not True:
        failures.append("32-GPU training authorization is absent")
    if authorization.get("scope", {}).get("models") != ["130m"]:
        failures.append("authorization model scope is not exactly ['130m']")
    if authorization.get("scope", {}).get("gpu_count") != EXPECTED_WORLD_SIZE:
        failures.append("authorization GPU count is not 32")
    if allocation != EXPECTED_SLOTS:
        failures.append(f"authorization node allocation mismatch: {allocation!r}")
    if authorization.get("model_evaluation_authorized") is not False:
        failures.append("this launcher requires model evaluation to remain disabled")
    model_contract = contract.get("models", {}).get("130m", {})
    if model_contract.get("global_batch_sequences") != 128:
        failures.append("official 130m global batch is not 128")
    if model_contract.get("total_steps") != 5120:
        failures.append("official 130m total steps is not 5120")
    if runtime_contract.get("strict_contract_ok") is not True:
        failures.append(f"runtime contract={runtime_contract.get('state', 'MISSING')}")
    if runtime_contract.get("launcher_import_audit", {}).get("ok") is not True:
        failures.append("runtime launcher import audit is not READY")
    if tokenization.get("state") != "READY" or tokenization.get("failures"):
        failures.append(f"native tokenization state={tokenization.get('state', 'MISSING')}")
    components = tokenization.get("components", {})
    if set(components) != set(COMPONENT_CACHE_SUFFIXES):
        failures.append(f"native tokenization component set mismatch: {sorted(components)}")
    for name in COMPONENT_CACHE_SUFFIXES:
        if components.get(name, {}).get("token_count_ready") is not True:
            failures.append(f"token count gate not READY: {name}")
    if (
        data_gate.get("strict_training_allowed") is not True
        or data_gate.get("official_subset_training_allowed") is not True
        or data_gate.get("native_tokenized_artifacts_ready") is not True
        or data_gate.get("blocking_components")
    ):
        failures.append(f"training data gate={data_gate.get('gate', 'MISSING')}")
    if failures:
        raise RuntimeError("training gates failed: " + "; ".join(failures))
    return {
        "authorization_sha256": _sha256_file(root / AUTHORIZATION_REL),
        "contract_sha256": _sha256_file(root / CONTRACT_REL),
        "tokenization_sha256": _sha256_file(root / TOKENIZATION_REL),
        "data_gate_sha256": _sha256_file(root / DATA_GATE_REL),
        "runtime_contract_sha256": _sha256_file(root / RUNTIME_CONTRACT_REL),
    }


def _resolve_attention_gate(
    root: Path,
    environment: dict[str, Any],
    requested_backend: str,
    requested_block_size: int,
) -> tuple[str, int | None, dict[str, Any]]:
    path = root / ATTENTION_GATE_REL
    record = _read_json(path)
    failures: list[str] = []
    expected_shape = {"batch": 1, "sequence": 4096, "heads": 8, "head_dimension": 64}
    if record.get("schema_version") != 1 or record.get("state") != "READY":
        failures.append("attention benchmark is not schema_version=1 and READY")
    if record.get("alias") != "zju-k39":
        failures.append("attention benchmark is not bound to zju-k39")
    if record.get("shape") != expected_shape or record.get("training_mode") is not True:
        failures.append("attention benchmark shape/training-mode contract mismatch")
    if record.get("dtype") != "float16" or record.get("operation") != "causal attention forward+backward":
        failures.append("attention benchmark precision/operation contract mismatch")
    if record.get("source_commit") != environment["source_commit"]:
        failures.append("attention benchmark source commit mismatch")
    if record.get("python") != environment["python_version"]:
        failures.append("attention benchmark Python version mismatch")
    if record.get("jax") != environment["packages"]["jax"]:
        failures.append("attention benchmark JAX version mismatch")
    if record.get("runtime_tree_manifest_sha256") != environment["runtime_tree_manifest_sha256"]:
        failures.append("attention benchmark runtime manifest mismatch")
    gpu = record.get("gpu", {})
    if not isinstance(gpu, dict) or "Tesla V100" not in str(gpu.get("name", "")):
        failures.append("attention benchmark GPU is not a Tesla V100")
    if gpu.get("compute_capability") != "7.0":
        failures.append("attention benchmark compute capability is not 7.0")
    if gpu.get("driver") != environment["nvidia_driver_version"]:
        failures.append("attention benchmark NVIDIA driver version mismatch")
    results = record.get("results")
    required_candidates = {"vanilla", "jax_flash_256", "jax_flash_512", "jax_flash_1024"}
    if not isinstance(results, dict) or set(results) != required_candidates:
        failures.append("attention benchmark candidate set mismatch")
        results = {}
    derived_acceptable: list[str] = []
    if results:
        reference_loss = results.get("vanilla", {}).get("loss")
        if not isinstance(reference_loss, (int, float)) or not math.isfinite(reference_loss):
            failures.append("attention benchmark vanilla reference loss is invalid")
        for candidate in sorted(required_candidates):
            metrics = results.get(candidate)
            if not isinstance(metrics, dict):
                failures.append(f"attention benchmark metrics are invalid: {candidate}")
                continue
            median = metrics.get("median_seconds")
            finite = metrics.get("finite_loss_and_gradients") is True
            difference = metrics.get("loss_abs_difference_from_vanilla")
            if not isinstance(median, (int, float)) or not math.isfinite(median) or median <= 0:
                failures.append(f"attention benchmark median is invalid: {candidate}")
                continue
            if not isinstance(difference, (int, float)) or not math.isfinite(difference) or difference < 0:
                failures.append(f"attention benchmark numerical difference is invalid: {candidate}")
                continue
            numerically_acceptable = candidate == "vanilla" or (
                isinstance(reference_loss, (int, float))
                and math.isfinite(reference_loss)
                and difference <= max(1e-4, abs(reference_loss) * 5e-3)
            )
            if finite and numerically_acceptable:
                derived_acceptable.append(candidate)
    acceptable = record.get("acceptable_backends")
    if not isinstance(acceptable, list) or not acceptable or any(
        candidate not in required_candidates for candidate in acceptable
    ):
        failures.append("attention benchmark acceptable backend list is invalid")
        acceptable = []
    if set(acceptable) != set(derived_acceptable):
        failures.append("attention benchmark acceptable backend list does not match measured results")
    selected = record.get("selected_backend")
    if selected not in acceptable:
        failures.append("attention benchmark selected backend is not acceptable")
    elif derived_acceptable:
        measured_fastest = min(derived_acceptable, key=lambda candidate: results[candidate]["median_seconds"])
        if selected != measured_fastest:
            failures.append("attention benchmark selected backend is not the measured fastest candidate")
    if requested_backend == "auto":
        chosen = selected
    elif requested_backend == "jax_flash":
        chosen = f"jax_flash_{requested_block_size}"
    else:
        chosen = "vanilla"
    if chosen not in acceptable:
        failures.append(f"requested attention backend {chosen!r} did not pass the benchmark")
    if failures:
        raise RuntimeError("attention gate failed: " + "; ".join(failures))
    assert isinstance(chosen, str)
    if chosen == "vanilla":
        backend, block_size = "vanilla", None
    else:
        backend, block = chosen.rsplit("_", 1)
        block_size = int(block)
    return backend, block_size, {
        "attention_benchmark_sha256": _sha256_file(path),
        "attention_selected_backend": selected,
        "attention_effective_backend": chosen,
    }


def _require_head_training_paths(manifest: dict[str, Any]) -> dict[str, Any]:
    """Reject stale JSON gates before reserving any Ray resources."""
    failures: list[str] = []
    storage = manifest["storage"]
    root = Path(storage["marin_root"])
    tokenized_root = Path(storage["tokenized_root"])
    tokenized_manifest_path = Path(storage["tokenized_manifest"])
    replica_status_path = Path(storage["tokenized_replica_status"])
    checkpoint_root = Path(storage["checkpoint_root"])
    coordinator_alias = manifest["coordinator"]["alias"]
    coordinator = next(node for node in manifest["nodes"] if node["alias"] == coordinator_alias)
    hostname = socket.gethostname()

    if hostname != coordinator["hostname"]:
        failures.append(f"launcher hostname={hostname!r}, expected Ray head {coordinator['hostname']!r}")
    required_directories = {
        "tokenizer": root / TOKENIZER_REL,
        "tokenized_root": tokenized_root,
        **{f"cache:{name}": tokenized_root / suffix for name, suffix in COMPONENT_CACHE_SUFFIXES.items()},
        "checkpoint_root": checkpoint_root,
    }
    for label, path in required_directories.items():
        if not path.is_dir():
            failures.append(f"required directory missing before Ray allocation: {label}={path}")
    if checkpoint_root.is_dir() and not os.access(checkpoint_root, os.W_OK):
        failures.append(f"checkpoint root is not writable before Ray allocation: {checkpoint_root}")
    for label, path in (
        ("tokenized_manifest", tokenized_manifest_path),
        ("tokenized_replica_status", replica_status_path),
    ):
        if not path.is_file():
            failures.append(f"required file missing before Ray allocation: {label}={path}")

    manifest_sha = None
    cache_manifest: dict[str, Any] = {}
    replica_status: dict[str, Any] = {}
    if tokenized_manifest_path.is_file():
        try:
            cache_manifest = _read_json(tokenized_manifest_path)
            manifest_sha = _sha256_file(tokenized_manifest_path)
        except (OSError, RuntimeError) as error:
            failures.append(f"cannot validate tokenized manifest: {error}")
        else:
            if cache_manifest.get("schema_version") != 1 or cache_manifest.get("state") != "READY":
                failures.append("tokenized manifest is not schema_version=1 and READY")
            if cache_manifest.get("failures"):
                failures.append("tokenized manifest contains failures")
            if cache_manifest.get("components") != list(COMPONENT_CACHE_SUFFIXES.values()):
                failures.append("tokenized manifest component contract mismatch")
            if not isinstance(cache_manifest.get("file_count"), int) or cache_manifest["file_count"] <= 0:
                failures.append("tokenized manifest has no positive file_count")
            if not isinstance(cache_manifest.get("total_bytes"), int) or cache_manifest["total_bytes"] <= 0:
                failures.append("tokenized manifest has no positive total_bytes")
    if replica_status_path.is_file():
        try:
            replica_status = _read_json(replica_status_path)
        except RuntimeError as error:
            failures.append(f"cannot validate tokenized replica status: {error}")
        else:
            if replica_status.get("state") != "READY" or replica_status.get("failures"):
                failures.append("head tokenized replica status is not READY")
            if replica_status.get("alias") != coordinator_alias:
                failures.append(
                    f"head replica alias={replica_status.get('alias')!r}, expected {coordinator_alias!r}"
                )
            if replica_status.get("hostname") != hostname:
                failures.append(
                    f"head replica hostname={replica_status.get('hostname')!r}, expected {hostname!r}"
                )
            if replica_status.get("root") != str(tokenized_root.resolve()):
                failures.append("head replica tokenized root mismatch")
            if manifest_sha is not None and replica_status.get("manifest_sha256") != manifest_sha:
                failures.append("head replica manifest SHA-256 mismatch")
            for field in ("file_count", "total_bytes"):
                if cache_manifest and replica_status.get(field) != cache_manifest.get(field):
                    failures.append(f"head replica {field} does not match tokenized manifest")

    if failures:
        raise RuntimeError("head training path gates failed: " + "; ".join(failures))
    assert manifest_sha is not None
    return {
        "tokenized_manifest_sha256": manifest_sha,
        "tokenized_replica_status_sha256": _sha256_file(replica_status_path),
        "tokenized_file_count": replica_status["file_count"],
        "tokenized_total_bytes": replica_status["total_bytes"],
    }


def _require_runtime_tree(root: Path, environment: dict[str, Any]) -> dict[str, Any]:
    """Verify the immutable runtime payload before reserving training actors."""
    runtime_root = root / RUNTIME_SOURCE_REL
    manifest_path = Path(environment["runtime_tree_manifest"])
    failures: list[str] = []
    manifest_sha256 = None
    try:
        manifest_sha256 = _sha256_file(manifest_path)
    except OSError as error:
        failures.append(f"cannot hash runtime tree manifest: {error}")
    else:
        if manifest_sha256 != environment["runtime_tree_manifest_sha256"]:
            failures.append(
                f"runtime tree manifest sha256={manifest_sha256}, "
                f"expected {environment['runtime_tree_manifest_sha256']}"
            )
    result = verify_runtime_tree(runtime_root, manifest_path)
    if result.get("state") != "READY" or result.get("failures"):
        failures.extend(str(failure) for failure in result.get("failures", []))
    if result.get("pinned_commit") != environment["source_commit"]:
        failures.append(
            f"runtime PINNED_COMMIT={result.get('pinned_commit')!r}, expected {environment['source_commit']}"
        )
    if result.get("tree_sha256") != environment["runtime_tree_sha256"]:
        failures.append(
            f"runtime tree sha256={result.get('tree_sha256')!r}, expected {environment['runtime_tree_sha256']}"
        )
    if failures:
        raise RuntimeError("runtime tree gate failed: " + "; ".join(failures))
    assert manifest_sha256 is not None
    return {
        "runtime_tree_manifest_sha256": manifest_sha256,
        "runtime_tree_sha256": result["tree_sha256"],
        "runtime_tree_file_count": result["file_count"],
        "runtime_tree_total_bytes": result["total_bytes"],
    }


def _interface_ipv4(interface: str) -> tuple[str | None, int | None, str | None]:
    try:
        completed = subprocess.run(
            ["ip", "-j", "address", "show", "dev", interface],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        records = json.loads(completed.stdout)
        if len(records) != 1:
            return None, None, f"expected one interface record for {interface}, got {len(records)}"
        ipv4 = [entry["local"] for entry in records[0].get("addr_info", []) if entry.get("family") == "inet"]
        return (ipv4[0] if len(ipv4) == 1 else None), records[0].get("mtu"), (
            None if len(ipv4) == 1 else f"expected one IPv4 address on {interface}, got {ipv4!r}"
        )
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError) as error:
        return None, None, str(error)


def _query_visible_gpu(selector: str) -> tuple[dict[str, Any] | None, str | None]:
    fields = "name,uuid,driver_version,memory.total,compute_cap"
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                selector,
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        rows = [row.strip() for row in completed.stdout.splitlines() if row.strip()]
        if len(rows) != 1:
            return None, f"nvidia-smi returned {len(rows)} rows for selector {selector!r}"
        values = [value.strip() for value in rows[0].split(",")]
        if len(values) != 5:
            return None, f"unexpected nvidia-smi row: {rows[0]!r}"
        return {
            "name": values[0],
            "uuid": values[1],
            "driver_version": values[2],
            "memory_mib": int(values[3]),
            "compute_capability": values[4],
        }, None
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return None, str(error)


def _probe_worker(
    rank_spec: dict[str, Any], manifest: dict[str, Any], *, require_training_paths: bool
) -> dict[str, Any]:
    failures: list[str] = []
    environment = manifest["environment"]
    storage = manifest["storage"]
    root = Path(storage["marin_root"])
    source = root / RUNTIME_SOURCE_REL
    tokenized_manifest_sha256 = None
    tokenized_replica_status_sha256 = None
    tokenized_file_count = None
    tokenized_total_bytes = None
    tokenized_replica_live_verified = None
    runtime_manifest_sha256 = None
    runtime_tree_sha256 = None
    runtime_tree_verified = None
    runtime_pinned_commit = None

    hostname = socket.gethostname()
    if hostname != rank_spec["hostname"]:
        failures.append(f"hostname={hostname!r}, expected {rank_spec['hostname']!r}")
    private_ip, mtu, network_error = _interface_ipv4(manifest["network"]["interface"])
    if network_error:
        failures.append(f"interface probe failed: {network_error}")
    if private_ip != rank_spec["private_ip"]:
        failures.append(f"private_ip={private_ip!r}, expected {rank_spec['private_ip']!r}")
    if mtu != manifest["network"]["mtu"]:
        failures.append(f"mtu={mtu!r}, expected {manifest['network']['mtu']!r}")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_ids = [item.strip() for item in visible.split(",") if item.strip()]
    if len(visible_ids) != 1:
        failures.append(f"CUDA_VISIBLE_DEVICES must expose exactly one GPU, got {visible!r}")
        gpu, gpu_error = None, "no unique visible GPU selector"
    else:
        gpu, gpu_error = _query_visible_gpu(visible_ids[0])
    if gpu_error:
        failures.append(f"GPU probe failed: {gpu_error}")
    if gpu is not None:
        if environment["gpu_name_contains"].lower() not in gpu["name"].lower():
            failures.append(f"GPU name={gpu['name']!r}, expected to contain {environment['gpu_name_contains']!r}")
        if gpu["compute_capability"] != environment["compute_capability"]:
            failures.append(
                f"GPU compute capability={gpu['compute_capability']}, expected {environment['compute_capability']}"
            )
        if gpu["memory_mib"] < environment["minimum_gpu_memory_mib"]:
            failures.append(
                f"GPU memory={gpu['memory_mib']} MiB, expected >= {environment['minimum_gpu_memory_mib']} MiB"
            )
        try:
            driver_major = int(gpu["driver_version"].split(".", 1)[0])
        except ValueError:
            driver_major = -1
        if driver_major < environment["minimum_nvidia_driver_major"]:
            failures.append(
                f"NVIDIA driver={gpu['driver_version']}, expected major >= {environment['minimum_nvidia_driver_major']}"
            )
        if gpu["driver_version"] != environment["nvidia_driver_version"]:
            failures.append(
                f"NVIDIA driver={gpu['driver_version']}, expected exact {environment['nvidia_driver_version']}"
            )

    if platform.python_version() != environment["python_version"]:
        failures.append(f"Python={platform.python_version()}, expected {environment['python_version']}")
    package_versions: dict[str, str | None] = {}
    for package, expected in environment["packages"].items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        package_versions[package] = actual
        if actual != expected:
            failures.append(f"package {package}={actual!r}, expected {expected!r}")

    for path, expected, label in (
        (source / "uv.lock", environment["uv_lock_sha256"], "uv.lock"),
        (source / "pyproject.toml", environment["pyproject_sha256"], "pyproject.toml"),
    ):
        try:
            actual = _sha256_file(path)
        except OSError as error:
            failures.append(f"cannot hash {label}: {error}")
        else:
            if actual != expected:
                failures.append(f"{label} sha256={actual}, expected {expected}")

    runtime_manifest_path = Path(environment["runtime_tree_manifest"])
    try:
        runtime_manifest_sha256 = _sha256_file(runtime_manifest_path)
    except OSError as error:
        failures.append(f"cannot hash runtime tree manifest: {error}")
    else:
        if runtime_manifest_sha256 != environment["runtime_tree_manifest_sha256"]:
            failures.append(
                f"runtime tree manifest sha256={runtime_manifest_sha256}, "
                f"expected {environment['runtime_tree_manifest_sha256']}"
            )
    try:
        runtime_pinned_commit = (source / "PINNED_COMMIT").read_text().strip()
    except OSError as error:
        failures.append(f"cannot read runtime PINNED_COMMIT: {error}")
    else:
        if runtime_pinned_commit != environment["source_commit"]:
            failures.append(
                f"runtime PINNED_COMMIT={runtime_pinned_commit!r}, expected {environment['source_commit']}"
            )
    if rank_spec["local_slot"] == 0:
        runtime_tree_verified = False
        runtime_result = verify_runtime_tree(source, runtime_manifest_path)
        runtime_tree_sha256 = runtime_result.get("tree_sha256")
        if runtime_result.get("state") != "READY" or runtime_result.get("failures"):
            failures.extend(
                f"runtime tree: {failure}" for failure in runtime_result.get("failures", [])
            )
        elif runtime_tree_sha256 != environment["runtime_tree_sha256"]:
            failures.append(
                f"runtime tree sha256={runtime_tree_sha256!r}, expected {environment['runtime_tree_sha256']}"
            )
        else:
            runtime_tree_verified = True

    path_status: dict[str, bool] = {}
    core_paths = (
        ("marin_root", root),
        ("runtime_source", source),
    )
    for label, path in core_paths:
        path_status[label] = path.is_dir()
        if not path_status[label]:
            failures.append(f"required directory missing: {label}={path}")
    if require_training_paths:
        training_paths = (
            ("tokenized_root", Path(storage["tokenized_root"])),
            ("tokenizer", root / TOKENIZER_REL),
        )
        for label, path in training_paths:
            path_status[label] = path.is_dir()
            if not path_status[label]:
                failures.append(f"required directory missing: {label}={path}")
        for name, suffix in COMPONENT_CACHE_SUFFIXES.items():
            path = Path(storage["tokenized_root"]) / suffix
            path_status[f"cache:{name}"] = path.is_dir()
            if not path_status[f"cache:{name}"]:
                failures.append(f"tokenized cache missing: {path}")
        tokenized_manifest = Path(storage["tokenized_manifest"])
        replica_status_path = Path(storage["tokenized_replica_status"])
        path_status["tokenized_manifest"] = tokenized_manifest.is_file()
        path_status["tokenized_replica_status"] = replica_status_path.is_file()
        if not tokenized_manifest.is_file():
            failures.append(f"tokenized cache manifest missing: {tokenized_manifest}")
        if not replica_status_path.is_file():
            failures.append(f"tokenized replica status missing: {replica_status_path}")
        if tokenized_manifest.is_file() and replica_status_path.is_file():
            try:
                cache_manifest = _read_json(tokenized_manifest)
                replica_status = _read_json(replica_status_path)
                expected_manifest_sha = _sha256_file(tokenized_manifest)
                replica_status_sha = _sha256_file(replica_status_path)
            except (OSError, RuntimeError) as error:
                failures.append(f"cannot validate tokenized replica status: {error}")
            else:
                tokenized_manifest_sha256 = expected_manifest_sha
                tokenized_replica_status_sha256 = replica_status_sha
                tokenized_file_count = replica_status.get("file_count")
                tokenized_total_bytes = replica_status.get("total_bytes")
                if cache_manifest.get("schema_version") != 1 or cache_manifest.get("state") != "READY":
                    failures.append("tokenized manifest is not schema_version=1 and READY")
                if cache_manifest.get("failures"):
                    failures.append("tokenized manifest contains failures")
                if cache_manifest.get("components") != list(COMPONENT_CACHE_SUFFIXES.values()):
                    failures.append("tokenized manifest component contract mismatch")
                for field in ("file_count", "total_bytes"):
                    if not isinstance(cache_manifest.get(field), int) or cache_manifest[field] <= 0:
                        failures.append(f"tokenized manifest has no positive {field}")
                if replica_status.get("state") != "READY" or replica_status.get("failures"):
                    failures.append(f"tokenized replica status is not READY: {replica_status_path}")
                if replica_status.get("alias") != rank_spec["alias"]:
                    failures.append(
                        f"tokenized replica status alias={replica_status.get('alias')!r}, "
                        f"expected {rank_spec['alias']!r}"
                    )
                if replica_status.get("hostname") != hostname:
                    failures.append(
                        f"tokenized replica status hostname={replica_status.get('hostname')!r}, expected {hostname!r}"
                    )
                if replica_status.get("root") != str(Path(storage["tokenized_root"]).resolve()):
                    failures.append("tokenized replica status root mismatch")
                if replica_status.get("manifest_sha256") != expected_manifest_sha:
                    failures.append("tokenized replica status manifest SHA-256 mismatch")
                for field in ("file_count", "total_bytes"):
                    if replica_status.get(field) != cache_manifest.get(field):
                        failures.append(f"tokenized replica {field} does not match manifest")
        if rank_spec["local_slot"] == 0:
            tokenized_replica_live_verified = False
            live_result = verify_tokenized_replica(Path(storage["tokenized_root"]), tokenized_manifest)
            if live_result.get("state") != "READY" or live_result.get("failures"):
                failures.extend(
                    f"live tokenized replica: {failure}"
                    for failure in live_result.get("failures", [])
                )
            elif tokenized_manifest_sha256 is not None and (
                live_result.get("manifest_sha256") != tokenized_manifest_sha256
                or live_result.get("file_count") != tokenized_file_count
                or live_result.get("total_bytes") != tokenized_total_bytes
            ):
                failures.append("live tokenized replica counts/hash do not match recorded READY status")
            else:
                tokenized_replica_live_verified = True
        checkpoint_parent = Path(storage["checkpoint_root"]).parent
        path_status["checkpoint_parent"] = checkpoint_parent.is_dir()
        path_status["checkpoint_parent_writable"] = os.access(checkpoint_parent, os.W_OK)
        if not path_status["checkpoint_parent"]:
            failures.append(f"shared checkpoint parent missing: {checkpoint_parent}")
        elif not path_status["checkpoint_parent_writable"]:
            failures.append(f"shared checkpoint parent is not writable: {checkpoint_parent}")

    return {
        "state": "READY" if not failures else "ERROR",
        "rank": rank_spec["rank"],
        "global_rank": rank_spec["global_rank"],
        "local_slot": rank_spec["local_slot"],
        "alias": rank_spec["alias"],
        "hostname": hostname,
        "private_ip": private_ip,
        "mtu": mtu,
        "cuda_visible_devices": visible,
        "gpu": gpu,
        "python_version": platform.python_version(),
        "package_versions": package_versions,
        "path_status": path_status,
        "training_paths_required": require_training_paths,
        "tokenized_manifest_sha256": tokenized_manifest_sha256,
        "tokenized_replica_status_sha256": tokenized_replica_status_sha256,
        "tokenized_file_count": tokenized_file_count,
        "tokenized_total_bytes": tokenized_total_bytes,
        "tokenized_replica_live_verified": tokenized_replica_live_verified,
        "runtime_tree_manifest_sha256": runtime_manifest_sha256,
        "runtime_tree_sha256": runtime_tree_sha256,
        "runtime_tree_verified": runtime_tree_verified,
        "runtime_pinned_commit": runtime_pinned_commit,
        "failures": failures,
    }


def _run_collective_worker(rank_spec: dict[str, Any], run_options: dict[str, Any]) -> dict[str, Any]:
    """Initialize JAX exactly once and benchmark a global psum/all-reduce."""
    import functools

    import jax
    import jax.numpy as jnp
    from jax import lax
    from levanter.distributed import DistributedConfig

    distributed = DistributedConfig(
        coordinator_address=run_options["coordinator_address"],
        num_processes=run_options["world_size"],
        process_id=rank_spec["rank"],
        local_device_ids=[0],
    )
    distributed.initialize()
    try:
        if jax.process_count() != run_options["world_size"] or jax.local_device_count() != 1:
            raise RuntimeError(
                f"unexpected JAX topology: processes={jax.process_count()} local_devices={jax.local_device_count()}"
            )
        element_count = run_options["collective_mib"] * 1024 * 1024 // 4
        values = jnp.ones((jax.local_device_count(), element_count), dtype=jnp.float32)

        @functools.partial(jax.pmap, axis_name="ranks")
        def global_sum(value):
            return lax.psum(value, "ranks")

        for _ in range(run_options["collective_warmup"]):
            global_sum(values).block_until_ready()
        timings = []
        result = None
        for _ in range(run_options["collective_iterations"]):
            started = time.perf_counter()
            result = global_sum(values)
            result.block_until_ready()
            timings.append(time.perf_counter() - started)
        assert result is not None
        observed = float(result[0, 0])
        # One final collective keeps ranks aligned before coordinator shutdown.
        global_sum(values).block_until_ready()
        median_seconds = sorted(timings)[len(timings) // 2]
        payload_bytes = element_count * 4
        algorithm_gbps = payload_bytes * 8 / median_seconds / 1e9
        bus_gbps = algorithm_gbps * (2 * (run_options["world_size"] - 1) / run_options["world_size"])
        failures = []
        if observed != float(run_options["world_size"]):
            failures.append(f"psum result={observed}, expected {run_options['world_size']}")
        return {
            "state": "READY" if not failures else "ERROR",
            "rank": rank_spec["rank"],
            "global_rank": rank_spec["global_rank"],
            "alias": rank_spec["alias"],
            "jax_process_index": jax.process_index(),
            "jax_process_count": jax.process_count(),
            "jax_local_device_count": jax.local_device_count(),
            "payload_mib": run_options["collective_mib"],
            "observed_sum": observed,
            "timings_seconds": timings,
            "median_seconds": median_seconds,
            "algorithm_bandwidth_gbps": algorithm_gbps,
            "ring_bus_bandwidth_gbps": bus_gbps,
            "failures": failures,
        }
    finally:
        jax.distributed.shutdown()


def _checkpoint_probe_directory(manifest: dict[str, Any], probe_id: str) -> Path:
    if not probe_id.startswith("v100-32gpu-") or not all(
        character.isalnum() or character == "-" for character in probe_id
    ):
        raise ValueError(f"invalid checkpoint probe ID: {probe_id!r}")
    return Path(manifest["storage"]["checkpoint_root"]) / f".marin-shared-probe-{probe_id}"


def _checkpoint_write_probe(
    rank_spec: dict[str, Any], manifest: dict[str, Any], probe_id: str, payload_mib: int
) -> dict[str, Any]:
    root = Path(manifest["storage"]["checkpoint_root"])
    if not root.is_dir() or not os.access(root, os.W_OK):
        raise RuntimeError(f"checkpoint root must already exist and be writable: {root}")
    directory = _checkpoint_probe_directory(manifest, probe_id)
    directory.mkdir(mode=0o700, parents=False, exist_ok=True)
    payload_size = payload_mib * 1024 * 1024
    seed = hashlib.sha256(f"{probe_id}:{rank_spec['rank']}".encode()).digest()
    payload = (seed * (payload_size // len(seed) + 1))[:payload_size]
    partial = directory / f"rank-{rank_spec['rank']:02d}.partial"
    ready = directory / f"rank-{rank_spec['rank']:02d}.ready"
    started = time.perf_counter()
    with partial.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, ready)
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    elapsed = time.perf_counter() - started
    try:
        mount = subprocess.run(
            ["findmnt", "-T", str(root), "-n", "-o", "FSTYPE,SOURCE,TARGET,OPTIONS"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        mount = f"UNAVAILABLE: {error}"
    return {
        "state": "WRITE_READY",
        "rank": rank_spec["rank"],
        "global_rank": rank_spec["global_rank"],
        "alias": rank_spec["alias"],
        "path": str(ready),
        "bytes": payload_size,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "write_fsync_seconds": elapsed,
        "write_mib_per_second": payload_mib / elapsed,
        "mount": mount,
    }


def _checkpoint_verify_probe(
    rank_spec: dict[str, Any],
    manifest: dict[str, Any],
    probe_id: str,
    expected_hashes: dict[str, str],
    world_size: int,
) -> dict[str, Any]:
    directory = _checkpoint_probe_directory(manifest, probe_id)
    failures = []
    started = time.perf_counter()
    total_bytes = 0
    for rank in range(world_size):
        path = directory / f"rank-{rank:02d}.ready"
        if not path.is_file():
            failures.append(f"missing {path.name}")
            continue
        try:
            digest = _sha256_file(path)
            total_bytes += path.stat().st_size
        except OSError as error:
            failures.append(f"cannot read {path.name}: {error}")
            continue
        if digest != expected_hashes[str(rank)]:
            failures.append(f"SHA-256 mismatch for {path.name}")
    partials = sorted(path.name for path in directory.glob("*.partial")) if directory.is_dir() else []
    if partials:
        failures.append(f"partial files remained after atomic rename: {partials}")
    elapsed = time.perf_counter() - started
    return {
        "state": "READY" if not failures else "ERROR",
        "rank": rank_spec["rank"],
        "global_rank": rank_spec["global_rank"],
        "alias": rank_spec["alias"],
        "files_verified": world_size - sum(failure.startswith("missing ") for failure in failures),
        "bytes_read": total_bytes,
        "read_seconds": elapsed,
        "aggregate_read_mib_per_second": (total_bytes / 1024 / 1024 / elapsed) if elapsed else None,
        "failures": failures,
    }


def _checkpoint_cleanup_probe(manifest: dict[str, Any], probe_id: str) -> dict[str, Any]:
    root = Path(manifest["storage"]["checkpoint_root"]).resolve()
    directory = _checkpoint_probe_directory(manifest, probe_id).resolve()
    if directory.parent != root or not directory.name.startswith(".marin-shared-probe-v100-32gpu-"):
        raise RuntimeError(f"refusing unsafe checkpoint probe cleanup: {directory}")
    existed = directory.is_dir()
    if existed:
        shutil.rmtree(directory)
    return {"state": "CLEANED", "path": str(directory), "existed": existed}


def _configure_worker_environment(rank_spec: dict[str, Any], manifest: dict[str, Any]) -> None:
    for key in PROXY_VARIABLES:
        os.environ.pop(key, None)
    private_ips = [node["private_ip"] for node in manifest["nodes"]]
    os.environ["NO_PROXY"] = ",".join(["127.0.0.1", "localhost", *private_ips])
    os.environ["no_proxy"] = os.environ["NO_PROXY"]
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Every training input is pinned locally.  Make accidental model/tokenizer
    # downloads a hard failure instead of letting workers depend on WAN access.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    # Levanter keeps input batches on a CPU SingleDeviceSharding before
    # transferring them to the training mesh.  CUDA remains the first/default
    # backend, but the CPU backend must also be initialized.
    os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    # JAX 0.5.2 otherwise caps its BFC pool at 75% of a V100. The 300M
    # executable has a late 6.93 GiB temporary-buffer peak, so the default
    # pool can report RESOURCE_EXHAUSTED while physical GPU memory remains.
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = JAX_GPU_MEMORY_FRACTION
    # A compiled executable embeds its distributed device assignment.  Sharing
    # one persistent-cache directory between the eight one-GPU processes on a
    # node lets one rank read another rank's executable, which JAX rejects with
    # "does not have any local devices" and can leave the distributed compile
    # waiting indefinitely.  Keep the cache stable across retries, but isolate
    # entries by global rank.
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(
        Path(manifest["storage"]["marin_root"])
        / "compilation-cache/v100-jax-0.5.2"
        / f"global-rank-{rank_spec['global_rank']:02d}"
    )
    os.environ["NCCL_SOCKET_IFNAME"] = manifest["network"]["interface"]
    os.environ["NCCL_IB_DISABLE"] = "1" if manifest["network"]["disable_ib"] else "0"
    os.environ["NCCL_DEBUG"] = "INFO"
    os.environ["NCCL_DEBUG_SUBSYS"] = "INIT,NET"
    os.environ["MARIN_PREFIX"] = manifest["storage"]["marin_root"]
    os.environ["MARIN_V100_RANK"] = str(rank_spec["rank"])
    os.environ["MARIN_V100_GLOBAL_RANK"] = str(rank_spec["global_rank"])


def _configure_training_attempt_environment(
    rank_spec: dict[str, Any], manifest: dict[str, Any], run_options: dict[str, Any]
) -> Path:
    """Isolate compiled executables to one distributed launch and one global rank."""

    launch_id = run_options.get("launch_id")
    if not isinstance(launch_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", launch_id):
        raise RuntimeError(f"invalid training launch ID: {launch_id!r}")
    cache_dir = (
        Path(manifest["storage"]["marin_root"])
        / "compilation-cache/v100-jax-0.5.2/launches"
        / launch_id
        / f"global-rank-{rank_spec['global_rank']:02d}"
    )
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    os.environ["JAX_TRACEBACK_FILTERING"] = "off"
    return cache_dir


def _worker_runtime_environment(
    rank_spec: dict[str, Any],
    manifest: dict[str, Any],
    launch_id: str | None,
) -> dict[str, str]:
    """Return JAX-critical variables for Ray to apply before worker startup."""

    private_ips = [node["private_ip"] for node in manifest["nodes"]]
    no_proxy = ",".join(["127.0.0.1", "localhost", *private_ips])
    if launch_id is None:
        cache_dir = (
            Path(manifest["storage"]["marin_root"])
            / "compilation-cache/v100-jax-0.5.2"
            / f"global-rank-{rank_spec['global_rank']:02d}"
        )
    else:
        cache_dir = _training_attempt_cache_dir(rank_spec, manifest, launch_id)
    return {
        "NO_PROXY": no_proxy,
        "no_proxy": no_proxy,
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": JAX_GPU_MEMORY_FRACTION,
        "JAX_COMPILATION_CACHE_DIR": str(cache_dir),
        "JAX_TRACEBACK_FILTERING": "off",
        "NCCL_SOCKET_IFNAME": manifest["network"]["interface"],
        "NCCL_IB_DISABLE": "1" if manifest["network"]["disable_ib"] else "0",
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,NET",
        "MARIN_PREFIX": manifest["storage"]["marin_root"],
        "MARIN_V100_RANK": str(rank_spec["rank"]),
        "MARIN_V100_GLOBAL_RANK": str(rank_spec["global_rank"]),
    }


def _worker_plugin_runtime_environment(
    plugin_spec: dict[str, Any] | None,
) -> dict[str, str]:
    """Validate opt-in worker environment overrides from a model plugin.

    The baseline launch plan has no plugin and therefore receives no overrides.
    Model plugins use this narrow hook for process-start settings that JAX reads
    before Python imports the plugin, such as the GPU allocator selection.
    """

    if plugin_spec is None:
        return {}
    raw = plugin_spec.get("runtime_env_vars", {})
    if not isinstance(raw, dict):
        raise RuntimeError("worker plugin runtime_env_vars must be a mapping")
    validated: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is None:
            raise RuntimeError(f"invalid worker plugin environment variable name: {key!r}")
        if not isinstance(value, str) or not value or "\x00" in value:
            raise RuntimeError(f"invalid worker plugin environment value for {key}")
        validated[key] = value
    return validated


def _training_attempt_cache_dir(
    rank_spec: dict[str, Any], manifest: dict[str, Any], launch_id: str
) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", launch_id):
        raise RuntimeError(f"invalid training launch ID: {launch_id!r}")
    return (
        Path(manifest["storage"]["marin_root"])
        / "compilation-cache/v100-jax-0.5.2/launches"
        / launch_id
        / f"global-rank-{rank_spec['global_rank']:02d}"
    )


def _run_train_lm_with_first_step_watchdog(
    config: Any, rank_spec: dict[str, Any], run_options: dict[str, Any]
) -> dict[str, Any]:
    """Run Levanter while turning a silent first-step hang into a bounded failure."""

    import faulthandler

    from levanter.main import train_lm
    from levanter.trainer import Trainer

    timeout_seconds = int(run_options.get("first_step_timeout_seconds", 900))
    if timeout_seconds < 60:
        raise RuntimeError(f"first-step timeout must be at least 60 seconds, got {timeout_seconds}")
    rank = rank_spec["rank"]
    diagnostic_path = Path(config.trainer.log_dir) / "first_step_watchdog.log"
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    first_step_started = threading.Event()
    first_step_finished = threading.Event()
    original_train_step = Trainer.train_step
    started_at = time.monotonic()

    def log_event(event: str, **fields: Any) -> None:
        timestamp = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
        message = " ".join(
            [f"timestamp={timestamp}", f"rank={rank}", f"event={event}"]
            + [f"{key}={value}" for key, value in fields.items()]
        )
        with diagnostic_path.open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")
            stream.flush()
        print(f"MARIN_FIRST_STEP {message}", flush=True)

    def guarded_train_step(trainer: Any, state: Any, *batch: Any, **batch_kwargs: Any) -> Any:
        is_first = not first_step_started.is_set()
        if is_first:
            first_step_started.set()
            log_event("entered", state_step=int(state.step), timeout_seconds=timeout_seconds)
        try:
            result = original_train_step(trainer, state, *batch, **batch_kwargs)
        except BaseException as error:
            if is_first:
                log_event("failed", error_type=type(error).__name__, error=repr(error))
            raise
        if is_first:
            first_step_finished.set()
            log_event(
                "completed",
                state_step=int(result.state.step),
                elapsed_seconds=f"{time.monotonic() - started_at:.3f}",
                loss=f"{float(result.loss):.8g}",
            )
        return result

    def watchdog() -> None:
        if first_step_finished.wait(timeout_seconds):
            return
        log_event(
            "timeout",
            entered=first_step_started.is_set(),
            elapsed_seconds=f"{time.monotonic() - started_at:.3f}",
        )
        with diagnostic_path.open("a", encoding="utf-8") as stream:
            faulthandler.dump_traceback(file=stream, all_threads=True)
            stream.flush()
        # One failed actor makes the driver cancel the remaining gang in its
        # existing finally block.  Hard exit is intentional because the main
        # thread may be blocked inside a native XLA/NCCL wait.
        os._exit(124)

    Trainer.train_step = guarded_train_step
    watcher = threading.Thread(target=watchdog, name="marin-first-step-watchdog", daemon=True)
    watcher.start()
    try:
        train_lm.main(config)
    finally:
        first_step_finished.set()
        Trainer.train_step = original_train_step
    return {
        "first_step_diagnostic": str(diagnostic_path),
        "training_elapsed_seconds": time.monotonic() - started_at,
    }


def _effective_optimizer_warmup_steps(target_steps: int, official_warmup_steps: int) -> int:
    """Keep the official full-run warmup while making bounded smoke schedules valid."""
    if target_steps < 2:
        raise ValueError(f"training target must be at least 2 steps, got {target_steps}")
    if official_warmup_steps < 0:
        raise ValueError(f"official warmup must be nonnegative, got {official_warmup_steps}")
    return min(official_warmup_steps, target_steps // 2)


def _build_train_config(
    rank_spec: dict[str, Any], manifest: dict[str, Any], run_options: dict[str, Any]
) -> Any:
    root = Path(manifest["storage"]["marin_root"])
    source = root / RUNTIME_SOURCE_REL
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

    import jmp
    from levanter.checkpoint import CheckpointerConfig
    from levanter.callbacks import Callback
    from levanter.data.text import LMMixtureDatasetConfig, TextLmDatasetFormat
    from levanter.distributed import DistributedConfig, RayConfig
    from levanter.layers.attention import AttentionBackend
    from levanter.tracker.tracker import NoopConfig
    from experiments.optimizer_sweep.defaults import default_train
    from experiments.simple_train_config import SimpleTrainConfig
    from marin.optimizer_sweep.config import map_tag_to_config
    from marin.optimizer_sweep.models import map_tag_to_model
    from marin.processing.tokenize import TokenizeConfig, step_to_lm_mixture_component
    from marin.resources import GpuConfig

    class SynchronousCheckpointHook(_WaitAfterCheckpointHook, Callback):
        pass

    class SynchronousCheckpointConfig(CheckpointerConfig):
        def create(self, run_id: str) -> _WaitAfterCheckpointHook:
            return SynchronousCheckpointHook(super().create(run_id), run_options["steps"])

    contract = _read_json(root / CONTRACT_REL)
    model_contract = contract["models"]["130m"]
    tokenizer = root / TOKENIZER_REL
    tokenized_root = Path(manifest["storage"]["tokenized_root"])
    raw_root = root / RAW_VIEW_REL
    components = {
        "dclm_baseline": TokenizeConfig(
            train_paths=[str(raw_root / "dclm_baseline")],
            validation_paths=[],
            cache_path=str(tokenized_root / COMPONENT_CACHE_SUFFIXES["dclm_baseline"]),
            tokenizer=str(tokenizer),
        ),
        "starcoderdata": TokenizeConfig(
            train_paths=[str(raw_root / "starcoderdata")],
            validation_paths=[],
            cache_path=str(tokenized_root / COMPONENT_CACHE_SUFFIXES["starcoderdata"]),
            tokenizer=str(tokenizer),
            format=TextLmDatasetFormat(text_key="content"),
        ),
        "proofpile_2": TokenizeConfig(
            train_paths=[str(raw_root / "proofpile_2")],
            validation_paths=[],
            cache_path=str(tokenized_root / COMPONENT_CACHE_SUFFIXES["proofpile_2"]),
            tokenizer=str(tokenizer),
        ),
    }
    mixture = LMMixtureDatasetConfig(
        configs={
            name: step_to_lm_mixture_component(component, include_raw_paths=False)
            for name, component in components.items()
        },
        train_weights=contract["shared"]["data_mixture_weights"],
        tokenizer=str(tokenizer),
        cache_dir=None,
        shuffle=True,
    )

    optimizer_values = {
        "learning_rate": model_contract["learning_rate"],
        "weight_decay": model_contract["weight_decay"],
        "beta1": contract["shared"]["beta1"],
        "beta2": contract["shared"]["beta2"],
        "epsilon": model_contract["epsilon"],
        "max_grad_norm": contract["shared"]["max_gradient_norm"],
        "warmup": (
            model_contract["warmup_steps"]
            if run_options["stage"] == "strict100"
            else _effective_optimizer_warmup_steps(run_options["steps"], model_contract["warmup_steps"])
        ),
        "min_lr_ratio": 0,
        "nesterov": contract["shared"]["nesterov"],
    }
    optimizer_config = map_tag_to_config["adamw"](**optimizer_values)
    model_config = dataclasses.replace(
        map_tag_to_model["130m"],
        # LlamaConfig otherwise constructs its HF converter from the default
        # gated Llama-2 repository even though this run never initializes from
        # or exports to Hugging Face.  Use the locally pinned Llama-3 tokenizer
        # and remove the unused remote reference.
        reference_checkpoint=None,
        tokenizer=str(tokenizer),
        attn_backend=(
            AttentionBackend.JAX_FLASH
            if run_options["attention_backend"] == "jax_flash"
            else AttentionBackend.VANILLA
        ),
        flash_attention_block_size=(
            run_options["flash_block_size"] if run_options["attention_backend"] == "jax_flash" else None
        ),
    )
    optimizer_schedule_steps = run_options["optimizer_schedule_steps"]
    simple = SimpleTrainConfig(
        resources=GpuConfig(gpu_count=1),
        steps_per_eval=max(run_options["steps"] + 1, 1000),
        steps_per_hf_export=-1,
        steps_per_export=run_options["checkpoint_every"],
        # Build the data budget and base schedule against the official 5120-step
        # horizon for strict prefix stages. The trainer itself is bounded to the
        # requested prefix length below.
        num_train_steps=optimizer_schedule_steps,
        train_batch_size=run_options["global_batch_sequences"],
        learning_rate=model_contract["learning_rate"],
        optimizer_config=optimizer_config,
    )
    step = default_train(
        name=run_options["run_id"],
        tokenized=mixture,
        model_config=model_config,
        train_config=simple,
        tags=("llama", "official-subset-v1", "130m", "adamw", "v100", run_options["scope"]),
        use_default_validation=False,
        eval_harness_tasks=[],
        override_output_path=None,
    )
    base = step.config.train_config
    checkpoint_path = _stage_checkpoint_root(manifest, run_options["scope"], run_options["stage"])
    precision_policy = {
        "fp16": "p=f32,c=f16",
        "bf16": "p=f32,c=bfloat16",
        "fp32": "f32",
    }[run_options["precision"]]
    trainer = dataclasses.replace(
        base.trainer,
        id=run_options["run_id"],
        tracker=NoopConfig(),
        log_dir=(
            root
            / "training/logs/v100_staged"
            / run_options["scope"]
            / run_options["stage"]
            / f"rank-{rank_spec['rank']:02d}"
        ),
        mp=jmp.get_policy(precision_policy),
        train_batch_size=run_options["global_batch_sequences"],
        num_train_steps=run_options["steps"],
        per_device_parallelism=1,
        per_device_eval_parallelism=1,
        allow_nondivisible_batch_size=False,
        fsdp_axis=None,
        tensor_parallel_axes=None,
        replica_ici_axis_size=1,
        replica_dcn_axis_size=1,
        model_axis_size=1,
        checkpointer=SynchronousCheckpointConfig(
            base_path=str(checkpoint_path),
            save_interval=dt.timedelta(minutes=15),
            keep=[{"every": run_options["checkpoint_every"]}],
            append_run_id_to_base_path=False,
        ),
        load_checkpoint=run_options["resume_checkpoint_path"] is not None,
        load_checkpoint_path=run_options["resume_checkpoint_path"],
        distributed=DistributedConfig(
            coordinator_address=run_options["coordinator_address"],
            num_processes=run_options["world_size"],
            process_id=rank_spec["rank"],
            local_device_ids=[0],
        ),
        ray=RayConfig(address=None, start_workers=False, auto_start_cluster=False),
        require_accelerator=True,
        shutdown_at_exit=False,
    )
    initialize_from_checkpoint_path = None
    if run_options["stage"] == "smoke100":
        initialize_from_checkpoint_path = str(
            _stage_checkpoint_root(manifest, run_options["scope"], "smoke10") / "step-10"
        )
    optimizer = base.optimizer
    if optimizer_schedule_steps != run_options["steps"]:
        optimizer = _FixedScheduleOptimizerConfig(optimizer, optimizer_schedule_steps)
    return dataclasses.replace(
        base,
        trainer=trainer,
        model=model_config,
        optimizer=optimizer,
        hf_save_path=None,
        hf_upload=None,
        initialize_from_checkpoint_path=initialize_from_checkpoint_path,
    )


def _validate_probe_results(results: list[dict[str, Any]], rank_map: list[dict[str, Any]]) -> None:
    failures: list[str] = []
    world_size = len(rank_map)
    if [result.get("rank") for result in results] != list(range(world_size)):
        failures.append("worker probes did not return dense rank order")
    if [result.get("global_rank") for result in results] != [entry["global_rank"] for entry in rank_map]:
        failures.append("worker probes did not preserve the selected global GPU slots")
    aliases = collections.Counter(result.get("alias") for result in results)
    expected_aliases = collections.Counter(entry["alias"] for entry in rank_map)
    if aliases != expected_aliases:
        failures.append(f"worker alias allocation mismatch: {dict(aliases)!r}")
    for result in results:
        if result.get("state") != "READY":
            failures.extend(f"rank {result.get('rank')}: {failure}" for failure in result.get("failures", []))
    uuids_by_alias: dict[str, list[str]] = collections.defaultdict(list)
    for result in results:
        gpu = result.get("gpu")
        if isinstance(gpu, dict) and isinstance(gpu.get("uuid"), str):
            uuids_by_alias[result["alias"]].append(gpu["uuid"])
    for alias, expected in expected_aliases.items():
        uuids = uuids_by_alias.get(alias, [])
        if len(uuids) != expected or len(set(uuids)) != expected:
            failures.append(f"{alias} has {len(set(uuids))} unique assigned GPU UUIDs, expected {expected}")
        node_verifiers = [
            result
            for result in results
            if result.get("alias") == alias and result.get("local_slot") == 0
        ]
        if len(node_verifiers) != 1 or node_verifiers[0].get("runtime_tree_verified") is not True:
            failures.append(f"{alias} does not have exactly one READY runtime-tree verifier")
    for field in ("runtime_tree_manifest_sha256", "runtime_pinned_commit"):
        values = {result.get(field) for result in results}
        if len(values) != 1 or None in values:
            failures.append(f"worker {field} values do not agree: {sorted(str(value) for value in values)!r}")
    training_results = [result for result in results if result.get("training_paths_required")]
    if training_results:
        for alias in sorted({result["alias"] for result in training_results}):
            node_verifiers = [
                result
                for result in training_results
                if result.get("alias") == alias and result.get("local_slot") == 0
            ]
            if len(node_verifiers) != 1 or node_verifiers[0].get("tokenized_replica_live_verified") is not True:
                failures.append(f"{alias} does not have exactly one READY live tokenized-replica verifier")
        for field in ("tokenized_manifest_sha256", "tokenized_file_count", "tokenized_total_bytes"):
            values = {result.get(field) for result in training_results}
            if len(values) != 1 or None in values:
                failures.append(f"worker {field} values do not agree: {sorted(str(value) for value in values)!r}")
    if failures:
        raise RuntimeError("worker preflight failed: " + "; ".join(failures))


def _run_ray(
    manifest: dict[str, Any], validation: dict[str, Any], plan: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    stage_dependencies = _require_stage_dependencies(manifest, validation, args)
    gate_hashes = None
    predecessor_checkpoint = None
    predecessor_run_contract = None
    run_contract = None
    checkpoint_progress = None
    if args.stage not in NON_TRAINING_STAGES:
        gate_hashes = _require_training_gates(Path(manifest["storage"]["marin_root"]))
        effective_backend, effective_block, attention_gate = _resolve_attention_gate(
            Path(manifest["storage"]["marin_root"]),
            manifest["environment"],
            args.attention_backend,
            args.flash_block_size,
        )
        if effective_backend != args.attention_backend or effective_block != (
            args.flash_block_size if args.attention_backend == "jax_flash" else None
        ):
            raise RuntimeError("attention selection changed after the launch plan was frozen")
        gate_hashes.update(attention_gate)
        gate_hashes.update(
            _require_runtime_tree(
                Path(manifest["storage"]["marin_root"]),
                manifest["environment"],
            )
        )
        gate_hashes.update(_require_head_training_paths(manifest))
        expected_run_contract = _expected_training_run_contract(manifest, validation, plan, args, gate_hashes)
        if args.stage == "smoke100":
            predecessor_root = _stage_checkpoint_root(manifest, args.scope, "smoke10")
            predecessor_checkpoint = _checkpoint_metadata(predecessor_root, 10)
            predecessor_run_contract = _verify_predecessor_run_contract(
                predecessor_root,
                expected_run_contract,
            )
        elif args.stage == "strict1280":
            predecessor_root = _stage_checkpoint_root(manifest, args.scope, "strict100")
            predecessor_checkpoint = _checkpoint_metadata(predecessor_root, 100)
            predecessor_run_contract = _verify_strict_prefix_predecessor_run_contract(
                predecessor_root,
                expected_run_contract,
            )
        checkpoint_root = _stage_checkpoint_root(manifest, args.scope, args.stage)
        run_contract = _ensure_training_run_contract(checkpoint_root, expected_run_contract)
        checkpoint_progress = _checkpoint_progress(checkpoint_root, STAGE_STEPS[args.stage])
        resume_checkpoint_path = _resume_checkpoint_path(checkpoint_root, checkpoint_progress)
        if resume_checkpoint_path is None and args.stage == "strict1280":
            assert predecessor_checkpoint is not None
            resume_checkpoint_path = str(Path(predecessor_checkpoint["path"]).parent)
        if checkpoint_progress["final"] is not None:
            return {
                "state": "TRAIN_ALREADY_COMPLETE",
                "stage": args.stage,
                "scope": args.scope,
                "world_size": plan["world_size"],
                "global_batch_sequences": plan["global_batch_sequences"],
                "gradient_accumulation_steps": plan["gradient_accumulation_steps"],
                "steps": STAGE_STEPS[args.stage],
                "manifest_sha256": validation["manifest_sha256"],
                "gate_hashes": gate_hashes,
                "run_contract": run_contract,
                "predecessor_checkpoint": predecessor_checkpoint,
                "predecessor_run_contract": predecessor_run_contract,
                "checkpoint_progress": checkpoint_progress,
                "resume_checkpoint_path": resume_checkpoint_path,
                "stage_dependencies": stage_dependencies,
                "final_checkpoint": checkpoint_progress["final"],
                "training_run": False,
            }

    try:
        import ray
        from ray.util.placement_group import placement_group, remove_placement_group
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    except ImportError as error:
        raise RuntimeError("the pinned Ray environment is not active") from error

    expected_ray = manifest["environment"]["packages"]["ray"]
    if ray.__version__ != expected_ray:
        raise RuntimeError(f"driver Ray={ray.__version__}, expected {expected_ray}")
    rank_map = _selected_rank_map(validation, args.scope)
    world_size = len(rank_map)
    training_launch_id = (
        None
        if args.stage in NON_TRAINING_STAGES
        else f"{args.stage}-{int(time.time())}-{os.getpid()}"
    )
    expected_aliases = collections.Counter(entry["alias"] for entry in rank_map)
    ray.init(address=args.ray_address, namespace="marin-v100-staged", ignore_reinit_error=False)
    cluster_resources = ray.cluster_resources()
    missing_resources = []
    for alias, expected in expected_aliases.items():
        resource = next(node["ray_resource"] for node in manifest["nodes"] if node["alias"] == alias)
        available = cluster_resources.get(resource, 0)
        if available < expected:
            missing_resources.append(f"{resource}={available}, expected >= {expected}")
    if cluster_resources.get("GPU", 0) < world_size:
        missing_resources.append(f"GPU={cluster_resources.get('GPU', 0)}, expected >= {world_size}")
    if missing_resources:
        ray.shutdown()
        raise RuntimeError("Ray cluster resource gate failed: " + "; ".join(missing_resources))

    bundles = [bundle["resources"] for bundle in plan["bundles"]]
    group = placement_group(
        bundles=bundles,
        strategy="PACK",
        name=f"marin-{args.scope}-{args.stage}-{int(time.time())}",
    )
    actors = []
    try:
        ray.get(group.ready(), timeout=args.placement_timeout)

        # Optional model launchers may provide an importable worker plugin in
        # their serialized plan. Passing the spec into each actor is required:
        # Ray imports this baseline module afresh and cannot observe driver-only
        # monkey patches.
        worker_plugin_spec = plan.get("worker_plugin")
        plugin_runtime_env = _worker_plugin_runtime_environment(worker_plugin_spec)

        @ray.remote(max_restarts=0)
        class V100Worker:
            def __init__(
                self,
                rank_spec: dict[str, Any],
                cluster_manifest: dict[str, Any],
                plugin_spec: dict[str, Any] | None,
                launch_id: str | None,
            ):
                self.rank_spec = rank_spec
                self.manifest = cluster_manifest
                self.probe_result = None
                self.plugin_spec = plugin_spec
                self.plugin = None
                # Configure JAX-affecting environment variables before importing
                # an optional plugin: VertiKV/Levanter imports JAX transitively,
                # and JAX snapshots compilation-cache settings at import time.
                _configure_worker_environment(rank_spec, cluster_manifest)
                if launch_id is not None:
                    _configure_training_attempt_environment(
                        rank_spec, cluster_manifest, {"launch_id": launch_id}
                    )
                if plugin_spec is not None:
                    module_name = plugin_spec.get("module")
                    if not isinstance(module_name, str) or not module_name:
                        raise RuntimeError("worker plugin module must be a non-empty string")
                    # Ray may reuse a Python worker across staged launches. Reload
                    # the plugin so a synchronized launcher/config update cannot
                    # silently keep stale module globals in a long-lived worker.
                    importlib.invalidate_caches()
                    self.plugin = importlib.reload(importlib.import_module(module_name))

            def probe(self, require_training_paths: bool) -> dict[str, Any]:
                if self.plugin is None:
                    self.probe_result = _probe_worker(
                        self.rank_spec,
                        self.manifest,
                        require_training_paths=require_training_paths,
                    )
                else:
                    self.probe_result = self.plugin.worker_probe(
                        self.rank_spec,
                        self.manifest,
                        require_training_paths=require_training_paths,
                        **self.plugin_spec.get("kwargs", {}),
                    )
                return self.probe_result

            def collective(self, run_options: dict[str, Any]) -> dict[str, Any]:
                if self.probe_result is None or self.probe_result.get("state") != "READY":
                    raise RuntimeError("actor collective refused because its preflight is not READY")
                return _run_collective_worker(self.rank_spec, run_options)

            def checkpoint_write(self, probe_id: str, payload_mib: int) -> dict[str, Any]:
                if self.probe_result is None or self.probe_result.get("state") != "READY":
                    raise RuntimeError("actor checkpoint probe refused because its preflight is not READY")
                return _checkpoint_write_probe(self.rank_spec, self.manifest, probe_id, payload_mib)

            def checkpoint_verify(
                self, probe_id: str, expected_hashes: dict[str, str], expected_world_size: int
            ) -> dict[str, Any]:
                return _checkpoint_verify_probe(
                    self.rank_spec,
                    self.manifest,
                    probe_id,
                    expected_hashes,
                    expected_world_size,
                )

            def checkpoint_cleanup(self, probe_id: str) -> dict[str, Any]:
                if self.rank_spec["rank"] != 0:
                    raise RuntimeError("only rank 0 may clean the checkpoint probe")
                return _checkpoint_cleanup_probe(self.manifest, probe_id)

            def train(self, run_options: dict[str, Any]) -> dict[str, Any]:
                if self.probe_result is None or self.probe_result.get("state") != "READY":
                    raise RuntimeError("actor training refused because its preflight is not READY")
                cache_dir = _configure_training_attempt_environment(
                    self.rank_spec, self.manifest, run_options
                )
                training_diagnostics = None
                training_succeeded = False
                try:
                    if self.plugin is None:
                        config = _build_train_config(self.rank_spec, self.manifest, run_options)
                        checkpoint_root = _stage_checkpoint_root(
                            self.manifest, run_options["scope"], run_options["stage"]
                        )
                    else:
                        config = self.plugin.worker_build_train_config(
                            self.rank_spec,
                            self.manifest,
                            run_options,
                            **self.plugin_spec.get("kwargs", {}),
                        )
                        checkpoint_root = Path(
                            self.plugin.worker_stage_checkpoint_root(
                                self.manifest,
                                run_options["scope"],
                                run_options["stage"],
                                **self.plugin_spec.get("kwargs", {}),
                            )
                        )
                    training_diagnostics = _run_train_lm_with_first_step_watchdog(
                        config, self.rank_spec, run_options
                    )
                    checkpoint = _wait_for_checkpoint(
                        checkpoint_root,
                        run_options["steps"],
                        run_options["checkpoint_wait_seconds"],
                    )
                    training_succeeded = True
                finally:
                    # A rank-local training failure must propagate immediately.
                    # Entering JAX's global Shutdown barrier here masks the
                    # original exception behind a five-minute barrier timeout.
                    # The driver kills the actor gang in its own finally block.
                    if training_succeeded:
                        try:
                            import jax

                            jax.distributed.shutdown()
                        except Exception as error:  # noqa: BLE001 - do not mask a completed run
                            print(
                                f"rank={self.rank_spec['rank']} JAX distributed shutdown failed: {error!r}",
                                file=sys.stderr,
                                flush=True,
                            )
                return {
                    "state": "TRAIN_RETURNED",
                    "rank": self.rank_spec["rank"],
                    "global_rank": self.rank_spec["global_rank"],
                    "alias": self.rank_spec["alias"],
                    "final_checkpoint": checkpoint,
                    "compilation_cache_dir": str(cache_dir),
                    **(training_diagnostics or {}),
                }

        for rank_spec in rank_map:
            strategy = PlacementGroupSchedulingStrategy(
                placement_group=group,
                placement_group_bundle_index=rank_spec["rank"],
                placement_group_capture_child_tasks=True,
            )
            worker_runtime_env = _worker_runtime_environment(
                rank_spec, manifest, training_launch_id
            )
            overlap = sorted(set(worker_runtime_env) & set(plugin_runtime_env))
            if overlap:
                raise RuntimeError(
                    f"worker plugin may not override baseline runtime environment keys: {overlap!r}"
                )
            worker_runtime_env.update(plugin_runtime_env)
            actor = V100Worker.options(
                num_cpus=1,
                num_gpus=1,
                resources={rank_spec["ray_resource"]: 1},
                scheduling_strategy=strategy,
                runtime_env={"env_vars": worker_runtime_env},
            ).remote(rank_spec, manifest, worker_plugin_spec, training_launch_id)
            actors.append(actor)

        require_training_paths = args.stage not in NON_TRAINING_STAGES
        probe_results = ray.get([actor.probe.remote(require_training_paths) for actor in actors])
        _validate_probe_results(probe_results, rank_map)
        result: dict[str, Any] = {
            "state": "PREFLIGHT_READY",
            "stage": args.stage,
            "scope": args.scope,
            "world_size": world_size,
            "global_batch_sequences": plan["global_batch_sequences"],
            "gradient_accumulation_steps": plan["gradient_accumulation_steps"],
            "manifest_sha256": validation["manifest_sha256"],
            "probes": probe_results,
            "stage_dependencies": stage_dependencies,
            "training_run": False,
        }
        if args.stage == "preflight":
            return result

        if args.stage == "collective":
            collective_options = {
                "coordinator_address": validation["coordinator_address"],
                "world_size": world_size,
                "collective_mib": args.collective_mib,
                "collective_warmup": args.collective_warmup,
                "collective_iterations": args.collective_iterations,
            }
            collective_results = ray.get([actor.collective.remote(collective_options) for actor in actors])
            collective_failures = [
                f"rank {entry.get('rank')}: {failure}"
                for entry in collective_results
                for failure in entry.get("failures", [])
            ]
            if any(entry.get("state") != "READY" for entry in collective_results) or collective_failures:
                raise RuntimeError("collective benchmark failed: " + "; ".join(collective_failures))
            slowest_median = max(entry["median_seconds"] for entry in collective_results)
            payload_bytes = args.collective_mib * 1024 * 1024
            algorithm_gbps = payload_bytes * 8 / slowest_median / 1e9
            bus_gbps = algorithm_gbps * (2 * (world_size - 1) / world_size) if world_size > 1 else 0.0
            if world_size > 1 and bus_gbps < MINIMUM_MULTIGPU_COLLECTIVE_BUS_GBPS:
                raise RuntimeError(
                    f"collective conservative bus bandwidth={bus_gbps:.3f} Gbit/s, "
                    f"expected >={MINIMUM_MULTIGPU_COLLECTIVE_BUS_GBPS:.1f}"
                )
            return {
                **result,
                "state": "COLLECTIVE_READY",
                "collective": {
                    "payload_mib_per_rank": args.collective_mib,
                    "slowest_rank_median_seconds": slowest_median,
                    "conservative_algorithm_bandwidth_gbps": algorithm_gbps,
                    "conservative_ring_bus_bandwidth_gbps": bus_gbps,
                    "rank_results": collective_results,
                },
            }

        if args.stage == "checkpoint_io":
            probe_id = (
                f"v100-32gpu-{args.scope.replace('_', '-')}-"
                f"{validation['manifest_sha256'][:12]}-{int(time.time())}"
            )
            write_results = []
            verify_results = []
            cleanup_result = None
            try:
                write_results = ray.get(
                    [actor.checkpoint_write.remote(probe_id, args.checkpoint_probe_mib) for actor in actors]
                )
                expected_hashes = {str(entry["rank"]): entry["sha256"] for entry in write_results}
                if len(expected_hashes) != world_size:
                    raise RuntimeError(
                        f"checkpoint probe received {len(expected_hashes)} unique writes, expected {world_size}"
                    )
                verify_results = ray.get(
                    [actor.checkpoint_verify.remote(probe_id, expected_hashes, world_size) for actor in actors]
                )
                failures = [
                    f"rank {entry.get('rank')}: {failure}"
                    for entry in verify_results
                    for failure in entry.get("failures", [])
                ]
                if any(entry.get("state") != "READY" for entry in verify_results) or failures:
                    raise RuntimeError("shared checkpoint probe failed: " + "; ".join(failures))
            finally:
                try:
                    cleanup_result = ray.get(actors[0].checkpoint_cleanup.remote(probe_id))
                except Exception:  # noqa: BLE001 - preserve the primary probe failure
                    cleanup_result = {"state": "CLEANUP_ERROR", "probe_id": probe_id}
            if cleanup_result.get("state") != "CLEANED":
                raise RuntimeError(f"shared checkpoint probe cleanup failed: {cleanup_result!r}")
            return {
                **result,
                "state": "CHECKPOINT_IO_READY",
                "checkpoint_io": {
                    "probe_id": probe_id,
                    "payload_mib_per_rank": args.checkpoint_probe_mib,
                    "write_results": write_results,
                    "verify_results": verify_results,
                    "cleanup": cleanup_result,
                },
            }

        assert gate_hashes is not None
        run_options = {
            "stage": args.stage,
            "scope": args.scope,
            "world_size": world_size,
            "global_batch_sequences": plan["global_batch_sequences"],
            "steps": STAGE_STEPS[args.stage],
            "optimizer_schedule_steps": expected_run_contract["optimizer_schedule_steps"],
            "checkpoint_every": _checkpoint_every(args.stage),
            "run_id": f"official-1x-130m-v100-{args.scope}-{args.stage}",
            "coordinator_address": validation["coordinator_address"],
            "precision": args.precision,
            "attention_backend": args.attention_backend,
            "flash_block_size": args.flash_block_size,
            "checkpoint_wait_seconds": args.checkpoint_wait_seconds,
            "resume_checkpoint_path": resume_checkpoint_path,
            "launch_id": training_launch_id,
            "first_step_timeout_seconds": int(
                getattr(args, "first_step_timeout_seconds", 900)
            ),
        }
        train_results = ray.get([actor.train.remote(run_options) for actor in actors])
        final_checkpoint = _checkpoint_metadata(
            _stage_checkpoint_root(manifest, args.scope, args.stage),
            STAGE_STEPS[args.stage],
        )
        return {
            "state": "TRAIN_RETURNED_SUCCESS",
            "stage": args.stage,
            "scope": args.scope,
            "world_size": world_size,
            "global_batch_sequences": plan["global_batch_sequences"],
            "gradient_accumulation_steps": plan["gradient_accumulation_steps"],
            "steps": STAGE_STEPS[args.stage],
            "manifest_sha256": validation["manifest_sha256"],
            "gate_hashes": gate_hashes,
            "run_contract": run_contract,
            "predecessor_checkpoint": predecessor_checkpoint,
            "predecessor_run_contract": predecessor_run_contract,
            "checkpoint_progress_before_run": checkpoint_progress,
            "resume_checkpoint_path": resume_checkpoint_path,
            "stage_dependencies": stage_dependencies,
            "final_checkpoint": final_checkpoint,
            "probes": probe_results,
            "rank_results": train_results,
            "training_run": True,
        }
    finally:
        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup after any Ray failure
                pass
        try:
            remove_placement_group(group)
        finally:
            ray.shutdown()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gated staged Ray/JAX launcher for the fixed 32xV100 Marin 130M topology."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--allow-example",
        action="store_true",
        help="Allow placeholders only for a read-only plan; incompatible with --execute.",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "preflight",
            "collective",
            "checkpoint_io",
            "smoke10",
            "smoke100",
            "strict100",
            "strict1280",
            "full",
        ),
        default="preflight",
    )
    parser.add_argument("--scope", choices=tuple(SCOPE_GLOBAL_RANKS), default="all-32gpu")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument(
        "--checkpoint-root-override",
        type=Path,
        help="Use an isolated shared checkpoint root without changing the audited cluster manifest.",
    )
    parser.add_argument("--attention-backend", choices=("auto", "jax_flash", "vanilla"), default="auto")
    parser.add_argument("--flash-block-size", type=int, choices=(256, 512, 1024), default=512)
    parser.add_argument("--ray-address", default="auto")
    parser.add_argument("--placement-timeout", type=int, default=180, metavar="SECONDS")
    parser.add_argument("--collective-mib", type=int, default=256)
    parser.add_argument("--collective-warmup", type=int, default=2)
    parser.add_argument("--collective-iterations", type=int, default=5)
    parser.add_argument("--checkpoint-probe-mib", type=int, default=16)
    parser.add_argument("--checkpoint-wait-seconds", type=int, default=1800)
    parser.add_argument(
        "--first-step-timeout-seconds",
        type=int,
        default=900,
        help="abort the training gang if the first JIT step does not finish in this time",
    )
    parser.add_argument("--execute", action="store_true", help="Connect to the existing Ray cluster and run the stage.")
    parser.add_argument(
        "--confirm-full-run",
        action="store_true",
        help="Second deliberate confirmation required with --execute --stage full.",
    )
    args = parser.parse_args()
    if args.execute and args.allow_example:
        parser.error("--allow-example cannot be combined with --execute")
    if args.checkpoint_root_override is not None and args.stage in NON_TRAINING_STAGES:
        parser.error("--checkpoint-root-override is valid only for a training stage")
    if args.execute and args.stage == "full" and not args.confirm_full_run:
        parser.error("--execute --stage full also requires --confirm-full-run")
    if args.stage == "full" and args.scope != "all-32gpu":
        parser.error("--stage full is allowed only with --scope all-32gpu")
    if args.confirm_full_run and (not args.execute or args.stage != "full"):
        parser.error("--confirm-full-run is valid only with --execute --stage full")
    if args.placement_timeout < 30 or args.placement_timeout > 1800:
        parser.error("--placement-timeout must be between 30 and 1800 seconds")
    if args.collective_mib < 1 or args.collective_mib > 1024:
        parser.error("--collective-mib must be between 1 and 1024")
    if args.collective_warmup < 1 or args.collective_iterations < 3:
        parser.error("--collective-warmup must be >=1 and --collective-iterations must be >=3")
    if args.checkpoint_probe_mib < 1 or args.checkpoint_probe_mib > 256:
        parser.error("--checkpoint-probe-mib must be between 1 and 256")
    if args.checkpoint_wait_seconds < 60 or args.checkpoint_wait_seconds > 3600:
        parser.error("--checkpoint-wait-seconds must be between 60 and 3600")
    if args.first_step_timeout_seconds < 60 or args.first_step_timeout_seconds > 3600:
        parser.error("--first-step-timeout-seconds must be between 60 and 3600")
    return args


def main() -> int:
    args = _parse_args()
    if not args.manifest.is_file() and args.manifest == DEFAULT_MANIFEST and not args.execute:
        args.manifest = EXAMPLE_MANIFEST
        args.allow_example = True
    manifest, validation = _load_and_validate_manifest(args.manifest, allow_example=args.allow_example)
    if args.checkpoint_root_override is not None:
        checkpoint_root = args.checkpoint_root_override.resolve()
        manifest = {
            **manifest,
            "storage": {**manifest["storage"], "checkpoint_root": str(checkpoint_root)},
        }
        if args.execute:
            checkpoint_root.mkdir(parents=True, exist_ok=True)
    if args.execute and args.stage not in NON_TRAINING_STAGES:
        effective_backend, effective_block, _ = _resolve_attention_gate(
            Path(manifest["storage"]["marin_root"]),
            manifest["environment"],
            args.attention_backend,
            args.flash_block_size,
        )
        args.attention_backend = effective_backend
        if effective_block is not None:
            args.flash_block_size = effective_block
    plan = _plan(manifest, validation, args)
    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    scope_label = args.scope.upper().replace("-", "_")
    output = REPO_ROOT / f"provenance/training/V100_{scope_label}_{args.stage.upper()}_{int(time.time())}.json"
    try:
        result = _run_ray(manifest, validation, plan, args)
    except Exception as error:
        failure = {
            "state": "ERROR",
            "stage": args.stage,
            "scope": args.scope,
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": validation["manifest_sha256"],
            "error_type": type(error).__name__,
            "error": str(error),
            "training_stage_requested": args.stage not in NON_TRAINING_STAGES,
            "training_execution_state": (
                "NOT_APPLICABLE" if args.stage in NON_TRAINING_STAGES else "UNKNOWN_MAY_HAVE_STARTED"
            ),
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        }
        _atomic_json(output, failure)
        print(json.dumps({**failure, "provenance_path": str(output)}, indent=2, sort_keys=True), file=sys.stderr)
        raise
    result["completed_at_utc"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    _atomic_json(output, result)
    print(json.dumps({**result, "provenance_path": str(output)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
