#!/usr/bin/env python3
"""Staged four-node launcher for VertiKV paper Ours on Marin 130M/300M/520M.

This driver reuses the already-audited Marin baseline model recipe, optimizer,
topology, data, Ray placement, JAX distributed setup, NCCL checks, and durable
checkpoint machinery from ``run_official_1x_v100_ray32.py``. It changes only
the model architecture by adding VertiKV components and binds every training
artifact to a separate VertiKV contract.
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import checkpoint_path

import argparse
import collections
import dataclasses
import datetime as dt
import functools
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(REPO_ROOT))

import run_official_1x_v100_ray32 as core  # noqa: E402


AUTHORIZATION_REL = Path(
    "training/authorizations/TRAIN_VERTIKV_130M_300M_520M_V100_4NODE_32GPU_20260901.json"
)
METHOD_CONTRACT_REL = Path("training/recipes/VERTIKV_OURS_MARIN_CONTRACT.json")
METHOD_SOURCE_RELS = (
    Path("vertikv_marin/__init__.py"),
    Path("vertikv_marin/model.py"),
    Path("vertikv_marin/optimizer.py"),
)
MODELS = ("130m", "300m", "520m")
ARCHITECTURE = "vertikv_ours"
LOSS_LOG_ROOT = checkpoint_path('official_1x_v100_fp16/vertikv_ours/logs')
SMOKE_LOSS_HARD_LIMIT = 20.0
SMOKE_LOSS_FINAL_LIMIT = 12.0
# The full run checkpoints on completed optimizer-update numbers instead of a
# wall-clock timer.  At the observed 520M throughput, 500 updates are roughly
# 7.8 hours; final-step force-save remains handled by _WaitAfterCheckpointHook.
FULL_CHECKPOINT_SAVE_INTERVAL_MINUTES: int | None = None
FULL_CHECKPOINT_EVERY_STEPS = 500
GPU_ALLOCATOR_520M = "cuda_async"
_LOSS_NUMBER_PATTERN = r"[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?"
_TRAIN_PROGRESS_LOSS_RE = re.compile(
    rf"\bProgress on:train\b.*\bpostfix:.*?\bloss=({_LOSS_NUMBER_PATTERN})"
)

# This is a controlled architecture comparison. Every parameter, including the
# newly added VertiKV parameters, follows the matching Marin baseline optimizer
# schedule. There is no gate-only LR override and no frozen parameter group.

BASELINE_CHECKPOINTS = {
    "130m": {
        "repo": "OptimizerStudy/adamw_130m_1",
        "revision": "3a0d8597d61243941aefa517ca691ed0e7ca0a4d",
        "weights_sha256": "7d34c4c00ee12480ededf9c92f7fd37078ca6ea5dfc6dcde683e2c8af382a0f2",
        "path": str(checkpoint_path('baselines/OptimizerStudy/adamw_130m_1')),
    },
    "300m": {
        "repo": "OptimizerStudy/adamw_300m_1",
        "revision": "56acfe1d5d42c406b3822b6616188e57685b6e1d",
        "weights_sha256": "66ddabb5396bd2db4874b078bd4494253b5da633d9d628f77f77a6fa73344101",
        "path": str(checkpoint_path('baselines/OptimizerStudy/adamw_300m_1')),
    },
    "520m": {
        "repo": "OptimizerStudy/adamw_520m_1",
        "revision": "65e935eb6521740a7b718f4df2200b754cbe5943",
        "weights_sha256": "b21fcafb8f3925d9fc4f511f44aa22344ee2224bf3d55d7630cd4dd4a2668b0b",
        "path": str(checkpoint_path('baselines/OptimizerStudy/adamw_520m_1')),
    },
}


_ORIGINAL_PLAN = core._plan
_ORIGINAL_EXPECTED_CONTRACT = core._expected_training_run_contract
_ORIGINAL_REQUIRE_TRAINING_GATES = core._require_training_gates
_ORIGINAL_PROBE_WORKER = core._probe_worker
_ORIGINAL_REQUIRE_STAGE_DEPENDENCIES = core._require_stage_dependencies
_ORIGINAL_CHECKPOINT_EVERY = core._checkpoint_every


def _training_progress_loss_values(log_text: str) -> list[float]:
    """Read only ordered progress metrics, excluding diagnostic ``loss=`` fields."""

    return [
        float(match.group(1))
        for line in log_text.splitlines()
        if (match := _TRAIN_PROGRESS_LOSS_RE.search(line)) is not None
    ]


def _method_checkpoint_root(
    manifest: dict[str, Any], scope: str, stage: str, *, model: str
) -> Path:
    official_130m_root = Path(manifest["storage"]["checkpoint_root"])
    root = official_130m_root.parent / ARCHITECTURE / model
    if scope == "all-32gpu":
        return root / stage
    return root / "validation" / scope / stage


def _plan_for_model(
    manifest: dict[str, Any], validation: dict[str, Any], args: argparse.Namespace, *, model: str
) -> dict[str, Any]:
    plan = _ORIGINAL_PLAN(manifest, validation, args)
    recipe = core._read_json(Path(manifest["storage"]["marin_root"]) / core.CONTRACT_REL)
    method = core._read_json(Path(manifest["storage"]["marin_root"]) / METHOD_CONTRACT_REL)
    official_global_batch = recipe["models"][model]["global_batch_sequences"]
    sequences_per_gpu = official_global_batch // core.EXPECTED_WORLD_SIZE
    if official_global_batch % core.EXPECTED_WORLD_SIZE:
        raise RuntimeError(
            f"official global batch {official_global_batch} is not divisible by "
            f"the fixed {core.EXPECTED_WORLD_SIZE}-GPU topology"
        )
    plan.update(
        {
            "model": model,
            "architecture": ARCHITECTURE,
            "method": "VertiKV paper Ours (user method E)",
            "official_total_steps": recipe["models"][model]["total_steps"],
            "official_32gpu_global_batch_sequences": official_global_batch,
            "global_batch_sequences": plan["world_size"] * sequences_per_gpu,
            "gradient_accumulation_steps": sequences_per_gpu,
            "vertikv_added_parameters": method["marin_scales"][model]["added_parameters"],
            "direct_32gpu": args.direct_32gpu,
            "worker_plugin": {
                "module": "run_vertikv_ours_v100_ray32",
                "kwargs": {"model": model},
                "runtime_env_vars": (
                    {"XLA_PYTHON_CLIENT_ALLOCATOR": GPU_ALLOCATOR_520M}
                    if model == "520m"
                    else {}
                ),
            },
        }
    )
    return plan


def _expected_contract_for_model(
    manifest: dict[str, Any],
    validation: dict[str, Any],
    plan: dict[str, Any],
    args: argparse.Namespace,
    gate_hashes: dict[str, Any],
    *,
    model: str,
) -> dict[str, Any]:
    expected = _ORIGINAL_EXPECTED_CONTRACT(manifest, validation, plan, args, gate_hashes)
    recipe = core._read_json(Path(manifest["storage"]["marin_root"]) / core.CONTRACT_REL)
    optimizer_reference_lr = recipe["models"][model]["learning_rate"]
    baseline = BASELINE_CHECKPOINTS[model]
    official_warmup = recipe["models"][model]["warmup_steps"]
    expected.update(
        {
            "model": model,
            "architecture": ARCHITECTURE,
            "method": "VertiKV paper Ours (user method E)",
            "run_id": f"vertikv-ours-{model}-v100-{args.scope}-{args.stage}",
            "official_optimizer_warmup_steps": official_warmup,
            "effective_optimizer_warmup_steps": official_warmup,
            "optimizer_schedule_train_steps": recipe["models"][model]["total_steps"],
            "initialization": "random_from_marin_baseline_model_config",
            "backbone_frozen": False,
            "backbone_peak_learning_rate": optimizer_reference_lr,
            "optimizer_reference_peak_learning_rate": optimizer_reference_lr,
            "trainable_parameter_scope": "all_model_parameters",
            "baseline_checkpoint_repo": baseline["repo"],
            "baseline_checkpoint_revision": baseline["revision"],
            "baseline_checkpoint_weights_sha256": baseline["weights_sha256"],
            "baseline_checkpoint_path": baseline["path"],
            "gate_projection_peak_learning_rate": optimizer_reference_lr,
            "retention_logit_peak_learning_rate": optimizer_reference_lr,
            "gate_projection_lr_multiplier": 1.0,
            "retention_logit_lr_multiplier": 1.0,
            "smoke_loss_hard_limit": SMOKE_LOSS_HARD_LIMIT,
            "smoke_loss_final_limit": SMOKE_LOSS_FINAL_LIMIT,
            "direct_32gpu": args.direct_32gpu,
        }
    )
    if model == "520m":
        expected["gpu_allocator"] = GPU_ALLOCATOR_520M
    if args.stage == "full":
        expected.update(
            {
                "checkpoint_save_interval_minutes": FULL_CHECKPOINT_SAVE_INTERVAL_MINUTES,
                "checkpoint_keep_every_steps": FULL_CHECKPOINT_EVERY_STEPS,
            }
        )
    return expected


def _method_checkpoint_every(stage: str) -> int | None:
    if stage == "full":
        return FULL_CHECKPOINT_EVERY_STEPS
    return _ORIGINAL_CHECKPOINT_EVERY(stage)


def _method_checkpoint_save_interval(stage: str) -> dt.timedelta | None:
    if stage == "full":
        if FULL_CHECKPOINT_SAVE_INTERVAL_MINUTES is None:
            return None
        return dt.timedelta(minutes=FULL_CHECKPOINT_SAVE_INTERVAL_MINUTES)
    return dt.timedelta(minutes=15)


def _require_stage_dependencies_for_model(
    manifest: dict[str, Any], validation: dict[str, Any], args: argparse.Namespace
) -> list[dict[str, Any]]:
    """Keep infrastructure gates while allowing an explicitly direct 32-GPU train path."""

    if not args.direct_32gpu:
        return _ORIGINAL_REQUIRE_STAGE_DEPENDENCIES(manifest, validation, args)
    if args.scope != "all-32gpu":
        raise RuntimeError("--direct-32gpu requires --scope all-32gpu")

    root = Path(manifest["storage"]["marin_root"])
    evidence: list[dict[str, Any]] = []
    if args.stage != "preflight":
        evidence.extend(core._require_private_network_evidence(manifest, validation, args.scope))
    if args.stage == "collective":
        nontraining_requirements = [(args.scope, "preflight")]
    elif args.stage == "checkpoint_io":
        nontraining_requirements = [(args.scope, "preflight"), (args.scope, "collective")]
    elif args.stage != "preflight":
        nontraining_requirements = [
            (args.scope, "preflight"),
            (args.scope, "collective"),
            (args.scope, "checkpoint_io"),
        ]
    else:
        nontraining_requirements = []
    evidence.extend(
        core._latest_nontraining_evidence(root, validation, scope, stage)
        for scope, stage in nontraining_requirements
    )

    if args.stage == "smoke100":
        evidence.append(core._completed_training_evidence(
            manifest, validation, "all-32gpu", "smoke10", args
        ))
    elif args.stage == "full" and not getattr(args, "bypass_smoke_gates", False):
        evidence.extend(
            core._completed_training_evidence(manifest, validation, "all-32gpu", stage, args)
            for stage in ("smoke10", "smoke100")
        )
    return evidence


def _completed_training_evidence_for_model(
    manifest: dict[str, Any],
    validation: dict[str, Any],
    scope: str,
    stage: str,
    args: argparse.Namespace,
    *,
    model: str,
) -> dict[str, Any]:
    checkpoint_root = core._stage_checkpoint_root(manifest, scope, stage)
    progress = core._checkpoint_progress(checkpoint_root, core.STAGE_STEPS[stage])
    if progress["final"] is None:
        raise RuntimeError(f"required completed VertiKV training stage is missing: {model}/{scope}/{stage}")
    contract_path = checkpoint_root / "RUN_CONTRACT.json"
    contract = core._read_json(contract_path)
    recipe = core._read_json(Path(manifest["storage"]["marin_root"]) / core.CONTRACT_REL)
    optimizer_reference_lr = recipe["models"][model]["learning_rate"]
    baseline = BASELINE_CHECKPOINTS[model]
    expected_fields = {
        "schema_version": 1,
        "model": model,
        "architecture": ARCHITECTURE,
        "stage": stage,
        "scope": scope,
        "manifest_sha256": validation["manifest_sha256"],
        "source_commit": manifest["environment"]["source_commit"],
        "world_size": len(core.SCOPE_GLOBAL_RANKS[scope]),
        "precision": args.precision,
        "attention_backend": args.attention_backend,
        "flash_block_size": args.flash_block_size if args.attention_backend == "jax_flash" else None,
        "initialization": "random_from_marin_baseline_model_config",
        "backbone_frozen": False,
        "backbone_peak_learning_rate": optimizer_reference_lr,
        "optimizer_reference_peak_learning_rate": optimizer_reference_lr,
        "trainable_parameter_scope": "all_model_parameters",
        "baseline_checkpoint_repo": baseline["repo"],
        "baseline_checkpoint_revision": baseline["revision"],
        "baseline_checkpoint_weights_sha256": baseline["weights_sha256"],
        "baseline_checkpoint_path": baseline["path"],
        "effective_optimizer_warmup_steps": recipe["models"][model]["warmup_steps"],
        "optimizer_schedule_train_steps": recipe["models"][model]["total_steps"],
        "gate_projection_peak_learning_rate": optimizer_reference_lr,
        "retention_logit_peak_learning_rate": optimizer_reference_lr,
        "gate_projection_lr_multiplier": 1.0,
        "retention_logit_lr_multiplier": 1.0,
        "smoke_loss_hard_limit": SMOKE_LOSS_HARD_LIMIT,
        "smoke_loss_final_limit": SMOKE_LOSS_FINAL_LIMIT,
        "direct_32gpu": args.direct_32gpu,
    }
    if model == "520m":
        expected_fields["gpu_allocator"] = GPU_ALLOCATOR_520M
    failures = [
        f"{field}={contract.get(field)!r}, expected {expected!r}"
        for field, expected in expected_fields.items()
        if contract.get(field) != expected
    ]
    if failures:
        raise RuntimeError(f"completed VertiKV contract is incompatible at {contract_path}: " + "; ".join(failures))
    evidence = {
        "kind": "completed_training_stage",
        "model": model,
        "architecture": ARCHITECTURE,
        "scope": scope,
        "stage": stage,
        "contract_path": str(contract_path),
        "contract_sha256": core._sha256_file(contract_path),
        "checkpoint": progress["final"],
    }
    loss_log_root = Path(manifest["storage"]["checkpoint_root"]).parent / ARCHITECTURE / "logs"
    loss_log = loss_log_root / f"{model}_{scope}_{stage}.log"
    try:
        loss_values = _training_progress_loss_values(loss_log.read_text())
    except OSError as error:
        raise RuntimeError(f"cannot read required smoke loss log {loss_log}: {error}") from error
    if not loss_values and stage == "smoke10":
        # The progress logger flushes metrics roughly once per minute.  After
        # compilation, ten updates can finish inside that window.  smoke100 is
        # the mandatory quantitative gate and always runs long enough to emit
        # multiple loss observations.
        evidence["loss_gate"] = {
            "path": str(loss_log),
            "sha256": core._sha256_file(loss_log),
            "observations": 0,
            "state": "DEFERRED_TO_SMOKE100",
        }
        return evidence
    if not loss_values or not all(math.isfinite(value) for value in loss_values):
        raise RuntimeError(f"missing or non-finite loss in completed smoke log: {loss_log}")
    loss_evidence = {
        "path": str(loss_log),
        "sha256": core._sha256_file(loss_log),
        "observations": len(loss_values),
        "first": loss_values[0],
        "last": loss_values[-1],
        "maximum": max(loss_values),
        "hard_limit": SMOKE_LOSS_HARD_LIMIT,
        "final_limit": SMOKE_LOSS_FINAL_LIMIT,
    }
    if loss_evidence["maximum"] > SMOKE_LOSS_HARD_LIMIT or loss_evidence["last"] > SMOKE_LOSS_FINAL_LIMIT:
        raise RuntimeError(
            "smoke loss gate failed: "
            f"max={loss_evidence['maximum']:.6g} (limit {SMOKE_LOSS_HARD_LIMIT}), "
            f"last={loss_evidence['last']:.6g} (limit {SMOKE_LOSS_FINAL_LIMIT}), log={loss_log}"
        )
    evidence["loss_gate"] = loss_evidence
    return evidence


def _require_training_gates_for_model(root: Path, *, model: str) -> dict[str, Any]:
    # Retain every previously audited Marin baseline/data/runtime gate.  Replace
    # only the narrower old authorization with the explicit 130M/300M/520M
    # VertiKV training+evaluation authorization.
    hashes = _ORIGINAL_REQUIRE_TRAINING_GATES(root)
    authorization_path = root / AUTHORIZATION_REL
    authorization = core._read_json(authorization_path)
    failures = []
    scope = authorization.get("scope", {})
    if authorization.get("training_authorized") is not True:
        failures.append("VertiKV training is not authorized")
    if authorization.get("model_evaluation_authorized") is not True:
        failures.append("VertiKV downstream evaluation is not authorized")
    if model not in scope.get("models", []):
        failures.append(f"model {model!r} is not in the VertiKV authorization")
    if scope.get("architectures") != [ARCHITECTURE]:
        failures.append("VertiKV architecture authorization mismatch")
    if scope.get("gpu_count") != core.EXPECTED_WORLD_SIZE:
        failures.append("VertiKV authorization GPU count is not 32")
    if scope.get("node_gpu_allocation") != core.EXPECTED_SLOTS:
        failures.append("VertiKV authorization node allocation mismatch")

    method_path = root / METHOD_CONTRACT_REL
    method = core._read_json(method_path)
    if method.get("schema_version") != 1 or model not in method.get("marin_scales", {}):
        failures.append("VertiKV method contract is missing the requested Marin scale")
    baseline = BASELINE_CHECKPOINTS[model]
    baseline_root = Path(baseline["path"])
    baseline_config_path = baseline_root / "config.json"
    baseline_weights_path = baseline_root / "model.safetensors"
    try:
        baseline_config = core._read_json(baseline_config_path)
    except (OSError, json.JSONDecodeError) as error:
        baseline_config = {}
        failures.append(f"cannot read pinned Marin baseline config: {error}")
    scale = method.get("marin_scales", {}).get(model, {})
    expected_baseline_shape = {
        "hidden_size": scale.get("hidden_dimension"),
        "num_hidden_layers": scale.get("layers"),
        "num_attention_heads": scale.get("attention_heads"),
        "num_key_value_heads": scale.get("kv_heads"),
    }
    for field, expected in expected_baseline_shape.items():
        if baseline_config.get(field) != expected:
            failures.append(
                f"pinned Marin baseline {field}={baseline_config.get(field)!r}, expected {expected!r}"
            )
    if not baseline_weights_path.is_file() or baseline_weights_path.stat().st_size < 100_000_000:
        failures.append(f"pinned Marin baseline weights are missing or incomplete: {baseline_weights_path}")
        baseline_weights_sha256 = None
    else:
        baseline_weights_sha256 = core._sha256_file(baseline_weights_path)
        if baseline_weights_sha256 != baseline["weights_sha256"]:
            failures.append(
                "pinned Marin baseline weights SHA-256 mismatch: "
                f"{baseline_weights_sha256}, expected {baseline['weights_sha256']}"
            )
    source_hashes = {}
    for relative in METHOD_SOURCE_RELS:
        path = root / relative
        try:
            source_hashes[str(relative)] = core._sha256_file(path)
        except OSError as error:
            failures.append(f"cannot hash VertiKV source {relative}: {error}")
    if failures:
        raise RuntimeError("VertiKV training gates failed: " + "; ".join(failures))
    hashes["authorization_sha256"] = core._sha256_file(authorization_path)
    hashes["vertikv_method_contract_sha256"] = core._sha256_file(method_path)
    hashes["vertikv_source_sha256"] = source_hashes
    hashes["baseline_checkpoint"] = {
        "repo": baseline["repo"],
        "revision": baseline["revision"],
        "path": baseline["path"],
        "config_sha256": core._sha256_file(baseline_config_path),
        "weights_sha256": baseline_weights_sha256,
        "weights_size_bytes": baseline_weights_path.stat().st_size,
    }
    return hashes


def _probe_worker_with_method(
    rank_spec: dict[str, Any],
    manifest: dict[str, Any],
    *,
    require_training_paths: bool,
    expected_sources: dict[str, str],
    expected_contract_sha256: str,
    expected_gpu_allocator: str | None,
) -> dict[str, Any]:
    result = _ORIGINAL_PROBE_WORKER(
        rank_spec, manifest, require_training_paths=require_training_paths
    )
    if not require_training_paths:
        return result
    root = Path(manifest["storage"]["marin_root"])
    failures = list(result.get("failures", []))
    actual_gpu_allocator = os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR")
    if actual_gpu_allocator != expected_gpu_allocator:
        failures.append(
            f"GPU allocator={actual_gpu_allocator!r}, expected {expected_gpu_allocator!r}"
        )
    observed = {}
    for relative, expected in expected_sources.items():
        path = root / relative
        try:
            actual = core._sha256_file(path)
        except OSError as error:
            failures.append(f"cannot hash VertiKV source {relative}: {error}")
            continue
        observed[relative] = actual
        if actual != expected:
            failures.append(f"VertiKV source hash mismatch: {relative}")
    method_path = root / METHOD_CONTRACT_REL
    try:
        method_sha = core._sha256_file(method_path)
    except OSError as error:
        method_sha = None
        failures.append(f"cannot hash VertiKV method contract: {error}")
    if method_sha != expected_contract_sha256:
        failures.append("VertiKV method contract hash mismatch")
    result["vertikv_source_sha256"] = observed
    result["vertikv_method_contract_sha256"] = method_sha
    result["gpu_allocator"] = actual_gpu_allocator
    result["failures"] = failures
    result["state"] = "READY" if not failures else "ERROR"
    return result


def _build_train_config_for_model(
    rank_spec: dict[str, Any],
    manifest: dict[str, Any],
    run_options: dict[str, Any],
    *,
    model: str,
) -> Any:
    root = Path(manifest["storage"]["marin_root"])
    source = root / core.RUNTIME_SOURCE_REL
    for path in (root, source):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import jmp
    from levanter.callbacks import Callback
    from levanter.checkpoint import CheckpointerConfig
    from levanter.data.text import LMMixtureDatasetConfig, TextLmDatasetFormat
    from levanter.distributed import DistributedConfig, RayConfig
    from levanter.layers.attention import AttentionBackend
    from levanter.tracker.tracker import NoopConfig
    from experiments.optimizer_sweep.defaults import default_train
    from experiments.simple_train_config import SimpleTrainConfig
    from marin.optimizer_sweep.models import map_tag_to_model
    from marin.processing.tokenize import TokenizeConfig, step_to_lm_mixture_component
    from marin.resources import GpuConfig
    from vertikv_marin import VertiKVAdamConfig, VertiKVLlamaConfig

    class SynchronousCheckpointHook(core._WaitAfterCheckpointHook, Callback):
        pass

    class SynchronousCheckpointConfig(CheckpointerConfig):
        def create(self, run_id: str) -> core._WaitAfterCheckpointHook:
            return SynchronousCheckpointHook(super().create(run_id), run_options["steps"])

    official = core._read_json(root / core.CONTRACT_REL)
    model_contract = official["models"][model]
    tokenizer = root / core.TOKENIZER_REL
    tokenized_root = Path(manifest["storage"]["tokenized_root"])
    raw_root = root / core.RAW_VIEW_REL
    components = {
        "dclm_baseline": TokenizeConfig(
            train_paths=[str(raw_root / "dclm_baseline")],
            validation_paths=[],
            cache_path=str(tokenized_root / core.COMPONENT_CACHE_SUFFIXES["dclm_baseline"]),
            tokenizer=str(tokenizer),
        ),
        "starcoderdata": TokenizeConfig(
            train_paths=[str(raw_root / "starcoderdata")],
            validation_paths=[],
            cache_path=str(tokenized_root / core.COMPONENT_CACHE_SUFFIXES["starcoderdata"]),
            tokenizer=str(tokenizer),
            format=TextLmDatasetFormat(text_key="content"),
        ),
        "proofpile_2": TokenizeConfig(
            train_paths=[str(raw_root / "proofpile_2")],
            validation_paths=[],
            cache_path=str(tokenized_root / core.COMPONENT_CACHE_SUFFIXES["proofpile_2"]),
            tokenizer=str(tokenizer),
        ),
    }
    mixture = LMMixtureDatasetConfig(
        configs={
            name: step_to_lm_mixture_component(component, include_raw_paths=False)
            for name, component in components.items()
        },
        train_weights=official["shared"]["data_mixture_weights"],
        tokenizer=str(tokenizer),
        cache_dir=None,
        shuffle=True,
    )

    optimizer_config = VertiKVAdamConfig(
        learning_rate=model_contract["learning_rate"],
        weight_decay=model_contract["weight_decay"],
        beta1=official["shared"]["beta1"],
        beta2=official["shared"]["beta2"],
        epsilon=model_contract["epsilon"],
        max_grad_norm=official["shared"]["max_gradient_norm"],
        warmup=model_contract["warmup_steps"],
        min_lr_ratio=0,
        nesterov=official["shared"]["nesterov"],
        schedule_train_steps=model_contract["total_steps"],
    )
    baseline_model = map_tag_to_model[model]
    config_values = {
        field.name: getattr(baseline_model, field.name)
        for field in dataclasses.fields(VertiKVLlamaConfig)
        if hasattr(baseline_model, field.name)
    }
    model_config = VertiKVLlamaConfig(**config_values)
    model_config = dataclasses.replace(
        model_config,
        reference_checkpoint=None,
        tokenizer=str(tokenizer),
        attn_backend=(
            AttentionBackend.JAX_FLASH
            if run_options["attention_backend"] == "jax_flash"
            else AttentionBackend.VANILLA
        ),
        flash_attention_block_size=(
            run_options["flash_block_size"]
            if run_options["attention_backend"] == "jax_flash"
            else None
        ),
    )
    run_id = f"vertikv-ours-{model}-v100-{run_options['scope']}-{run_options['stage']}"
    simple = SimpleTrainConfig(
        resources=GpuConfig(gpu_count=1),
        steps_per_eval=max(run_options["steps"] + 1, 1000),
        steps_per_hf_export=-1,
        steps_per_export=run_options["checkpoint_every"],
        num_train_steps=run_options["steps"],
        train_batch_size=run_options["global_batch_sequences"],
        learning_rate=model_contract["learning_rate"],
        optimizer_config=optimizer_config,
    )
    step = default_train(
        name=run_id,
        tokenized=mixture,
        model_config=model_config,
        train_config=simple,
        tags=("vertikv", "paper-ours", model, "official-subset-v1", "adamw", "v100", run_options["scope"]),
        use_default_validation=False,
        eval_harness_tasks=[],
        override_output_path=None,
    )
    base = step.config.train_config
    checkpoint_path = _method_checkpoint_root(
        manifest, run_options["scope"], run_options["stage"], model=model
    )
    precision_policy = {
        "fp16": "p=f32,c=f16",
        "bf16": "p=f32,c=bfloat16",
        "fp32": "f32",
    }[run_options["precision"]]
    trainer = dataclasses.replace(
        base.trainer,
        id=run_id,
        tracker=NoopConfig(),
        log_dir=(
            root
            / "training/logs/v100_vertikv"
            / model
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
            save_interval=_method_checkpoint_save_interval(run_options["stage"]),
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
    final_config = dataclasses.replace(
        base,
        trainer=trainer,
        model=model_config,
        hf_save_path=None,
        hf_upload=None,
        initialize_from_hf=None,
        initialize_from_checkpoint_path=None,
    )
    if not isinstance(final_config.model, VertiKVLlamaConfig):
        raise RuntimeError(f"worker built unexpected model type: {type(final_config.model).__name__}")
    actual_checkpoint_root = Path(final_config.trainer.checkpointer.base_path)
    if actual_checkpoint_root != checkpoint_path:
        raise RuntimeError(
            f"worker checkpoint binding mismatch: {actual_checkpoint_root}, expected {checkpoint_path}"
        )
    return final_config


def worker_probe(
    rank_spec: dict[str, Any],
    manifest: dict[str, Any],
    *,
    require_training_paths: bool,
    model: str,
) -> dict[str, Any]:
    """Ray-worker probe entry point named by the serialized launch plan."""

    root = Path(manifest["storage"]["marin_root"])
    expected_sources = {
        str(relative): core._sha256_file(root / relative) for relative in METHOD_SOURCE_RELS
    }
    return _probe_worker_with_method(
        rank_spec,
        manifest,
        require_training_paths=require_training_paths,
        expected_sources=expected_sources,
        expected_contract_sha256=core._sha256_file(root / METHOD_CONTRACT_REL),
        expected_gpu_allocator=(GPU_ALLOCATOR_520M if model == "520m" else None),
    )


def worker_build_train_config(
    rank_spec: dict[str, Any],
    manifest: dict[str, Any],
    run_options: dict[str, Any],
    *,
    model: str,
) -> Any:
    """Ray-worker config entry point named by the serialized launch plan."""

    return _build_train_config_for_model(rank_spec, manifest, run_options, model=model)


def worker_stage_checkpoint_root(
    manifest: dict[str, Any], scope: str, stage: str, *, model: str
) -> str:
    """Ray-worker checkpoint entry point named by the serialized launch plan."""

    return str(_method_checkpoint_root(manifest, scope, stage, model=model))


def _install_model_bindings(root: Path, model: str) -> None:
    official = core._read_json(root / core.CONTRACT_REL)
    core.STAGE_STEPS = {
        "smoke10": 10,
        "smoke100": 100,
        "full": official["models"][model]["total_steps"],
    }
    stage_root = functools.partial(_method_checkpoint_root, model=model)
    core._stage_checkpoint_root = stage_root
    core._plan = functools.partial(_plan_for_model, model=model)
    core._expected_training_run_contract = functools.partial(
        _expected_contract_for_model, model=model
    )
    core._completed_training_evidence = functools.partial(
        _completed_training_evidence_for_model, model=model
    )
    core._require_training_gates = functools.partial(
        _require_training_gates_for_model, model=model
    )
    core._require_stage_dependencies = _require_stage_dependencies_for_model
    expected_sources = {
        str(relative): core._sha256_file(root / relative) for relative in METHOD_SOURCE_RELS
    }
    expected_contract = core._sha256_file(root / METHOD_CONTRACT_REL)
    core._probe_worker = functools.partial(
        _probe_worker_with_method,
        expected_sources=expected_sources,
        expected_contract_sha256=expected_contract,
        expected_gpu_allocator=(GPU_ALLOCATOR_520M if model == "520m" else None),
    )
    core._build_train_config = functools.partial(_build_train_config_for_model, model=model)
    core._checkpoint_every = _method_checkpoint_every


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VertiKV paper-Ours staged Ray/JAX launcher for the fixed 32xV100 Marin topology."
    )
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--manifest", type=Path, default=core.DEFAULT_MANIFEST)
    parser.add_argument("--stage", choices=("smoke10", "smoke100", "full"), default="smoke10")
    parser.add_argument("--scope", choices=tuple(core.SCOPE_GLOBAL_RANKS), default="all-32gpu")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument(
        "--checkpoint-root-override",
        type=Path,
        help="Use an isolated shared checkpoint root without changing the audited cluster manifest.",
    )
    parser.add_argument("--attention-backend", choices=("auto", "jax_flash", "vanilla"), default="auto")
    parser.add_argument("--flash-block-size", type=int, choices=(256, 512, 1024), default=512)
    parser.add_argument("--ray-address", default="auto")
    parser.add_argument("--placement-timeout", type=int, default=300)
    parser.add_argument("--checkpoint-wait-seconds", type=int, default=3600)
    parser.add_argument(
        "--first-step-timeout-seconds",
        type=int,
        default=900,
        help="abort the training gang if the first JIT step does not finish in this time",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-full-run", action="store_true")
    parser.add_argument(
        "--bypass-smoke-gates",
        action="store_true",
        help="allow an explicitly confirmed full run without completed smoke checkpoints",
    )
    parser.add_argument(
        "--direct-32gpu",
        action="store_true",
        help="skip smaller training scopes after the fixed 32-GPU infrastructure gates",
    )
    # Kept for compatibility with the audited core plan object.
    parser.add_argument("--collective-mib", type=int, default=256)
    parser.add_argument("--collective-warmup", type=int, default=2)
    parser.add_argument("--collective-iterations", type=int, default=5)
    parser.add_argument("--checkpoint-probe-mib", type=int, default=16)
    parser.add_argument("--allow-example", action="store_true")
    args = parser.parse_args()
    if args.execute and args.allow_example:
        parser.error("--allow-example cannot be combined with --execute")
    if args.direct_32gpu and args.scope != "all-32gpu":
        parser.error("--direct-32gpu requires --scope all-32gpu")
    if args.stage == "full" and args.scope != "all-32gpu":
        parser.error("--stage full is allowed only with --scope all-32gpu")
    if args.execute and args.stage == "full" and not args.confirm_full_run:
        parser.error("--execute --stage full also requires --confirm-full-run")
    if args.confirm_full_run and (not args.execute or args.stage != "full"):
        parser.error("--confirm-full-run is valid only with --execute --stage full")
    if args.bypass_smoke_gates and (not args.confirm_full_run or args.stage != "full"):
        parser.error("--bypass-smoke-gates requires --execute --stage full --confirm-full-run")
    if args.first_step_timeout_seconds < 60 or args.first_step_timeout_seconds > 3600:
        parser.error("--first-step-timeout-seconds must be between 60 and 3600")
    return args


def main() -> int:
    args = _parse_args()
    manifest, validation = core._load_and_validate_manifest(
        args.manifest, allow_example=args.allow_example
    )
    if args.checkpoint_root_override is not None:
        checkpoint_root = args.checkpoint_root_override.resolve()
        manifest = {
            **manifest,
            "storage": {**manifest["storage"], "checkpoint_root": str(checkpoint_root)},
        }
        if args.execute:
            checkpoint_root.mkdir(parents=True, exist_ok=True)
    root = Path(manifest["storage"]["marin_root"])
    _install_model_bindings(root, args.model)
    if args.execute:
        effective_backend, effective_block, _ = core._resolve_attention_gate(
            root,
            manifest["environment"],
            args.attention_backend,
            args.flash_block_size,
        )
        args.attention_backend = effective_backend
        if effective_block is not None:
            args.flash_block_size = effective_block
    plan = core._plan(manifest, validation, args)
    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    scope_label = args.scope.upper().replace("-", "_")
    output = REPO_ROOT / (
        f"provenance/training/V100_VERTIKV_{args.model.upper()}_"
        f"{scope_label}_{args.stage.upper()}_{int(time.time())}.json"
    )
    try:
        result = core._run_ray(manifest, validation, plan, args)
    except Exception as error:
        failure = {
            "state": "ERROR",
            "architecture": ARCHITECTURE,
            "model": args.model,
            "stage": args.stage,
            "scope": args.scope,
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": validation["manifest_sha256"],
            "error_type": type(error).__name__,
            "error": str(error),
            "training_execution_state": "UNKNOWN_MAY_HAVE_STARTED",
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        }
        core._atomic_json(output, failure)
        print(json.dumps({**failure, "provenance_path": str(output)}, indent=2, sort_keys=True), file=sys.stderr)
        raise
    if args.stage not in core.NON_TRAINING_STAGES and result.get("state") in {
        "TRAIN_RETURNED_SUCCESS",
        "TRAIN_ALREADY_COMPLETE",
    }:
        checkpoint_root = _method_checkpoint_root(
            manifest, args.scope, args.stage, model=args.model
        )
        contract_path = checkpoint_root / "RUN_CONTRACT.json"
        expected_contract = core._expected_training_run_contract(
            manifest, validation, plan, args, result["gate_hashes"]
        )
        if contract_path.is_file():
            if core._read_json(contract_path) != expected_contract:
                raise RuntimeError(f"post-training run contract mismatch: {contract_path}")
            contract_state = "VERIFIED_AFTER_CHECKPOINT_COMMIT"
        else:
            # Some TensorStore/checkpointer versions remove unknown siblings
            # while committing the first step directory. Restore only the
            # already-validated deterministic contract after a successful run.
            core._atomic_json(contract_path, expected_contract)
            contract_state = "RESTORED_AFTER_CHECKPOINT_COMMIT"
        result["run_contract"] = {
            "state": contract_state,
            "path": str(contract_path),
            "sha256": core._sha256_file(contract_path),
        }
    result.update(
        {
            "architecture": ARCHITECTURE,
            "model": args.model,
            "method": "VertiKV paper Ours (user method E)",
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        }
    )
    core._atomic_json(output, result)
    print(json.dumps({**result, "provenance_path": str(output)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
