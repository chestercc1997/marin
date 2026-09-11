#!/usr/bin/env python3
"""Run one native Marin optimizer-paper AdamW model on eight local GPUs.

Training settings are taken from the audited official 1x contract.  The only
data adaptation is the user-authorized pinned official-shard subset, which has
its own token-count and hash gates.  Paloma and downstream model evaluation
remain disabled and can be run later without changing the training updates.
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


ROOT = repo_path()
SOURCE = ROOT / "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime"
CONTRACT_PATH = ROOT / "training/recipes/OFFICIAL_1X_CONTRACTS.json"
TOKENIZATION = ROOT / "provenance/NATIVE_TOKENIZATION_VERIFICATION.json"
ENV_ISOLATION = ROOT / "provenance/env/INSTALLED_ENVIRONMENT_ISOLATION.json"
ENV_STATUS = ROOT / "provenance/env_status/marin-97cfef-cuda12.status.tsv"
AUTHORIZATION = ROOT / "training/authorizations/TRAIN_300_520_8GPU_20260812.json"
DATA_GATE = ROOT / "data/manifests/TRAINING_DATA_GATE_20260810.json"
RUNTIME_CONTRACT = ROOT / "provenance/OFFICIAL_1X_RUNTIME_CONTRACT_VERIFICATION.json"
TOKENIZER = ROOT / "data/tokenizer/llama3_1_8b"
TOKENIZED_BASE = ROOT / "data/tokenized/official_1p2b_1x_subset_v1"
RUN_BASE = ROOT / "training/runs/official_1x_adamw_subset_v1"
GPU_COUNT = 8
PER_DEVICE_PARALLELISM = 1


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_status(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, separator, value = line.partition("\t")
            if separator:
                result[key] = value
    return result


def verified_environment_ready(status: dict[str, str]) -> bool:
    return (
        status.get("state") == "READY"
        and status.get("source_commit") == "97cfef3590679c41908f5b9432d853b0228aac8c"
        and status.get("uv_sync_dry_run_exit_code") == "0"
        and status.get("uv_sync_pending_changes") == "0"
        and status.get("uv_pip_check_exit_code") == "0"
        and status.get("probe_exit_code") == "0"
        and bool(status.get("uv_lock_sha256"))
        and bool(status.get("pyproject_sha256"))
    )


def require_ready(model_size: str) -> tuple[dict, dict]:
    contract = read_json(CONTRACT_PATH)
    tokenization = read_json(TOKENIZATION)
    environment = read_json(ENV_ISOLATION)
    environment_status = read_status(ENV_STATUS)
    authorization = read_json(AUTHORIZATION)
    data_gate = read_json(DATA_GATE)
    runtime_contract = read_json(RUNTIME_CONTRACT)
    failures = []
    if model_size not in contract.get("models", {}):
        failures.append(f"model absent from official contract: {model_size}")
    if runtime_contract.get("strict_contract_ok") is not True:
        failures.append(f"runtime contract={runtime_contract.get('state', 'MISSING')}")
    if runtime_contract.get("launcher_import_audit", {}).get("ok") is not True:
        failures.append("runtime launcher import audit is not READY")
    if tokenization.get("state") != "READY" or tokenization.get("failures"):
        failures.append(f"native tokenization state={tokenization.get('state', 'MISSING')}")
    if tokenization.get("source_commit") != "97cfef3590679c41908f5b9432d853b0228aac8c":
        failures.append("native tokenization source commit mismatch")
    components = tokenization.get("components", {})
    if set(components) != {"dclm_baseline", "starcoderdata", "proofpile_2"}:
        failures.append(f"native tokenization component set mismatch: {sorted(components)}")
    for name in ("dclm_baseline", "starcoderdata", "proofpile_2"):
        component = components.get(name, {})
        if component.get("token_count_ready") is not True:
            failures.append(f"token count gate not READY: {name}")
    if not verified_environment_ready(environment_status):
        failures.append(f"independent environment status={environment_status.get('state', 'MISSING')}")
    if (
        environment.get("state") != "READY_INSTALLED_ENVIRONMENT_ISOLATED"
        or environment.get("source_commit")
        != "97cfef3590679c41908f5b9432d853b0228aac8c"
        or environment.get("scan_performed") is not True
        or environment.get("failures")
    ):
        failures.append(f"installed environment isolation={environment.get('state', 'MISSING')}")
    if (
        data_gate.get("strict_training_allowed") is not True
        or data_gate.get("official_subset_training_allowed") is not True
        or data_gate.get("native_tokenized_artifacts_ready") is not True
        or data_gate.get("blocking_components")
    ):
        failures.append(f"training data gate={data_gate.get('gate', 'MISSING')}")
    if authorization.get("training_authorized") is not True:
        failures.append("training authorization missing")
    if model_size not in authorization.get("scope", {}).get("models", []):
        failures.append(f"model not authorized: {model_size}")
    if authorization.get("scope", {}).get("models") != ["300m", "520m"]:
        failures.append("authorized model order mismatch")
    if authorization.get("scope", {}).get("gpu_count") != 8:
        failures.append("authorized GPU count mismatch")
    if authorization.get("model_evaluation_authorized") is not False:
        failures.append("this entrypoint requires model evaluation to remain disabled")
    if failures:
        raise RuntimeError("; ".join(failures))
    return contract, tokenization


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", required=True, choices=("130m", "300m", "520m"))
    parser.add_argument("--executor-dry-run", action="store_true")
    args = parser.parse_args()
    contract, tokenization = require_ready(args.model_size)
    model_contract = contract["models"][args.model_size]

    os.environ["MARIN_PREFIX"] = str(ROOT)
    os.environ["PYTHONPATH"] = str(SOURCE)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    os.environ["WANDB_MODE"] = "offline"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    import sys

    sys.path.insert(0, str(SOURCE))
    from levanter.data.text import LMMixtureDatasetConfig, TextLmDatasetFormat
    from experiments.simple_train_config import SimpleTrainConfig
    from marin.execution.executor import ExecutorMainConfig, executor_main
    from marin.optimizer_sweep.config import map_tag_to_config
    from marin.optimizer_sweep.models import map_tag_to_model
    from marin.processing.tokenize import TokenizeConfig, step_to_lm_mixture_component
    from marin.resources import GpuConfig
    from experiments.optimizer_sweep.defaults import default_train

    components = {
        "dclm_baseline": TokenizeConfig(
            train_paths=[str(ROOT / "data/views/official_1p2b_1x_subset_v1/dclm_baseline")],
            validation_paths=[],
            cache_path=str(TOKENIZED_BASE / "dclm_baseline-0206f1"),
            tokenizer=str(TOKENIZER),
        ),
        "starcoderdata": TokenizeConfig(
            train_paths=[str(ROOT / "data/views/official_1p2b_1x_subset_v1/starcoderdata")],
            validation_paths=[],
            cache_path=str(TOKENIZED_BASE / "starcoderdata-12f018"),
            tokenizer=str(TOKENIZER),
            format=TextLmDatasetFormat(text_key="content"),
        ),
        "proofpile_2": TokenizeConfig(
            train_paths=[str(ROOT / "data/views/official_1p2b_1x_subset_v1/proofpile_2")],
            validation_paths=[],
            cache_path=str(TOKENIZED_BASE / "proofpile_2-4a35c7"),
            tokenizer=str(TOKENIZER),
        ),
    }
    # This pinned Marin revision advertises TokenizeConfig support in
    # lm_mixture_data_config(), but its tokenizer check unconditionally reads
    # ExecutorStep.config. Build the equivalent Levanter config directly for
    # these already-materialized, hard-coded caches.
    tokenizers = {component.tokenizer for component in components.values()}
    if tokenizers != {str(TOKENIZER)}:
        raise RuntimeError(f"Mixture tokenizer mismatch: {sorted(tokenizers)}")
    mixture = LMMixtureDatasetConfig(
        configs={
            name: step_to_lm_mixture_component(component, include_raw_paths=True)
            for name, component in components.items()
        },
        train_weights=contract["shared"]["data_mixture_weights"],
        tokenizer=str(TOKENIZER),
        cache_dir=None,
        shuffle=True,
    )

    final_config = {
        "train_batch_size": model_contract["global_batch_sequences"],
        "learning_rate": model_contract["learning_rate"],
        "weight_decay": model_contract["weight_decay"],
        "beta1": contract["shared"]["beta1"],
        "beta2": contract["shared"]["beta2"],
        "epsilon": model_contract["epsilon"],
        "max_grad_norm": contract["shared"]["max_gradient_norm"],
        "warmup": model_contract["warmup_steps"],
        "min_lr_ratio": 0,
        "nesterov": contract["shared"]["nesterov"],
    }
    gpu_resources = GpuConfig(gpu_count=GPU_COUNT).with_env_vars(
        MARIN_PREFIX=str(ROOT),
        PYTHONPATH=str(SOURCE),
        WANDB_MODE="offline",
        TOKENIZERS_PARALLELISM="false",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    train_batch_size = final_config.pop("train_batch_size")
    optimizer_config = map_tag_to_config["adamw"](**final_config)
    train_config = SimpleTrainConfig(
        resources=gpu_resources,
        steps_per_eval=min(1000, model_contract["total_steps"] - 1),
        num_train_steps=model_contract["total_steps"],
        train_batch_size=train_batch_size,
        # The pinned helper predates this required SimpleTrainConfig field.
        # default_train uses optimizer_config below; keep the duplicated value
        # identical so the serialized training contract remains unambiguous.
        learning_rate=model_contract["learning_rate"],
        optimizer_config=optimizer_config,
    )
    run_root = RUN_BASE / args.model_size
    train_step = default_train(
        name=f"official-1x-adamw-subset-v1-{args.model_size}",
        tokenized=mixture,
        model_config=map_tag_to_model[args.model_size],
        train_config=train_config,
        tags=("llama", "dclm", "official-subset-v1", args.model_size, "adamw"),
        use_default_validation=False,
        eval_harness_tasks=[],
        override_output_path=str(run_root),
    )
    import dataclasses

    # Preserve the official global batch while keeping the physical H800
    # microbatch at one sequence per device. Levanter accumulates the remaining
    # microsteps into one mathematically equivalent optimizer update.
    inner_train_config = train_step.config.train_config
    trainer_config = dataclasses.replace(
        inner_train_config.trainer,
        per_device_parallelism=PER_DEVICE_PARALLELISM,
    )
    train_step = dataclasses.replace(
        train_step,
        config=dataclasses.replace(
            train_step.config,
            train_config=dataclasses.replace(inner_train_config, trainer=trainer_config),
        ),
        # The frozen Marin venv already contains the official tokenize-train
        # group; avoid an unpinned duplicate Ray runtime environment.
        pip_dependency_groups=None,
    )
    gradient_accumulation_steps = train_batch_size // (GPU_COUNT * PER_DEVICE_PARALLELISM)

    executor_main(
        ExecutorMainConfig(
            prefix=str(ROOT),
            executor_info_base_path=str(ROOT / "training/executor_records"),
            dry_run=args.executor_dry_run,
            force_run_failed=True,
        ),
        steps=[train_step],
        description=f"Marin optimizer-paper AdamW 1x {args.model_size}, eight H800 GPUs",
    )
    if args.executor_dry_run:
        preflight = {
            "state": "READY_EXECUTOR_DRY_RUN",
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "model_size": args.model_size,
            "gpu_count": GPU_COUNT,
            "per_device_parallelism": PER_DEVICE_PARALLELISM,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "official_contract_sha256": sha256_file(CONTRACT_PATH),
            "tokenization_verification_sha256": sha256_file(TOKENIZATION),
            "model_evaluation_run": False,
            "training_run": False,
        }
        atomic_json(
            ROOT / f"provenance/training/OFFICIAL_1X_GPU8_PREFLIGHT_{args.model_size}.json",
            preflight,
        )
        print(json.dumps(preflight, indent=2), flush=True)
        return 0
    marker = {
        "state": "EXECUTOR_RETURNED_SUCCESS",
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "model_size": args.model_size,
        "gpu_count": GPU_COUNT,
        "per_device_parallelism": PER_DEVICE_PARALLELISM,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "total_steps": model_contract["total_steps"],
        "token_budget": model_contract["token_budget"],
        "global_batch_sequences": model_contract["global_batch_sequences"],
        "official_contract_sha256": sha256_file(CONTRACT_PATH),
        "tokenization_verification_sha256": sha256_file(TOKENIZATION),
        "model_evaluation_run": False,
    }
    atomic_json(run_root / "PIPELINE_STAGE_SUCCESS.json", marker)
    print(json.dumps(marker, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
