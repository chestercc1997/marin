#!/usr/bin/env python3
"""Materialize fail-closed four-H800 run contracts from verified Marin settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DATA_PATHS = {
    "dclm_baseline": "./data/tokenized/official_1p2b_1x_subset_v1/dclm_baseline-0206f1/",
    "starcoderdata": "./data/tokenized/official_1p2b_1x_subset_v1/starcoderdata-12f018/",
    "proofpile_2": "./data/tokenized/official_1p2b_1x_subset_v1/proofpile_2-4a35c7/",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_status(path: Path) -> dict[str, str]:
    result = {}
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


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-contract", type=Path, required=True)
    parser.add_argument("--contract-verification", type=Path, required=True)
    parser.add_argument("--training-data-gate", type=Path, required=True)
    parser.add_argument("--environment-status", type=Path, required=True)
    parser.add_argument("--installed-environment-isolation", type=Path)
    parser.add_argument("--embedded-evaluation-gate", type=Path, required=True)
    parser.add_argument("--training-authorization", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    official = read_json(args.official_contract)
    verification = read_json(args.contract_verification)
    data_gate = read_json(args.training_data_gate)
    environment_status = read_status(args.environment_status)
    installed_environment_isolation_path = (
        args.installed_environment_isolation
        if args.installed_environment_isolation is not None
        else args.environment_status.parent.parent
        / "env/INSTALLED_ENVIRONMENT_ISOLATION.json"
    )
    installed_environment_isolation = read_json(installed_environment_isolation_path)
    embedded_evaluation = read_json(args.embedded_evaluation_gate)
    training_authorization_path = args.training_authorization or Path(
        "./training/authorizations/TRAIN_130_300_520_20260810.json"
    )
    training_authorization = read_json(training_authorization_path)
    if verification.get("strict_contract_ok") is not True:
        raise SystemExit("refusing to generate runs: official setting verification failed")
    if verification.get("launcher_import_audit", {}).get("ok") is not True:
        raise SystemExit("refusing to generate runs: runtime launcher import audit failed")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []
    for size, model in official["models"].items():
        global_batch = int(model["global_batch_sequences"])
        gpu_count = 4
        if global_batch % gpu_count:
            raise SystemExit(f"{size}: global batch {global_batch} is not divisible by {gpu_count}")
        input_gate_ready = bool(data_gate.get("strict_training_allowed"))
        environment_ready = (
            verified_environment_ready(environment_status)
            and installed_environment_isolation.get("state")
            == "READY_INSTALLED_ENVIRONMENT_ISOLATED"
            and not installed_environment_isolation.get("failures")
        )
        embedded_evaluation_technical_ready = embedded_evaluation.get("technical_ready") is True
        model_evaluation_authorized = embedded_evaluation.get("model_evaluation_authorized") is True
        strict_recipe_technical_ready = input_gate_ready and environment_ready
        launch_authorized = (
            training_authorization.get("training_authorized") is True
            and size in training_authorization.get("scope", {}).get("models", [])
        )
        if not input_gate_ready:
            contract_state = "BLOCKED_INPUTS"
        elif not environment_ready:
            contract_state = "BLOCKED_ENVIRONMENT"
        elif not launch_authorized:
            contract_state = "AWAITING_TRAINING_AUTHORIZATION"
        else:
            contract_state = "READY_AUTHORIZED_TRAINING_EVALUATION_DEFERRED"
        value = {
            "state": contract_state,
            "launch_authorized": launch_authorized,
            "launch_authorization_reason": (
                "User authorized tmux training for 130M, 300M, and 520M after data and environment gates; "
                "model evaluation remains separately paused."
            ),
            "model_size": size,
            "implementation": "Marin/Levanter/JAX native optimizer-paper recipe",
            "initialization": "random",
            "source": {
                "official_commit": official["source"]["commit"],
                "immutable_root": "./code/marin-97cfef3590679c41908f5b9432d853b0228aac8c",
                "runtime_root": "./code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime",
                "compatibility_overlays": [
                    "./training/patches/template_create_configs_import.patch",
                    "./training/patches/utils_remove_wandb_import_side_effect.patch",
                ],
            },
            "hardware_adaptation": {
                "resource_config": "GpuConfig",
                "gpu_type": "NVIDIA H800",
                "gpu_count": gpu_count,
                "cuda_visible_devices": "0,1,2,3",
                "global_batch_is_unchanged_from_paper": True,
                "global_batch_sequences": global_batch,
                "sequences_per_gpu_per_global_batch": global_batch // gpu_count,
                "device_microbatch": "Levanter auto-tuned; not used to redefine global batch",
            },
            "model": {
                "sequence_length": official["shared"]["sequence_length"],
                "layers": official["shared"]["layers"],
                "hidden_dimension": model["hidden_dimension"],
                "intermediate_dimension": model["intermediate_dimension"],
                "attention_heads": model["attention_heads"],
                "kv_heads": model["attention_heads"],
                "core_parameters": model["core_parameters"],
                "vocabulary_size": official["shared"]["vocabulary_size"],
            },
            "optimizer": {
                "name": official["shared"]["optimizer"],
                "learning_rate": model["learning_rate"],
                "weight_decay": model["weight_decay"],
                "beta1": official["shared"]["beta1"],
                "beta2": official["shared"]["beta2"],
                "epsilon": model["epsilon"],
                "max_gradient_norm": official["shared"]["max_gradient_norm"],
                "nesterov": official["shared"]["nesterov"],
                "warmup_steps": model["warmup_steps"],
                "schedule": official["shared"]["learning_rate_schedule"],
                "minimum_learning_rate_ratio": 0,
            },
            "budget": {
                "target_tokens": model["token_budget"],
                "total_steps": model["total_steps"],
                "tokens_per_step": global_batch * official["shared"]["sequence_length"],
            },
            "data": {
                "tokenizer": official["shared"]["tokenizer"],
                "mixture_weights": official["shared"]["data_mixture_weights"],
                "revisions": official["shared"]["data_revisions"],
                "tokenized_paths": DATA_PATHS,
                "strict_input_gate": str(args.training_data_gate.resolve()),
                "input_gate_ready": input_gate_ready,
                "environment_status": str(args.environment_status.resolve()),
                "installed_environment_isolation": str(
                    installed_environment_isolation_path.resolve()
                ),
                "installed_environment_isolation_state": installed_environment_isolation.get(
                    "state"
                ),
                "environment_ready": environment_ready,
                "strict_recipe_technical_ready": strict_recipe_technical_ready,
                "strict_training_allowed": bool(data_gate.get("strict_training_allowed")),
                "official_subset_training_allowed": bool(
                    data_gate.get("official_subset_training_allowed")
                ),
                "subset_contract": "./data/manifests/OFFICIAL_1P2B_1X_SUBSET.json",
                "reproduction_scope": "official pinned subset adaptation; not full-pool bitwise data order",
            },
            "outputs": {
                "run_root": f"./training/runs/official_1x_adamw_subset_v1/{size}",
                "checkpoint_root": f"./training/runs/official_1x_adamw_subset_v1/{size}/checkpoints",
                "reference_checkpoint_root": f"./checkpoints/official_reference/adamw_{size}_1",
            },
            "evaluation": {
                "run_model_evaluation_now": False,
                "downstream_assets_only": True,
                "official_recipe_behavior": (
                    "Marin optimizer-sweep default_train enables Paloma validation and CORE_TASKS model evaluation."
                ),
                "strict_official_launch_requires_evaluation_authorization": False,
                "embedded_evaluation_gate": str(args.embedded_evaluation_gate.resolve()),
                "embedded_evaluation_technical_ready": embedded_evaluation_technical_ready,
                "model_evaluation_authorized": model_evaluation_authorized,
                "current_policy": "PAUSED_BY_USER",
                "training_trajectory_effect": "none; validation and downstream evaluation are deferred",
            },
        }
        output = args.output_dir / f"{size}_gpu4.json"
        write_json(output, value)
        generated.append({"model_size": size, "path": str(output), "state": value["state"]})

    index = {
        "state": "READY" if len(generated) == 3 else "ERROR",
        "generated": generated,
        "input_gate_ready": bool(data_gate.get("strict_training_allowed")),
        "environment_ready": verified_environment_ready(environment_status)
        and installed_environment_isolation.get("state")
        == "READY_INSTALLED_ENVIRONMENT_ISOLATED"
        and not installed_environment_isolation.get("failures"),
        "installed_environment_isolation_state": installed_environment_isolation.get(
            "state"
        ),
        "embedded_evaluation_technical_ready": embedded_evaluation.get("technical_ready") is True,
        "model_evaluation_authorized": embedded_evaluation.get("model_evaluation_authorized") is True,
        "strict_recipe_technical_ready": bool(data_gate.get("strict_training_allowed"))
        and verified_environment_ready(environment_status)
        and installed_environment_isolation.get("state")
        == "READY_INSTALLED_ENVIRONMENT_ISOLATED"
        and not installed_environment_isolation.get("failures"),
        "strict_training_allowed": bool(data_gate.get("strict_training_allowed")),
        "launch_authorized": training_authorization.get("training_authorized") is True,
        "training_authorization": str(training_authorization_path),
    }
    write_json(args.output_dir / "INDEX.json", index)
    print(json.dumps(index, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
