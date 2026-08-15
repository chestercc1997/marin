#!/usr/bin/env python3
"""Distinguish the optimizer-paper training semantics from later speedrun helpers."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
SIZES = ("130m", "300m", "520m")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function_dict(source: str, function: str, variable: str) -> dict[str, Any]:
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != function:
            continue
        for child in node.body:
            if (
                isinstance(child, ast.Assign)
                and len(child.targets) == 1
                and isinstance(child.targets[0], ast.Name)
                and child.targets[0].id == variable
            ):
                return ast.literal_eval(child.value)
    raise ValueError(f"could not find {function}::{variable}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    contract_path = Path(args.contract).resolve()
    output = Path(args.output).resolve()
    contract = read_json(contract_path)
    models_path = source_root / "marin/optimizer_sweep/models.py"
    template_path = source_root / "marin/optimizer_sweep/template.py"
    speedrun_path = source_root / "experiments/speedrun/adamw_llama_scaling/adamw_sweep.py"
    models_source = models_path.read_text()
    template_source = template_path.read_text()
    speedrun_source = speedrun_path.read_text()

    nominal_params = function_dict(speedrun_source, "build_config", "param_counts")
    speedrun_batches = function_dict(speedrun_source, "build_config", "batch_sizes")
    failures: list[str] = []
    if "return calculate_param(config) * 20" not in models_source:
        failures.append("optimizer-study Chinchilla formula changed")
    if "target_data = target_chinchilla * calculate_chinchilla(llama_model)" not in template_source:
        failures.append("optimizer-study template target-data formula changed")
    if "return total_tokens // tokens_per_step" not in speedrun_source:
        failures.append("speedrun rounded-budget formula changed")

    records: dict[str, Any] = {}
    for size in SIZES:
        model = contract["models"][size]
        seq_len = contract["shared"]["sequence_length"]
        batch = model["global_batch_sequences"]
        core_parameters = model["core_parameters"]
        optimizer_study_tokens = core_parameters * 20
        optimizer_study_steps, optimizer_remainder = divmod(
            optimizer_study_tokens, batch * seq_len
        )
        speedrun_tokens = nominal_params[size] * 20
        speedrun_steps, speedrun_remainder = divmod(
            speedrun_tokens, speedrun_batches[size] * seq_len
        )
        contract_matches_optimizer_study = (
            model["token_budget"] == optimizer_study_tokens
            and model["total_steps"] == optimizer_study_steps
            and optimizer_remainder == 0
        )
        speedrun_differs = (
            speedrun_tokens != optimizer_study_tokens
            and speedrun_steps != optimizer_study_steps
        )
        if not contract_matches_optimizer_study:
            failures.append(f"{size}: contract does not match optimizer-study core-parameter budget")
        if not speedrun_differs:
            failures.append(f"{size}: speedrun no longer differs from optimizer-study budget")
        records[size] = {
            "core_parameters": core_parameters,
            "global_batch_sequences": batch,
            "sequence_length": seq_len,
            "optimizer_study_token_budget": optimizer_study_tokens,
            "optimizer_study_total_steps": optimizer_study_steps,
            "optimizer_study_remainder_tokens": optimizer_remainder,
            "speedrun_nominal_parameters": nominal_params[size],
            "speedrun_token_budget_before_floor": speedrun_tokens,
            "speedrun_total_steps": speedrun_steps,
            "speedrun_dropped_remainder_tokens": speedrun_remainder,
            "contract_matches_optimizer_study": contract_matches_optimizer_study,
            "speedrun_differs": speedrun_differs,
        }

    result = {
        "state": "READY_OPTIMIZER_STUDY_ENTRYPOINT_SELECTED" if not failures else "ERROR",
        "source_commit": COMMIT,
        "contract": str(contract_path),
        "selection_rule": (
            "Use marin.optimizer_sweep.models.calculate_chinchilla and the optimizer-study final best_config. "
            "Do not use experiments/speedrun/adamw_llama_scaling token budgets for the paper 1x reproduction; "
            "that helper uses rounded nominal parameter counts. GPU adaptation may replace only ResourceConfig "
            "with GpuConfig(gpu_count=4), without changing global batch or optimizer-study token steps."
        ),
        "selected_entrypoint": "marin/optimizer_sweep/template.py",
        "rejected_for_paper_budget": "experiments/speedrun/adamw_llama_scaling/adamw_sweep.py",
        "source_files_sha256": {
            str(models_path.relative_to(source_root)): sha256(models_path),
            str(template_path.relative_to(source_root)): sha256(template_path),
            str(speedrun_path.relative_to(source_root)): sha256(speedrun_path),
        },
        "models": records,
        "failures": failures,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    print(json.dumps({"state": result["state"], "failure_count": len(failures)}, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
