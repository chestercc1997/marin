#!/usr/bin/env python3
"""Prove that the reproduction contract uses final sweep results, not sweep seeds."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
SIZES = ("130m", "300m", "520m")
DATA_SIZE_LABELS = {"130m": "2B", "300m": "6B", "520m": "10B"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def normalized_contract_config(contract: dict[str, Any], size: str) -> dict[str, Any]:
    shared = contract["shared"]
    model = contract["models"][size]
    return {
        "beta1": shared["beta1"],
        "beta2": shared["beta2"],
        "epsilon": model["epsilon"],
        "learning_rate": model["learning_rate"],
        "max_grad_norm": shared["max_gradient_norm"],
        "min_lr_ratio": 0,
        "nesterov": shared["nesterov"],
        "train_batch_size": model["global_batch_sequences"],
        "warmup": model["warmup_steps"],
        "weight_decay": model["weight_decay"],
    }


def model_card_config(path: Path) -> dict[str, Any]:
    values = dict(re.findall(r"(?m)^\| ([a-z0-9_]+) \| `([^`]+)` \|$", path.read_text()))
    return {
        "beta1": float(values["beta1"]),
        "beta2": float(values["beta2"]),
        "epsilon": float(values["epsilon"]),
        "learning_rate": float(values["learning_rate"]),
        "max_grad_norm": float(values["max_grad_norm"]),
        "min_lr_ratio": float(values["min_lr_ratio"]),
        "nesterov": values["nesterov"].lower() == "true",
        "train_batch_size": int(values["train_batch_size"]),
        "warmup": int(values["warmup"]),
        "weight_decay": float(values["weight_decay"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    contract_path = Path(args.contract).resolve()
    checkpoint_root = Path(args.checkpoint_root).resolve()
    output = Path(args.output).resolve()
    contract = read_json(contract_path)
    records: dict[str, Any] = {}
    failures: list[str] = []

    for size in SIZES:
        source_size = size[:-1] + "M"
        seed_relative = (
            f"experiments/optimizer_sweep/baseline_config/adamw/{source_size}/1/"
            f"exp725_adamwsweep_{source_size}_1.json"
        )
        result_relative = f"experiments/optimizer_sweep/Analysis/Results/adamw/{size}/1/result.json"
        seed_payload = read_json(source_root / seed_relative)
        result_payload = read_json(source_root / result_relative)
        seed_config = seed_payload["baseline_config"]
        final_best = result_payload["best_config"]
        contract_config = normalized_contract_config(contract, size)
        checkpoint_readme = checkpoint_root / f"adamw_{size}_1" / "README.md"
        checkpoint_config = model_card_config(checkpoint_readme)
        checkpoint_text = checkpoint_readme.read_text()
        seed_differs_from_final = seed_config != final_best
        contract_matches_final = contract_config == final_best
        checkpoint_matches_final = checkpoint_config == final_best
        checkpoint_data_label_matches = f"- Data size: `{DATA_SIZE_LABELS[size]}`" in checkpoint_text
        if not seed_differs_from_final:
            failures.append(f"{size}: sweep seed unexpectedly equals final selected best_config")
        if not contract_matches_final:
            failures.append(f"{size}: reproduction contract does not equal final selected best_config")
        if not checkpoint_matches_final:
            failures.append(f"{size}: official checkpoint model card does not equal final selected best_config")
        if not checkpoint_data_label_matches:
            failures.append(f"{size}: official checkpoint model card data-size label mismatch")
        records[size] = {
            "sweep_seed_source": seed_relative,
            "sweep_seed_config": seed_config,
            "final_selection_source": result_relative,
            "final_best_config": final_best,
            "contract_config": contract_config,
            "seed_differs_from_final": seed_differs_from_final,
            "contract_matches_final": contract_matches_final,
            "checkpoint_model_card": str(checkpoint_readme),
            "checkpoint_model_card_config": checkpoint_config,
            "checkpoint_matches_final": checkpoint_matches_final,
            "checkpoint_data_size_label": DATA_SIZE_LABELS[size],
            "checkpoint_data_label_matches": checkpoint_data_label_matches,
            "published_baseline_loss": result_payload.get("baseline", {}).get("loss"),
            "published_baseline_wandb_id": result_payload.get("baseline", {}).get("wandb_id"),
        }

    result = {
        "state": "READY_FINAL_BEST_CONFIG_SELECTED" if not failures else "ERROR",
        "source_commit": COMMIT,
        "source_root": str(source_root),
        "contract": str(contract_path),
        "selection_rule": (
            "Use Analysis/Results/adamw/<size>/1/result.json::best_config. "
            "Do not use baseline_config/adamw/<size>/1 as the published reproduction baseline; "
            "those files are sweep starting seeds."
        ),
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
