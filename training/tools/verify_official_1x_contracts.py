#!/usr/bin/env python3
"""Verify the local Marin 1x AdamW contract against a pinned source export.

This is deliberately a source parser, not an importer.  The optimizer-paper
snapshot currently has an import mismatch in optimizer_sweep/template.py, and
the verification must still fail closed before a runtime environment exists.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any


EXPECTED_COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
MODEL_ASSIGNMENTS = {
    "130m": "llama_130m",
    "300m": "llama_300m",
    "520m": "llama_520m",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def extract_models(path: Path) -> dict[str, dict[str, int]]:
    tree = ast.parse(path.read_text())
    by_assignment: dict[str, dict[str, int]] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or not isinstance(node.value, ast.Call):
            continue
        if not isinstance(node.value.func, ast.Name) or node.value.func.id != "LlamaConfig":
            continue
        by_assignment[target.id] = {kw.arg: int(literal(kw.value)) for kw in node.value.keywords if kw.arg}
    return {tag: by_assignment[name] for tag, name in MODEL_ASSIGNMENTS.items()}


def extract_named_dict(path: Path, name: str) -> dict[str, Any]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            return literal(node.value)
    raise KeyError(f"{name} not found in {path}")


def extract_dataset_revisions(path: Path) -> dict[str, str]:
    text = path.read_text()
    blocks = {
        "dclm_baseline": r"dclm_baseline\s*=\s*ExecutorStep\((.*?)\n\)",
        "proofpile_2": r"proofpile_2\s*=\s*ExecutorStep\((.*?)\n\)",
        "starcoderdata": r"starcoderdata\s*=\s*ExecutorStep\((.*?)\n\)",
    }
    result: dict[str, str] = {}
    for name, pattern in blocks.items():
        match = re.search(pattern, text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"dataset block {name} not found")
        revision = re.search(r'revision\s*=\s*"([0-9a-f]+)"', match.group(1))
        if not revision:
            raise ValueError(f"revision for {name} not found")
        result[name] = revision.group(1)
    return result


def extract_tokenized_paths(path: Path) -> dict[str, str]:
    text = path.read_text()
    expected_names = ("dclm_baseline", "starcoderdata", "proofpile_2")
    result: dict[str, str] = {}
    for name in expected_names:
        pattern = rf'name="{name}".*?with_output_path\("([^"]+)"\)'
        match = re.search(pattern, text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"tokenized output for {name} not found")
        result[name] = match.group(1)
    return result


def normalized_number(value: Any) -> int | float:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def module_imports_symbol(path: Path, module: str, symbol: str) -> bool:
    tree = ast.parse(path.read_text())
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == module
        and any(alias.name == symbol for alias in node.names)
        for node in tree.body
    )


def module_defines_function(path: Path, name: str) -> bool:
    tree = ast.parse(path.read_text())
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name for node in tree.body)


def module_constructs_wandb_api_at_import(path: Path) -> bool:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id == "wandb"
            and value.func.attr == "Api"
        ):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    contract = json.loads(args.contract.read_text())
    commit = (source / "OFFICIAL_COMMIT").read_text().strip()

    model_path = source / "marin/optimizer_sweep/models.py"
    mixture_path = source / "experiments/dclm/tokenize_dclm.py"
    datasets_path = source / "experiments/pretraining_datasets.py"
    template_path = source / "marin/optimizer_sweep/template.py"
    utils_path = source / "marin/optimizer_sweep/utils.py"
    utils_simp_path = source / "marin/optimizer_sweep/utils_simp.py"

    source_models = extract_models(model_path)
    source_weights = extract_named_dict(mixture_path, "DCLM_MIXTURE_WEIGHTS")
    source_revisions = extract_dataset_revisions(datasets_path)
    source_tokenized_paths = extract_tokenized_paths(mixture_path)

    checks: list[dict[str, Any]] = []

    def check(name: str, actual: Any, expected: Any) -> None:
        checks.append({"name": name, "actual": actual, "expected": expected, "ok": actual == expected})

    check("official_commit", commit, EXPECTED_COMMIT)
    check("contract_source_commit", contract["source"]["commit"], EXPECTED_COMMIT)
    check("data_mixture_weights", source_weights, contract["shared"]["data_mixture_weights"])
    check("data_revisions", source_revisions, contract["shared"]["data_revisions"])
    check(
        "tokenized_paths",
        source_tokenized_paths,
        {
            "dclm_baseline": "tokenized/dclm_baseline-0206f1/",
            "starcoderdata": "tokenized/starcoderdata-12f018/",
            "proofpile_2": "tokenized/proofpile_2-4a35c7/",
        },
    )

    result_files: dict[str, str] = {}
    for tag, source_model in source_models.items():
        model_contract = contract["models"][tag]
        result_path = source / f"experiments/optimizer_sweep/Analysis/Results/adamw/{tag}/1/result.json"
        result_files[tag] = str(result_path.relative_to(source))
        best = json.loads(result_path.read_text())["best_config"]

        expected_model = {
            "seq_len": contract["shared"]["sequence_length"],
            "hidden_dim": model_contract["hidden_dimension"],
            "intermediate_dim": model_contract["intermediate_dimension"],
            "num_heads": model_contract["attention_heads"],
            "num_kv_heads": model_contract["attention_heads"],
            "num_layers": contract["shared"]["layers"],
        }
        check(f"{tag}.architecture", source_model, expected_model)

        params = source_model["num_layers"] * (
            source_model["hidden_dim"] * source_model["intermediate_dim"] * 3
            + source_model["hidden_dim"] * source_model["hidden_dim"] * 4
        )
        token_budget = params * 20
        steps = token_budget // (source_model["seq_len"] * int(best["train_batch_size"]))
        check(f"{tag}.core_parameters", params, model_contract["core_parameters"])
        check(f"{tag}.token_budget", token_budget, model_contract["token_budget"])
        check(f"{tag}.total_steps", steps, model_contract["total_steps"])

        for source_key, contract_key in (
            ("learning_rate", "learning_rate"),
            ("weight_decay", "weight_decay"),
            ("epsilon", "epsilon"),
            ("warmup", "warmup_steps"),
            ("train_batch_size", "global_batch_sequences"),
            ("beta1", "beta1"),
            ("beta2", "beta2"),
            ("max_grad_norm", "max_gradient_norm"),
            ("nesterov", "nesterov"),
            ("min_lr_ratio", None),
        ):
            expected = 0 if contract_key is None else (
                contract["shared"].get(contract_key, model_contract.get(contract_key))
            )
            check(f"{tag}.{source_key}", normalized_number(best[source_key]), normalized_number(expected))

    utils_symbols = ("config_to_train_config", "make_sweep_steps")
    utils_simp_symbols = (
        "approximate",
        "check_baseline_run",
        "create_configs",
        "grab_best_run",
    )
    utils_wiring = {
        symbol: module_imports_symbol(template_path, "marin.optimizer_sweep.utils", symbol)
        and module_defines_function(utils_path, symbol)
        for symbol in utils_symbols
    }
    utils_simp_wiring = {
        symbol: module_imports_symbol(template_path, "marin.optimizer_sweep.utils_simp", symbol)
        and module_defines_function(utils_simp_path, symbol)
        for symbol in utils_simp_symbols
    }
    import_time_wandb_api = module_constructs_wandb_api_at_import(utils_path)
    launcher_import_integrity = (
        all(utils_wiring.values())
        and all(utils_simp_wiring.values())
        and not import_time_wandb_api
    )

    strict_contract_ok = all(item["ok"] for item in checks)
    report = {
        "state": "READY_CONTRACT_ONLY" if strict_contract_ok else "FAILED_CONTRACT",
        "strict_contract_ok": strict_contract_ok,
        "training_ready": False,
        "training_ready_reason": "Training-data and runtime gates are separate and must also pass.",
        "source_root": str(source),
        "contract": str(args.contract.resolve()),
        "source_files_sha256": {
            str(path.relative_to(source)): sha256(path)
            for path in (model_path, mixture_path, datasets_path, template_path, utils_path, utils_simp_path)
        },
        "optimizer_result_files": result_files,
        "source_tokenized_paths": source_tokenized_paths,
        "checks": checks,
        "launcher_import_audit": {
            "ok": launcher_import_integrity,
            "utils_symbol_wiring": utils_wiring,
            "utils_simp_symbol_wiring": utils_simp_wiring,
            "import_time_wandb_api": import_time_wandb_api,
            "policy": "Do not mutate the pinned source export. Use a documented compatibility overlay before launch.",
        },
    }

    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0 if strict_contract_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
