"""Evaluate native PyTorch baseline/VertiKV checkpoints with historical protocols."""
from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

from .eval_model import ROOT, load_model, sha256
from .train import atomic_json, utc_now


def primary_score(result, spec):
    task, metric = spec["task"], spec["primary_metric"]
    records = result["results"]
    key = metric + ",none"
    if task in records and key in records[task]:
        value = float(records[task][key])
    elif task == "arithmetic":
        # The historical arithmetic group has ten equally sized subtasks.
        values = [float(item[key]) for name, item in records.items() if name.startswith("arithmetic_")]
        if len(values) != 10:
            raise ValueError("Arithmetic must contain all ten subtasks")
        value = sum(values) / len(values)
    else:
        raise ValueError(f"missing primary metric {task}/{key}")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid accuracy: {value}")
    return value


def normalize_dataset(path, name, dataset):
    """The portable BoolQ source uses boolean answer; the pinned task expects label."""
    if (path, name) != ('super_glue', 'boolq'):
        return dataset
    for split, rows in dataset.items():
        if 'label' in rows.column_names:
            if not set(rows['label']).issubset({0, 1}):
                raise ValueError(f'BoolQ {split} has invalid labels')
        elif 'answer' not in rows.column_names or rows.features['answer'].dtype != 'bool':
            raise ValueError(f'BoolQ {split} requires integer label or boolean answer')
    if all('label' in rows.column_names for rows in dataset.values()):
        return dataset
    import datasets
    return datasets.DatasetDict({split: rows if 'label' in rows.column_names else
        rows.map(lambda row: {'label': int(row['answer'])}, load_from_cache_file=False)
        for split, rows in dataset.items()})


def install_datasets_compat(data_root=None):
    import datasets
    from datasets.features.features import _FEATURE_TYPES
    _FEATURE_TYPES.setdefault("List", datasets.Sequence)
    original = datasets.load_dataset
    manifest = None
    if data_root is not None:
        manifest = json.loads((data_root / "DATA_MANIFEST.json").read_text())
        if manifest.get("state") != "READY":
            raise ValueError("evaluation data bundle is not finalized")
        for relative, digest in manifest["files"].items():
            if sha256(data_root / relative) != digest:
                raise ValueError(f"evaluation data checksum mismatch: {relative}")

    def load(*args, **kwargs):
        kwargs.pop("trust_remote_code", None)
        if manifest is not None:
            path = kwargs.get("path", args[0] if args else None)
            name = kwargs.get("name", args[1] if len(args) > 1 else None)
            key = json.dumps([path, name])
            if key not in manifest["datasets"]:
                raise ValueError(f"dataset is absent from portable eval bundle: {key}")
            dataset = datasets.load_from_disk(str(data_root / manifest["datasets"][key]["path"]), keep_in_memory=True)
            dataset = normalize_dataset(path, name, dataset)
            split = kwargs.get("split")
            return dataset[split] if split else dataset
        return original(*args, **kwargs)

    datasets.load_dataset = load


def verify_harness():
    import lm_eval
    root = Path(lm_eval.__file__).parent
    inventory = json.loads((ROOT / "evaluation/HARNESS_FILES.json").read_text())
    for relative, digest in inventory.items():
        path = root / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"lm-eval source differs from pinned snapshot: {path}; run prepare-eval")
    return json.loads((ROOT / "evaluation/HARNESS_SOURCE.json").read_text())


def run_suite(args, model, tokenizer, model_metadata, protocol, suite_name, harness, task_manager,
              *, task_filter=None, finalize=True, subtask=None):
    from lm_eval import simple_evaluate
    from .eval_adapter import MarinLM

    suite = protocol["suites"][suite_name]
    output = args.output / suite_name
    output.mkdir(parents=True, exist_ok=True)
    adapter = MarinLM(model, tokenizer, batch_size=args.batch_size,
                      precision=args.precision, tokenization=suite["tokenization"])
    contract = {
        "schema_version": 1, "suite": suite_name, "protocol": suite, "model": model_metadata,
        "harness": harness, "limit": args.limit, "precision": args.precision,
        "batch_size": args.batch_size, "tokenizer_sha256": sha256(args.tokenizer / "tokenizer.json"),
        "tokenizer_config_sha256": sha256(args.tokenizer / "tokenizer_config.json"),
        "dataset_cache": os.environ.get("HF_HUB_CACHE"),
        "data_manifest_sha256": sha256(args.data_root / "DATA_MANIFEST.json") if args.data_root else None,
        "code_sha256": {name: sha256(ROOT / "marin1" / name) for name in ("evaluate.py", "eval_model.py", "eval_adapter.py", "model.py")},
        "dataset_revision_status": "historical definitions do not pin every dataset revision; see raw configs and fingerprints",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "datasets", "lm_eval")},
    }
    contract_path = output / "EVAL_CONTRACT.json"
    with (output / '.contract.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError(f"evaluation contract changed; choose a new output directory: {output}")
        else:
            atomic_json(contract_path, contract)
    records = []
    for spec in suite["tasks"]:
        label = f"{spec['task']}_{spec['shots']}shot"
        if task_filter is not None and label != task_filter:
            continue
        destination = output / label
        evaluation_spec = spec
        if subtask is not None:
            from .mmlu_shards import subjects
            if spec['task'] != 'mmlu' or subtask not in subjects():
                raise ValueError('only a pinned MMLU subject can be sharded')
            destination = destination / 'shards' / subtask
            destination.parent.mkdir(parents=True, exist_ok=True)
            evaluation_spec = dict(spec, task=subtask)
        destination.mkdir(exist_ok=True)
        marker = destination / "SUCCESS.json"
        if marker.exists():
            saved = json.loads(marker.read_text())
            if sha256(destination / "results.json") != saved["result_sha256"]:
                raise ValueError(f"changed result file: {destination}")
            records.append(saved["record"])
            continue
        started = time.perf_counter()
        seeds = suite["seeds"]
        result = simple_evaluate(
            model=adapter, tasks=[evaluation_spec["task"]], num_fewshot=spec["shots"],
            limit=args.limit, batch_size=args.batch_size, bootstrap_iters=0, log_samples=True,
            random_seed=seeds[0], numpy_random_seed=seeds[1], torch_random_seed=seeds[2],
            fewshot_random_seed=seeds[3],
            task_manager=task_manager,
        )
        if result is None:
            raise RuntimeError(f"no result for {label}")
        expected_counts = json.loads((ROOT / "configs/eval_expected_counts.json").read_text())
        for name, count in result["n-samples"].items():
            if count["original"] != expected_counts.get(name):
                raise ValueError(f"evaluation split size changed for {name}: {count}")
        # Samples also carry dataset document hashes, prompts and raw responses.
        samples = result.pop("samples", {})
        if spec['task'] == 'boolq':
            if not samples.get('boolq') or any(str(row['target']) not in ('0', '1')
                    for row in samples['boolq']):
                raise ValueError('BoolQ target mapping is invalid; refusing to save accuracy')
        for name, rows in samples.items():
            with (destination / f"samples_{name}.jsonl").open("w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        serializable = json.loads(json.dumps(result, default=str))
        atomic_json(destination / "results.json", serializable)
        fingerprints = {name: config for name, config in serializable.get("configs", {}).items()}
        record = {
            "size": model_metadata["model_size"].upper(), "variant": model_metadata["variant"],
            "task": evaluation_spec["task"], "shots": spec["shots"], "metric": spec["primary_metric"],
            "score": primary_score(result, evaluation_spec), "elapsed_seconds": time.perf_counter() - started,
            "source": str(destination / "results.json"), "n_samples": result.get("n-samples"),
        }
        atomic_json(marker, {"record": record, "result_sha256": sha256(destination / "results.json"),
                             "task_configs": fingerprints})
        records.append(record)
        print(json.dumps(record), flush=True)
    if not records:
        raise ValueError(f'no matching task: {suite_name}/{task_filter}')
    if not finalize:
        return records
    return finalize_suite(args, model_metadata, protocol, suite_name)


def finalize_suite(args, model_metadata, protocol, suite_name):
    """Only the coordinator writes suite-level reports after all task markers exist."""
    suite = protocol['suites'][suite_name]
    output = args.output / suite_name
    records = []
    for spec in suite['tasks']:
        destination = output / f"{spec['task']}_{spec['shots']}shot"
        saved = json.loads((destination / 'SUCCESS.json').read_text())
        if sha256(destination / 'results.json') != saved['result_sha256']:
            raise ValueError(f'changed result file: {destination}')
        record = saved['record']
        if (record['task'], record['shots'], record['metric']) != (spec['task'], spec['shots'], spec['primary_metric']):
            raise ValueError(f'task marker differs from protocol: {destination}')
        records.append(record)
    limited = args.limit is not None or model_metadata["partial_checkpoint"]
    report = {
        "state": "COMPLETE_LIMITED" if limited else "COMPLETE", "suite": suite_name,
        "completed_at_utc": utc_now(), "model": model_metadata,
        "limit": args.limit, "metrics": records,
        "aggregate": {"name": f"unweighted_mean_of_{len(records)}_primary_metrics",
                      "value": sum(row["score"] for row in records) / len(records)},
        "paloma_included_in_average": False,
    }
    if suite_name == "core13":
        shared = [r for r in records if r["task"] not in {"agieval_lsat_ar", "commonsense_qa"}
                  and not (r["task"] == "hellaswag" and r["shots"] == 10)]
        report["shared10_with_historical_figures"] = {
            "task_count": len(shared), "value": sum(r["score"] for r in shared) / len(shared),
            "note": "same ten task/shot rows as historical shared-10; Levanter tokenization/seeds, separate from paper10 HF protocol",
        }
    atomic_json(output / "report.json", report)
    with (output / "task_scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["size", "variant", "task", "shots", "metric", "score", "source"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    atomic_json(output / "EVALUATION_SUCCESS.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')))
    parser.add_argument("--suite", choices=("paper10", "core13", "v100_10", "all"), default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--data-root", type=Path, help="portable dataset bundle from prepare-eval-data")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    install_datasets_compat(args.data_root)
    harness = verify_harness()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model, metadata = load_model(args.checkpoint, args.device, allow_partial=args.allow_partial)
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary differs from checkpoint")
    protocol = json.loads((ROOT / "configs/evaluation.json").read_text())
    suites = list(protocol["suites"]) if args.suite == "all" else [args.suite]
    from lm_eval.tasks import TaskManager
    task_manager = TaskManager()
    for suite in suites:
        run_suite(args, model, tokenizer, metadata, protocol, suite, harness, task_manager)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
