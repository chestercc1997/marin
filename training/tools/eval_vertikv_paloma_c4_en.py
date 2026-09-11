#!/usr/bin/env python3
"""Evaluate a native VertiKV checkpoint on the pinned Marin Paloma C4-en split."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path


MARIN_ROOT = repo_path('')
RUNTIME = MARIN_ROOT / "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime"
TOKENIZER = MARIN_ROOT / "data/tokenizer/llama3_1_8b"
TOKENIZED = MARIN_ROOT / "data/tokenized/paloma_65cd6fc/c4_en"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("130m", "300m", "520m"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-provenance", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--cuda-visible-devices", default="0")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.eval_batch_size <= 0:
        raise ValueError("--eval-batch-size must be positive")
    if args.max_eval_batches is not None and args.max_eval_batches <= 0:
        raise ValueError("--max-eval-batches must be positive")
    for required in (
        args.checkpoint / "metadata.json",
        TOKENIZER / "tokenizer.json",
        TOKENIZED / "validation/shard_ledger.json",
        args.data_provenance,
    ):
        if not required.is_file():
            raise RuntimeError(f"required evaluation input is missing: {required}")

    metadata = json.loads((args.checkpoint / "metadata.json").read_text())
    expected_step = {"130m": 5120, "300m": 11520, "520m": 10240}[args.model]
    if metadata.get("step") != expected_step or metadata.get("is_temporary") is not False:
        raise RuntimeError(
            f"checkpoint metadata mismatch: step={metadata.get('step')!r}, "
            f"is_temporary={metadata.get('is_temporary')!r}"
        )

    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": args.cuda_visible_devices,
            "MARIN_PREFIX": str(MARIN_ROOT),
            "PYTHONPATH": f"{MARIN_ROOT}:{RUNTIME}",
            "WANDB_MODE": "offline",
            "TOKENIZERS_PARALLELISM": "false",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
    )
    for path in (MARIN_ROOT, RUNTIME):
        sys.path.insert(0, str(path))

    import jmp
    from levanter.data.text import LMMixtureDatasetConfig, UrlDatasetSourceConfig
    from levanter.distributed import DistributedConfig, RayConfig
    from levanter.layers.attention import AttentionBackend
    from levanter.main.eval_lm import EvalLmConfig, main as eval_lm
    from levanter.tracker.tracker import NoopConfig
    from levanter.trainer import TrainerConfig
    from marin.optimizer_sweep.models import map_tag_to_model
    from vertikv_marin import VertiKVLlamaConfig

    baseline_model = map_tag_to_model[args.model]
    config_values = {
        field.name: getattr(baseline_model, field.name)
        for field in dataclasses.fields(VertiKVLlamaConfig)
        if hasattr(baseline_model, field.name)
    }
    model = dataclasses.replace(
        VertiKVLlamaConfig(**config_values),
        reference_checkpoint=None,
        tokenizer=str(TOKENIZER),
        attn_backend=AttentionBackend.VANILLA,
        flash_attention_block_size=None,
    )
    dataset_name = "paloma/c4_en"
    data = LMMixtureDatasetConfig(
        configs={
            dataset_name: UrlDatasetSourceConfig(
                tags=["paloma"],
                cache_dir=str(TOKENIZED),
                train_urls=[],
                validation_urls=[],
            )
        },
        train_weights={dataset_name: 1.0},
        tokenizer=str(TOKENIZER),
        cache_dir=None,
        shuffle=False,
    )
    trainer = TrainerConfig(
        id=f"vertikv-{args.model}-paloma-c4-en-step{expected_step}",
        tracker=NoopConfig(),
        log_dir=args.log_dir,
        mp=jmp.get_policy("p=f32,c=bfloat16"),
        log_jaxprs=False,
        log_xla_hlo=False,
        fsdp_axis=None,
        tensor_parallel_axes=None,
        replica_ici_axis_size=1,
        replica_dcn_axis_size=1,
        model_axis_size=1,
        train_batch_size=args.eval_batch_size,
        per_device_parallelism=1,
        per_device_eval_parallelism=args.eval_batch_size,
        max_eval_batches=args.max_eval_batches,
        distributed=DistributedConfig(),
        ray=RayConfig(address=None, start_workers=False, auto_start_cluster=False),
        require_accelerator=True,
        shutdown_at_exit=False,
    )
    config = EvalLmConfig(
        checkpoint_path=str(args.checkpoint),
        trainer=trainer,
        data=data,
        model=model,
    )

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        eval_lm(config)
    stdout = captured.getvalue()
    print(stdout, end="")
    matches = re.findall(r"^Loss:\s*([0-9.eE+-]+)\s*$", stdout, flags=re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"could not uniquely recover loss from evaluator output: {stdout!r}")
    loss = float(matches[0])
    if not 0 < loss < 20:
        raise RuntimeError(f"invalid Paloma C4-en loss: {loss}")

    record = {
        "state": "COMPLETE" if args.max_eval_batches is None else "SMOKE_COMPLETE",
        "model": args.model,
        "metric": "eval/paloma/c4_en/loss",
        "paloma_c4_en_loss": loss,
        "max_eval_batches": args.max_eval_batches,
        "eval_batch_size": args.eval_batch_size,
        "precision": "p=f32,c=bfloat16",
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": metadata["step"],
        "checkpoint_metadata_sha256": sha256(args.checkpoint / "metadata.json"),
        "tokenized_cache": str(TOKENIZED),
        "tokenized_cache_ledger_sha256": sha256(TOKENIZED / "validation/shard_ledger.json"),
        "data_provenance": str(args.data_provenance),
        "data_provenance_sha256": sha256(args.data_provenance),
        "model_class": type(model).__name__,
        "attention_backend": "vanilla",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
