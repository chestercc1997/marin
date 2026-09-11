#!/usr/bin/env python3
"""Evaluate one paper downstream family from a native VertiKV checkpoint."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import jmp

from levanter.distributed import RayConfig
from levanter.eval_harness import EvalHarnessMainConfig, LmEvalHarnessConfig, TaskConfig, run_eval_harness_main
from levanter.layers.attention import AttentionBackend
from levanter.tracker.tracker import NoopConfig
from levanter.trainer import TrainerConfig
from marin.optimizer_sweep.models import map_tag_to_model
from vertikv_marin import VertiKVLlamaConfig


ROOT = repo_path('')
TOKENIZER = ROOT / "data/tokenizer/llama3_1_8b"
TASKS = {
    "piqa": ("piqa", 5),
    "hellaswag": ("hellaswag", 5),
    "winogrande": ("winogrande", 5),
    "openbookqa": ("openbookqa", 5),
    "sciq": ("sciq", 0),
    "arc_easy": ("arc_easy", 5),
    "commonsense_qa": ("commonsense_qa", 5),
    "social_iqa": ("social_iqa", 5),
    "mmlu": ("mmlu", 5),
    "arithmetic": ("arithmetic", 0),
    # Exact task/shot configurations used by Marin's optimizer-sweep
    # CORE_TASKS on the H800 baseline.  Keep distinct output keys where the
    # paper-family protocol above uses a different shot count.
    "marin_agieval_lsat_ar_3shot": ("agieval_lsat_ar", 3),
    "marin_arc_easy_10shot": ("arc_easy", 10),
    "marin_arc_challenge_10shot": ("arc_challenge", 10),
    "marin_boolq_10shot": ("boolq", 10),
    "marin_commonsense_qa_10shot": ("commonsense_qa", 10),
    "marin_copa_0shot": ("copa", 0),
    "marin_hellaswag_0shot": ("hellaswag", 0),
    "marin_hellaswag_10shot": ("hellaswag", 10),
    "marin_lambada_openai_0shot": ("lambada_openai", 0),
    "marin_openbookqa_0shot": ("openbookqa", 0),
    "marin_piqa_10shot": ("piqa", 10),
    "marin_wsc273_0shot": ("wsc273", 0),
    "marin_winogrande_0shot": ("winogrande", 0),
}
TASK_ALIASES = {
    # Match Marin's source CORE_TASKS aliases exactly.  The unlisted paper
    # families retain their output-directory name as the result alias.
    "marin_agieval_lsat_ar_3shot": None,
    "marin_arc_easy_10shot": None,
    "marin_arc_challenge_10shot": None,
    "marin_boolq_10shot": None,
    "marin_commonsense_qa_10shot": None,
    "marin_copa_0shot": None,
    "marin_hellaswag_0shot": "hellaswag_0shot",
    "marin_hellaswag_10shot": "hellaswag_10shot",
    "marin_lambada_openai_0shot": None,
    "marin_openbookqa_0shot": None,
    "marin_piqa_10shot": None,
    "marin_wsc273_0shot": None,
    "marin_winogrande_0shot": None,
}


def model_config(model: str) -> VertiKVLlamaConfig:
    baseline = map_tag_to_model[model]
    values = {
        field.name: getattr(baseline, field.name)
        for field in dataclasses.fields(VertiKVLlamaConfig)
        if hasattr(baseline, field.name)
    }
    return dataclasses.replace(
        VertiKVLlamaConfig(**values),
        reference_checkpoint=None,
        tokenizer=str(TOKENIZER),
        attn_backend=AttentionBackend.VANILLA,
        flash_attention_block_size=None,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("130m", "300m", "520m"), required=True)
    parser.add_argument("--family", choices=tuple(TASKS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--eval-batch", type=int, default=1)
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    args = parser.parse_args()

    if not (args.checkpoint / "metadata.json").is_file():
        raise RuntimeError(f"checkpoint metadata is missing: {args.checkpoint}")
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    task_name, shots = TASKS[args.family]
    # Levanter's rename helper expects a TaskConfig to resolve to one entry;
    # Arithmetic is a native ten-subtask group, so preserve it as a string.
    task_spec = [task_name] if args.family == "arithmetic" else [
        TaskConfig(task=task_name, task_alias=TASK_ALIASES.get(args.family, args.family), num_fewshot=shots)
    ]
    trainer = TrainerConfig(
        id=f"vertikv-{args.model}-{args.family}",
        tracker=NoopConfig(),
        log_dir=args.output / "levanter_logs",
        mp=jmp.get_policy("p=f32,c=bfloat16" if args.precision == "bf16" else "p=f32,c=f16"),
        train_batch_size=args.eval_batch,
        per_device_parallelism=args.eval_batch,
        per_device_eval_parallelism=args.eval_batch,
        fsdp_axis=None,
        tensor_parallel_axes=None,
        replica_ici_axis_size=1,
        replica_dcn_axis_size=1,
        model_axis_size=1,
        ray=RayConfig(address=None, start_workers=False, auto_start_cluster=False),
        require_accelerator=True,
        shutdown_at_exit=False,
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    config = EvalHarnessMainConfig(
        eval_harness=LmEvalHarnessConfig(
            task_spec=task_spec,
            max_examples=args.limit,
            max_eval_length=4096,
            log_samples=False,
            bootstrap_iters=0,
        ),
        tokenizer=str(TOKENIZER),
        checkpoint_path=str(args.checkpoint),
        checkpoint_is_hf=False,
        trainer=trainer,
        model=model_config(args.model),
    )
    # Materialize task data before restoring the model. Hugging Face downloads
    # for MMLU/Arithmetic span many files and may make partial progress across
    # transient proxy failures; retries reuse the local datasets cache.
    for attempt in range(1, 7):
        try:
            config.eval_harness.to_task_dict()
            break
        except Exception:
            if attempt == 6:
                raise
            print(f"dataset prefetch attempt {attempt}/6 failed; retrying", flush=True)
            time.sleep(5)
    result = run_eval_harness_main(config)
    destination = args.output / "results.json"
    temporary = destination.with_suffix(".json.partial")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, destination)
    (args.output / "COMPLETE").write_text("complete\n")
    print(f"COMPLETE family={args.family} results={destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
