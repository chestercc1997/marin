#!/usr/bin/env python3
"""Evaluate one final HF checkpoint on the local Paloma c4_en cache."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from transformers import LlamaConfig as HfLlamaConfig

from levanter.compat.hf_checkpoints import RepoRef
from levanter.data.text import LMMixtureDatasetConfig, UrlDatasetSourceConfig
from levanter.distributed import RayConfig
from levanter.main.eval_lm import EvalLmConfig, main as eval_lm
from levanter.models.llama import LlamaConfig
from levanter.tracker import Tracker, TrackerConfig
from levanter.trainer import TrainerConfig


MARIN_ROOT = repo_path()
TOKENIZER = str(MARIN_ROOT / "data/tokenizer/llama3_1_8b")
PALOMA_C4_EN = str(MARIN_ROOT / "data/tokenized/paloma/c4_en")


class JsonTracker(Tracker):
    name = "json"

    def __init__(self, output: Path, metadata: dict[str, Any]):
        self.output = output
        self.metrics: dict[str, Any] = {"metadata": metadata}

    def log_hyperparameters(self, hparams: dict[str, Any]) -> None:
        pass

    def log(self, metrics: Mapping[str, Any], *, step: Optional[int], commit: Optional[bool] = None) -> None:
        del step, commit
        for key, value in metrics.items():
            array = np.asarray(value)
            self.metrics[key] = array.item() if array.ndim == 0 else array.tolist()

    def log_summary(self, metrics: dict[str, Any]) -> None:
        self.log(metrics, step=None)

    def log_artifact(self, artifact_path, *, name=None, type=None) -> None:
        pass

    def finish(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(self.metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@dataclass
class JsonTrackerConfig(TrackerConfig):
    output: Path
    metadata: dict[str, Any]

    def init(self, run_id: Optional[str]) -> Tracker:
        del run_id
        return JsonTracker(self.output, self.metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", required=True, choices=("130m", "300m", "520m"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-eval-batches", type=int)
    args = parser.parse_args()

    hf_config = HfLlamaConfig.from_pretrained(args.checkpoint, local_files_only=True)
    model = LlamaConfig.from_hf_config(hf_config)
    model = replace(model, reference_checkpoint=str(args.checkpoint), tokenizer=TOKENIZER)

    dataset_name = "paloma/c4_en"
    data = LMMixtureDatasetConfig(
        tokenizer=TOKENIZER,
        cache_dir=None,
        configs={
            dataset_name: UrlDatasetSourceConfig(
                cache_dir=PALOMA_C4_EN,
                tags=[dataset_name],
            )
        },
        train_weights={dataset_name: 0.0},
    )
    metadata = {
        "size": args.size,
        "checkpoint": str(args.checkpoint),
        "dataset": dataset_name,
        "dataset_cache": PALOMA_C4_EN,
        "max_eval_batches": args.max_eval_batches,
    }
    trainer = TrainerConfig(
        tracker=JsonTrackerConfig(args.output, metadata),
        ray=RayConfig(auto_start_cluster=False),
        per_device_eval_parallelism=1,
        allow_nondivisible_batch_size=True,
        max_eval_batches=args.max_eval_batches,
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    eval_lm(
        EvalLmConfig(
            hf_checkpoint=RepoRef.from_string(str(args.checkpoint)),
            model=model,
            data=data,
            trainer=trainer,
        )
    )


if __name__ == "__main__":
    main()
