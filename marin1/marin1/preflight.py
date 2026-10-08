from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import load_train_config
from .data import WeightedTokenDataset
from .model import MarinCausalLM, count_parameters, vertikv_added_parameter_count


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--variant", choices=("baseline", "vertikv"), default="vertikv")
    parser.add_argument("--model-size", choices=("130m", "300m", "520m", "1.2b"), default="130m")
    parser.add_argument("--gpu-count", type=int, required=True)
    args = parser.parse_args()
    config, weights = load_train_config(
        PROJECT_ROOT / "configs/official_1x.json",
        model_size=args.model_size,
        variant=args.variant,
        mode="smoke10",
        micro_batch_size=1,
        seed=6198,
        activation_checkpointing=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != args.gpu_count:
        raise RuntimeError(
            f"visible CUDA device count {torch.cuda.device_count()} does not match requested {args.gpu_count}"
        )
    if config.global_batch_size % args.gpu_count:
        raise RuntimeError("global batch is not divisible by GPU count")
    dataset = WeightedTokenDataset(
        args.data_manifest.resolve(),
        sequence_length=config.model.sequence_length,
        vocab_size=config.model.vocab_size,
        weights=weights,
        seed=config.seed,
    )
    sample = dataset.sample(0)
    if sample.shape != (config.model.sequence_length + 1,) or sample.dtype != torch.int64:
        raise RuntimeError(f"unexpected token sample: shape={sample.shape} dtype={sample.dtype}")
    # Build on meta so preflight validates the complete parameter topology without allocating a full model.
    with torch.device("meta"):
        model = MarinCausalLM(config.model)
    report = {
        "state": "READY",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        "variant": args.variant,
        "model_size": args.model_size,
        "parameters": count_parameters(model),
        "vertikv_added_parameters": (
            vertikv_added_parameter_count(config.model) if args.variant == "vertikv" else 0
        ),
        "data_manifest": str(args.data_manifest.resolve()),
        "sample_min": int(sample.min()),
        "sample_max": int(sample.max()),
        "jax_installed_or_required": False,
        "ray_installed_or_required": False,
    }
    if report["sample_min"] < 0 or report["sample_max"] >= config.model.vocab_size:
        raise RuntimeError(f"token IDs are outside model vocabulary: {report}")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
