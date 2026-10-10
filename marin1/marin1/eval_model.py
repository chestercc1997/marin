"""Native checkpoint inference shared by downstream and held-out evaluation."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ModelConfig, load_train_config
from .model import MarinCausalLM


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint: Path, device: str, *, allow_partial: bool = False):
    checkpoint = checkpoint.resolve()
    if checkpoint.is_dir():
        checkpoint /= "checkpoint.pt"
    # Only trusted, self-produced training checkpoints are accepted by this CLI.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    recipe_path = ROOT / "configs/official_1x.json"
    recipe_hash = (payload.get('identity') or {}).get('recipe_sha256')
    if recipe_hash:
        candidates = [recipe_path, ROOT / 'configs/official_8x_1p2b.json',
                      ROOT / 'configs/vertikv_1x.json']
        matches = [path for path in candidates if path.is_file() and sha256(path) == recipe_hash]
        if not matches and not allow_partial:
            raise ValueError('formal checkpoint recipe hash is not present in this deployment')
        if matches:
            recipe_path = matches[0]
    recipe, _ = load_train_config(
        recipe_path, model_size=payload["model_size"],
        variant=payload["variant"], mode="full", micro_batch_size=1, seed=6198,
        activation_checkpointing=False,
    )
    if not allow_partial and payload["step"] != recipe.full_total_steps:
        raise ValueError("formal evaluation requires the final checkpoint; use --allow-partial for diagnostics")
    config = ModelConfig(**payload["model_config"]) if "model_config" in payload else recipe.model
    if config.variant != payload["variant"]:
        raise ValueError("checkpoint variant disagrees with model_config")
    config = dataclasses.replace(config, activation_checkpointing=False)
    architecture = dataclasses.replace(config, attention_backend="sdpa")
    if not allow_partial and architecture != recipe.model:
        raise ValueError("formal checkpoint architecture differs from the official model recipe")
    model = MarinCausalLM(config)
    model.load_state_dict(payload["model"], strict=True)
    # Preserve the scorer math used by historical checkpoints.
    model.aligned_compute = ((payload.get("identity") or {}).get("training_protocol") == "levanter_aligned_v1")
    for layer in model.layers:
        layer.attention.rope.float32_rotation = model.aligned_compute
    model = model.to(device).eval()
    metadata = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "step": payload["step"], "model_size": payload["model_size"],
        "variant": payload["variant"], "model_config": dataclasses.asdict(config),
        "training_identity": payload.get("identity"),
        "partial_checkpoint": payload["step"] != recipe.full_total_steps or architecture != recipe.model,
    }
    return model, metadata


class NativeScorer:
    def __init__(self, model, tokenizer, *, batch_size=1, precision="bf16", tokenization="hf"):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if precision not in {"bf16", "fp32"} or tokenization not in {"hf", "levanter"}:
            raise ValueError("unsupported precision/tokenization")
        self.model, self.tokenizer = model.eval(), tokenizer
        self.device = next(model.parameters()).device
        self.batch_size, self.precision, self.tokenization = batch_size, precision, tokenization
        self.max_length = model.config.sequence_length
        self.truncated_requests = 0

    def encode_pair(self, context, continuation):
        if self.tokenization == "hf":
            # Same boundary handling and no implicit BOS as pinned HFLM.
            spaces = len(context) - len(context.rstrip())
            if spaces:
                continuation, context = context[-spaces:] + continuation, context[:-spaces]
            encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)
            if not context:
                prefix = getattr(self.tokenizer, "bos_token_id", None)
                if prefix is None:
                    prefix = self.tokenizer.eos_token_id
                return [prefix], encode(continuation)
        else:
            # Historical Levanter uses tokenizer defaults (including its BOS)
            # and separately tokenizes context and the concatenated string.
            encode = self.tokenizer.encode
        whole, prefix = encode(context + continuation), encode(context)
        suffix = whole[len(prefix):]
        return prefix, suffix

    @torch.inference_mode()
    def score_tokens(self, pairs):
        prepared = []
        results = [None] * len(pairs)
        for index, (context, continuation) in enumerate(pairs):
            if not continuation:
                results[index] = (0.0, True)
                continue
            if not context:
                context = [self.tokenizer.eos_token_id]
            # HFLM keeps max_length inputs plus the last predicted token;
            # Levanter packs max_length total tokens and masks the last logit.
            capacity = self.max_length + (self.tokenization == "hf")
            combined = context + continuation
            trim = max(0, len(combined) - capacity)
            self.truncated_requests += int(trim > 0)
            if self.tokenization == "hf" and len(continuation) > self.max_length:
                raise ValueError("continuation exceeds the model context length")
            combined = combined[trim:]
            first_target = max(1, len(context) - trim)
            prepared.append((index, combined[:-1], combined[first_target:], first_target - 1))
        prepared.sort(key=lambda item: len(item[1]), reverse=True)
        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start:start + self.batch_size]
            length = max(len(item[1]) for item in batch)
            tokens = torch.full((len(batch), length), self.tokenizer.eos_token_id,
                                dtype=torch.long, device=self.device)
            for row, (_, inputs, _, _) in enumerate(batch):
                tokens[row, :len(inputs)] = torch.tensor(inputs, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.precision == "bf16" and self.device.type == "cuda"):
                logits = self.model(tokens).logits
            for row, (index, _, targets, offset) in enumerate(batch):
                selected = logits[row, offset:offset + len(targets)].float()
                labels = torch.tensor(targets, dtype=torch.long, device=self.device)
                loss = F.cross_entropy(selected, labels, reduction="sum")
                results[index] = (-float(loss), bool((selected.argmax(-1) == labels).all()))
        return results

    def loglikelihood(self, pairs):
        return self.score_tokens([self.encode_pair(*pair) for pair in pairs])
