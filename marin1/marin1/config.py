from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    sequence_length: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    initializer_range: float = 0.02
    rms_norm_epsilon: float = 1e-5
    rope_theta: float = 10_000.0
    variant: str = "baseline"
    activation_checkpointing: bool = True
    attention_backend: str = "sdpa"
    vertikv_gate_init_std: float = 0.02
    vertikv_write_bias: float = 0.0
    vertikv_read_bias: float = -2.0
    vertikv_retention_logit: float = 0.0
    vertikv_state_precision: str = "compute"

    def __post_init__(self) -> None:
        if self.vertikv_state_precision not in {"compute", "fp32"}:
            raise ValueError("VertiKV state precision must be compute or fp32")
        for name in ("vertikv_gate_init_std", "vertikv_write_bias", "vertikv_read_bias", "vertikv_retention_logit"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError("non-finite gate configuration: " + name)
        if self.vertikv_gate_init_std < 0:
            raise ValueError("gate initialization standard deviation must be nonnegative")
        if self.attention_backend not in {"sdpa", "flash_varlen"}:
            raise ValueError(f"unknown attention backend: {self.attention_backend}")
        if self.variant not in {"baseline", "vertikv"}:
            raise ValueError(f"unknown model variant: {self.variant}")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig
    model_size: str
    mode: str
    total_steps: int
    full_total_steps: int
    global_batch_size: int
    micro_batch_size: int
    learning_rate: float
    weight_decay: float
    beta1: float
    beta2: float
    epsilon: float
    warmup_steps: int
    max_grad_norm: float
    seed: int


def load_train_config(
    contract_path: Path,
    *,
    model_size: str,
    variant: str,
    mode: str,
    micro_batch_size: int,
    seed: int,
    activation_checkpointing: bool,
    attention_backend: str = "sdpa",
) -> tuple[TrainConfig, dict[str, float]]:
    contract = json.loads(contract_path.read_text())
    readiness = contract.get("training_readiness")
    if readiness and readiness.get("state") != "READY":
        raise ValueError("training recipe is not ready: " + readiness.get("reason", "unverified recipe"))
    if model_size not in contract["models"]:
        raise ValueError(f"unknown model size: {model_size}")
    if mode not in {"smoke10", "smoke100", "full"}:
        raise ValueError(f"unknown run mode: {mode}")
    shared = contract["shared"]
    recipe = contract["models"][model_size]
    mode_steps = {"smoke10": 10, "smoke100": 100, "full": recipe["total_steps"]}
    model = ModelConfig(
        vocab_size=shared["vocabulary_size"],
        sequence_length=shared["sequence_length"],
        hidden_size=recipe["hidden_dimension"],
        intermediate_size=recipe["intermediate_dimension"],
        num_layers=shared["layers"],
        num_heads=recipe["attention_heads"],
        num_kv_heads=recipe["kv_heads"],
        initializer_range=shared["initializer_range"],
        rms_norm_epsilon=shared["rms_norm_epsilon"],
        rope_theta=shared["rope_theta"],
        variant=variant,
        activation_checkpointing=activation_checkpointing,
        attention_backend=attention_backend,
        **(contract.get("vertikv", {}) if variant == "vertikv" else {}),
    )
    train = TrainConfig(
        model=model,
        model_size=model_size,
        mode=mode,
        total_steps=mode_steps[mode],
        full_total_steps=recipe["total_steps"],
        global_batch_size=recipe["global_batch_sequences"],
        micro_batch_size=micro_batch_size,
        learning_rate=recipe["learning_rate"],
        weight_decay=recipe["weight_decay"],
        beta1=shared["beta1"],
        beta2=shared["beta2"],
        epsilon=recipe["epsilon"],
        warmup_steps=recipe["warmup_steps"],
        max_grad_norm=recipe.get("max_gradient_norm", shared["max_gradient_norm"]),
        seed=seed,
    )
    return train, {name: float(weight) for name, weight in shared["data_mixture_weights"].items()}
