from __future__ import annotations

import torch

from marin1.config import ModelConfig
from marin1.model import MarinCausalLM, count_parameters, vertikv_added_parameter_count


def tiny_config(variant: str, *, checkpointing: bool = False) -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        sequence_length=8,
        hidden_size=16,
        intermediate_size=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        variant=variant,
        activation_checkpointing=checkpointing,
    )


def test_vertikv_parameter_increment_matches_contract() -> None:
    torch.manual_seed(1)
    baseline = MarinCausalLM(tiny_config("baseline"))
    vertikv = MarinCausalLM(tiny_config("vertikv"))
    assert count_parameters(vertikv) - count_parameters(baseline) == vertikv_added_parameter_count(
        tiny_config("vertikv")
    )


def test_forward_and_backward_for_both_variants() -> None:
    tokens = torch.randint(0, 32, (2, 8))
    labels = torch.randint(0, 32, (2, 8))
    for variant in ("baseline", "vertikv"):
        model = MarinCausalLM(tiny_config(variant, checkpointing=True)).train()
        output = model(tokens, labels)
        assert output.logits.shape == (2, 8, 32)
        assert output.loss is not None and torch.isfinite(output.loss)
        output.loss.backward()
        assert all(parameter.grad is not None for parameter in model.parameters())


def test_vertikv_initialization() -> None:
    model = MarinCausalLM(tiny_config("vertikv"))
    attention = model.layers[0].attention
    assert torch.equal(attention.k_write_gate_proj.bias, torch.zeros_like(attention.k_write_gate_proj.bias))
    assert torch.equal(attention.v_write_gate_proj.bias, torch.zeros_like(attention.v_write_gate_proj.bias))
    assert torch.equal(attention.k_read_gate_proj.bias, torch.full_like(attention.k_read_gate_proj.bias, -2.0))
    assert torch.equal(attention.v_read_gate_proj.bias, torch.full_like(attention.v_read_gate_proj.bias, -2.0))
    assert attention.k_write_gate_proj.weight.abs().sum() > 0
    assert attention.v_write_gate_proj.weight.abs().sum() > 0
    assert attention.k_retention_logit.item() == 0.0
    assert attention.v_retention_logit.item() == 0.0
