from __future__ import annotations

import dataclasses

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp

from levanter.layers.attention import AttentionBackend, AttentionMask
from levanter.models.llama import LlamaConfig
from vertikv_marin import (
    VertiKVAdamConfig,
    VertiKVLlamaConfig,
    VertiKVLlamaLMHeadModel,
    vertikv_added_parameter_count,
)
from vertikv_marin.model import VertiKVAttention


def tiny_config(**overrides) -> VertiKVLlamaConfig:
    values = dict(
        seq_len=4,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=4,
        scan_layers=True,
        gradient_checkpointing=False,
        reference_checkpoint=None,
        attn_backend=AttentionBackend.VANILLA,
    )
    values.update(overrides)
    return VertiKVLlamaConfig(**values)


def test_paper_equation_6_parameter_count_for_marin_scales():
    base_130 = LlamaConfig(hidden_dim=512, num_layers=32, num_heads=8, num_kv_heads=8)
    base_300 = LlamaConfig(hidden_dim=768, num_layers=32, num_heads=12, num_kv_heads=12)
    assert vertikv_added_parameter_count(base_130) == 525_376
    assert vertikv_added_parameter_count(base_300) == 1_181_248


def test_retention_logits_are_named_to_survive_microbatch_tree_mapping():
    config = tiny_config()
    model = VertiKVLlamaLMHeadModel.init(hax.Axis("vocab", 128), config, key=jax.random.PRNGKey(11))
    attention = model.transformer.layers.stacked.self_attn
    assert isinstance(attention.k_retention_logit, hax.NamedArray)
    assert isinstance(attention.v_retention_logit, hax.NamedArray)
    assert attention.k_retention_logit.axes == (config.Layers,)
    assert attention.v_retention_logit.axes == (config.Layers,)


def test_write_before_read_matches_paper_equation_5():
    config = tiny_config(num_layers=1)
    attention = VertiKVAttention.init(config.attention_config(), key=jax.random.PRNGKey(0))

    # Zero projection weights make all four gates depend only on their biases:
    # write=sigmoid(0)=0.5, read=sigmoid(-2), alpha=sigmoid(0)=0.5.
    for field in (
        "k_write_gate_proj",
        "v_write_gate_proj",
        "k_read_gate_proj",
        "v_read_gate_proj",
    ):
        projection = getattr(attention, field)
        projection = dataclasses.replace(projection, weight=hax.zeros(projection.weight.axes))
        attention = dataclasses.replace(attention, **{field: projection})

    Batch = hax.Axis("batch", 1)
    hidden = hax.ones((Batch, config.Pos, config.Embed))
    state_axes = (Batch, config.Pos, attention.config.KVHeads, attention.config.HeadSize)
    k_old = hax.full(state_axes, 2.0)
    v_old = hax.full(state_axes, -1.0)
    k_layer = hax.full(state_axes, 4.0)
    v_layer = hax.full(state_axes, 3.0)

    k_state, v_state, k_fused, v_fused = attention._update_and_read(
        hidden, k_layer, v_layer, k_old, v_old
    )
    expected_k_state = 0.75 * k_old + 0.5 * k_layer
    expected_v_state = 0.75 * v_old + 0.5 * v_layer
    read = float(jax.nn.sigmoid(jnp.asarray(-2.0)))
    expected_k_fused = (1.0 - read) * k_layer + read * attention.k_state_norm(expected_k_state)
    expected_v_fused = (1.0 - read) * v_layer + read * attention.v_state_norm(expected_v_state)

    assert jnp.allclose(k_state.array, expected_k_state.array)
    assert jnp.allclose(v_state.array, expected_v_state.array)
    assert jnp.allclose(k_fused.array, expected_k_fused.array)
    assert jnp.allclose(v_fused.array, expected_v_fused.array)


def test_initialization_forward_and_gate_gradients_are_finite():
    config = tiny_config()
    Vocab = hax.Axis("vocab", 128)
    Batch = hax.Axis("batch", 1)
    model = VertiKVLlamaLMHeadModel.init(Vocab, config, key=jax.random.PRNGKey(1))
    stacked_attention = model.transformer.layers.stacked.self_attn
    assert jnp.all(stacked_attention.k_write_gate_proj.bias.array == 0.0)
    assert jnp.all(stacked_attention.v_write_gate_proj.bias.array == 0.0)
    assert jnp.all(stacked_attention.k_read_gate_proj.bias.array == -2.0)
    assert jnp.all(stacked_attention.v_read_gate_proj.bias.array == -2.0)
    assert jnp.all(stacked_attention.k_retention_logit.array == 0.0)
    assert jnp.all(stacked_attention.v_retention_logit.array == 0.0)
    assert jnp.any(stacked_attention.k_write_gate_proj.weight.array != 0.0)

    input_ids = hax.named(jnp.arange(config.seq_len, dtype=jnp.int32)[None, :], (Batch, config.Pos))

    def loss_fn(candidate):
        logits = candidate(input_ids, AttentionMask.causal(), key=jax.random.PRNGKey(2))
        return jnp.mean(jnp.square(logits.array))

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    assert jnp.isfinite(loss)
    gate_grad = grads.transformer.layers.stacked.self_attn.k_write_gate_proj.weight.array
    retention_grad = grads.transformer.layers.stacked.self_attn.v_retention_logit.array
    assert jnp.all(jnp.isfinite(gate_grad)) and jnp.any(gate_grad != 0.0)
    assert jnp.all(jnp.isfinite(retention_grad)) and jnp.any(retention_grad != 0.0)


def test_plain_marin_state_dict_initializes_only_missing_vertikv_parameters():
    config = tiny_config()
    attention = VertiKVAttention.init(config.attention_config(), key=jax.random.PRNGKey(7))
    baseline = {}
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        projection = getattr(attention, name)
        # Make the supplied backbone observably different from the fresh
        # template, exactly as a pretrained Marin checkpoint will be.
        projection = dataclasses.replace(projection, weight=projection.weight + 1.0)
        baseline.update(projection.to_state_dict(f"attn.{name}"))

    loaded = attention.from_state_dict(baseline, "attn")
    assert jnp.array_equal(loaded.q_proj.weight.array, attention.q_proj.weight.array + 1.0)
    assert jnp.any(loaded.k_write_gate_proj.weight.array != 0.0)
    assert jnp.all(loaded.k_write_gate_proj.bias.array == 0.0)
    assert jnp.all(loaded.k_read_gate_proj.bias.array == -2.0)
    assert jnp.all(loaded.k_retention_logit.array == 0.0)


def test_optimizer_updates_backbone_and_vertikv_parameters_with_same_recipe():
    config = tiny_config()
    model = VertiKVLlamaLMHeadModel.init(hax.Axis("vocab", 128), config, key=jax.random.PRNGKey(3))
    optimizer = VertiKVAdamConfig(
        learning_rate=1e-3,
        weight_decay=0.0,
        max_grad_norm=None,
        warmup=0,
        min_lr_ratio=1.0,
        schedule_train_steps=10,
    ).build(10)
    params = eqx.filter(model, eqx.is_inexact_array)
    grads = jax.tree_util.tree_map(lambda value: None if value is None else jnp.ones_like(value), params)
    updates, _ = optimizer.update(grads, optimizer.init(params), params)
    base_update = updates.transformer.layers.stacked.self_attn.q_proj.weight.array
    gate_update = updates.transformer.layers.stacked.self_attn.k_write_gate_proj.weight.array
    retention_update = updates.transformer.layers.stacked.self_attn.k_retention_logit.array
    assert jnp.any(base_update != 0.0)
    assert jnp.any(gate_update != 0.0)
    assert jnp.any(retention_update != 0.0)
    assert jnp.allclose(
        jnp.mean(jnp.abs(gate_update)),
        jnp.mean(jnp.abs(retention_update)),
        rtol=1e-4,
    )
    assert jnp.allclose(
        jnp.mean(jnp.abs(base_update)),
        jnp.mean(jnp.abs(gate_update)),
        rtol=1e-4,
    )
    updated = jax.tree_util.tree_map(
        lambda param, update: None if param is None else param + update,
        params,
        updates,
    )
    assert not jnp.array_equal(
        updated.transformer.layers.stacked.self_attn.q_proj.weight.array,
        params.transformer.layers.stacked.self_attn.q_proj.weight.array,
    )


if __name__ == "__main__":
    tests = [
        test_paper_equation_6_parameter_count_for_marin_scales,
        test_retention_logits_are_named_to_survive_microbatch_tree_mapping,
        test_write_before_read_matches_paper_equation_5,
        test_initialization_forward_and_gate_gradients_are_finite,
        test_plain_marin_state_dict_initializes_only_missing_vertikv_parameters,
        test_optimizer_updates_backbone_and_vertikv_parameters_with_same_recipe,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
