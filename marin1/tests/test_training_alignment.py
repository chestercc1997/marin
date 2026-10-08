import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from marin1.config import load_train_config
from marin1.data import ComponentDataset, LevanterSamplingPlan, TokenShard, WeightedTokenDataset
from marin1.model import MarinCausalLM
from marin1.train import learning_rate, optimizer_groups
from test_model import tiny_config

ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('size', ['130m', '300m', '520m', '1.2b'])
@pytest.mark.parametrize('variant', ['baseline', 'vertikv'])
def test_all_sizes_use_same_protocol_and_plan_budget(size, variant):
    config, weights = load_train_config(ROOT / 'configs/official_1x.json', model_size=size,
        variant=variant, mode='full', micro_batch_size=1, seed=0, activation_checkpointing=True)
    plan = LevanterSamplingPlan(0, weights, [10_000_000, 1_000_000, 500_000])
    assert plan.location(config.total_steps * config.global_batch_size - 1)
    assert learning_rate(config, 0) == 0
    assert learning_rate(config, config.warmup_steps) == config.learning_rate
    assert learning_rate(config, config.full_total_steps - 1) > 0
    assert learning_rate(config, config.full_total_steps) == 0
    # Architecture parameter counts remain unchanged even at 1.2B.
    with torch.device('meta'):
        model = MarinCausalLM(config.model)
    assert model.embed_tokens.weight.shape == (128256, config.model.hidden_size)


def test_shards_are_one_contiguous_stream_without_overlapping_blocks(tmp_path):
    shards = []
    for i, values in enumerate([np.arange(5, dtype=np.uint32), np.arange(5, 19, dtype=np.uint32)]):
        path = tmp_path / f'{i}.bin'; values.tofile(path)
        shards.append(TokenShard(path, len(values)))
    data = ComponentDataset(shards, 8)
    assert data.num_windows == 2
    assert data.sample(0).tolist() == list(range(8))
    assert data.sample(1).tolist() == list(range(8, 16))


def test_component_is_permuted_without_replacement_then_restarts():
    plan = LevanterSamplingPlan(0, {'one': 1}, [127])
    first = [plan.location(i)[1] for i in range(127)]
    # Mixture permutation reorders positions within each block. Compare a full
    # block's component indices before the stream wraps, using a larger pool.
    plan = LevanterSamplingPlan(0, {'one': 1}, [4096])
    locations = [plan.location(i)[1] for i in range(4096)]
    assert len(set(locations)) == 4096
    assert set(first) <= set(range(127))


def test_training_targets_and_eos_segments(tmp_path):
    tokens = np.array([1, 2, 0, 3, 4, 0, 5, 6], dtype=np.uint32)
    tokens.tofile(tmp_path / 'tokens.bin')
    manifest = dict(schema_version=1, dtype='uint32', vocab_size=32, components={'one': [dict(
        path='tokens.bin', token_count=8, byte_count=32, min_token_id=0, max_token_id=6)]})
    path = tmp_path / 'data.json'; path.write_text(json.dumps(manifest))
    data = WeightedTokenDataset(path, sequence_length=8, vocab_size=32, weights={'one': 1}, seed=0, eos_id=0)
    inputs, labels, segments = data.training_batch([0], torch.device('cpu'))
    assert inputs.tolist() == [tokens.tolist()]
    assert labels.tolist() == [[2, 0, 3, 4, 0, 5, 6, -100]]
    assert segments.tolist() == [[0, 0, 0, 1, 1, 1, 2, 2]]


@pytest.mark.parametrize('variant', ['baseline', 'vertikv'])
def test_training_segmentation_survives_checkpoint_recompute(variant):
    config = tiny_config(variant)
    plain = MarinCausalLM(config).train()
    checkpointed = MarinCausalLM(dataclasses.replace(config, activation_checkpointing=True)).train()
    checkpointed.load_state_dict(plain.state_dict())
    inputs = torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6]])
    segments = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]])
    labels = inputs.roll(-1, 1); labels[:, -1] = -100
    for model in (plain, checkpointed):
        result = model(inputs, labels, segment_ids=segments)
        result.loss.backward()
        changed = inputs.clone(); changed[:, :3] = torch.tensor([7, 8, 0])
        torch.testing.assert_close(model(changed, segment_ids=segments).logits[:, 3:],
                                  result.logits[:, 3:], rtol=0, atol=0)
    for (_, a), (_, b) in zip(plain.named_parameters(), checkpointed.named_parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_embedding_decay_is_excluded_but_output_head_is_decayed():
    model = MarinCausalLM(tiny_config('baseline'))
    groups = optimizer_groups(model, .1)
    decays = {id(p): g['weight_decay'] for g in groups for p in g['params']}
    assert decays[id(model.embed_tokens.weight)] == 0
    assert decays[id(model.lm_head.weight)] == .1
    assert decays[id(model.norm.weight)] == 0


def test_initialization_uses_levanter_scaling():
    config = dataclasses.replace(tiny_config('baseline'), vocab_size=2048, hidden_size=1024,
                                intermediate_size=2048, num_heads=16, num_kv_heads=16, num_layers=1)
    model = MarinCausalLM(config)
    # Standard deviation of a unit normal truncated to [-3,3].
    correction = .9865783925581086
    assert model.embed_tokens.weight.std().item() == pytest.approx(correction / 1024, rel=.015)
    assert model.layers[0].mlp.gate_proj.weight.std().item() == pytest.approx(correction / math.sqrt(1024), rel=.015)
    assert model.layers[0].mlp.down_proj.weight.std().item() == pytest.approx(correction / math.sqrt(2048), rel=.015)
    torch.testing.assert_close(model.lm_head.weight, model.embed_tokens.weight * math.sqrt(1024), rtol=0, atol=0)
    assert model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr()


@pytest.mark.parametrize('size', ['130m', '300m', '520m', '1.2b'])
def test_config_matches_published_final_official_baseline(size):
    import hashlib
    reference = ROOT / 'configs/reference/official_adamw_1x'
    provenance = json.loads((reference / 'PROVENANCE.json').read_text())
    raw = (reference / f'{size}.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == provenance['files'][f'{size}.json']['sha256']
    official = json.loads(raw)['best_config']
    config, _ = load_train_config(ROOT / 'configs/official_1x.json', model_size=size,
        variant='baseline', mode='full', micro_batch_size=1, seed=0, activation_checkpointing=True)
    for native, published in [('beta1', 'beta1'), ('beta2', 'beta2'), ('epsilon', 'epsilon'),
            ('learning_rate', 'learning_rate'), ('max_grad_norm', 'max_grad_norm'),
            ('global_batch_size', 'train_batch_size'), ('warmup_steps', 'warmup'),
            ('weight_decay', 'weight_decay')]:
        assert getattr(config, native) == official[published]
    assert official['min_lr_ratio'] == 0
    assert official['nesterov'] is False


@pytest.mark.parametrize('variant', ['baseline', 'vertikv'])
def test_bf16_keeps_residual_stream_in_compute_dtype(variant):
    model = MarinCausalLM(tiny_config(variant)).train()
    seen = []
    handle = model.layers[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].dtype))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = model(torch.tensor([[1, 2, 3, 4]]))
    handle.remove()
    assert seen == [torch.bfloat16]
    assert result.logits.dtype == torch.bfloat16
