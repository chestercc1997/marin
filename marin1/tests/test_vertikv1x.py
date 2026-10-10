import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from marin1.baseline1x import resolved_profile
from marin1.config import load_train_config
from marin1.model import MarinCausalLM, vertikv_added_parameter_count
from marin1.train import optimizer_groups
from test_baseline1x_profile import allocation, profile
from test_model import tiny_config

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'configs/vertikv_1x.json'


def configured_tiny(checkpointing=False, state_precision='fp32'):
    gates = json.loads(RECIPE.read_text())['vertikv']
    gates['vertikv_state_precision'] = state_precision
    return dataclasses.replace(tiny_config('vertikv'), activation_checkpointing=checkpointing, **gates)


def test_vertikv_launch_ignores_inherited_baseline_identity(tmp_path):
    path = profile(tmp_path)
    data = json.loads(path.read_text()); data['MARIN1_RUN_ID'] = '1p2b-vertikv-test'
    path.write_text(json.dumps(data))
    env, info = resolved_profile(dict(allocation(), MARIN1_RUN_ID='baseline-old',
        MARIN1_VARIANT='baseline', MARIN1_CONTRACT='old.json'), path, variant='vertikv')
    assert env['MARIN1_VARIANT'] == 'vertikv'
    assert env['MARIN1_RUN_ID'] == '1p2b-vertikv-test'
    assert env['MARIN1_CONTRACT'] == str(RECIPE)
    assert info['gates']['vertikv_state_precision'] == 'compute'
    assert info['gates']['vertikv_gate_init_std'] == .02
    assert info['accumulation'] == 16 and info['node_rank'] == 1
    data['MARIN1_RUN_ID'] = 'baseline-old'; path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='own vertikv run ID'):
        resolved_profile(allocation(), path, variant='vertikv')


def test_calibration_accepts_vertikv_and_still_rejects_schedule_or_gate_drift(tmp_path):
    spec = importlib.util.spec_from_file_location('calibration_vertikv', ROOT/'tools/calibrate_1p2b_baseline.py')
    calibration = importlib.util.module_from_spec(spec); spec.loader.exec_module(calibration)
    from test_calibrate_1p2b_baseline import contract
    cfg = contract(); cfg['variant'] = 'vertikv'
    cfg['identity']['recipe_sha256'] = hashlib.sha256(RECIPE.read_bytes()).hexdigest()
    official = calibration.read_reference(calibration.DEFAULT_REFERENCE)
    local = {100: dict(step=100, loss=7., learning_rate=float(official[100]['optim/learning_rate']))}
    errors, lr_errors, rows = calibration.compare(cfg, local, official, RECIPE, 'vertikv')
    assert not errors and not lr_errors and len(rows) == 1
    assert calibration.configuration_errors(cfg, RECIPE)  # baseline remains strict
    modified = json.loads(RECIPE.read_text()); modified['vertikv']['vertikv_read_bias'] = 0
    path = tmp_path/'modified.json'; path.write_text(json.dumps(modified))
    cfg['identity']['recipe_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert calibration.configuration_errors(cfg, path, 'vertikv') == [
        'recipe.vertikv differs from the pinned VertiKV gate configuration']
    cfg['warmup_steps'] = 1000
    assert len(calibration.configuration_errors(cfg, path, 'vertikv')) == 2


def test_zero_input_gate_values_and_fp32_depth_recurrence():
    model = MarinCausalLM(configured_tiny())
    attention = model.layers[0].attention
    hidden = torch.zeros(1, 4, model.config.hidden_size)
    shape = (1, 4, model.config.num_kv_heads, model.config.hidden_size // model.config.num_heads)
    key = torch.ones(shape, dtype=torch.bfloat16); value = 2 * key
    state = torch.full(shape, 3., dtype=torch.bfloat16)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        fused_k, fused_v, next_k, next_v = attention._project_vertikv(hidden, key, value, state, state)
    # write=.5, alpha=.5: new state = .75*old + .5*projected KV.
    torch.testing.assert_close(next_k, torch.full(shape, 2.75), rtol=0, atol=0)
    torch.testing.assert_close(next_v, torch.full(shape, 3.25), rtol=0, atol=0)
    assert next_k.dtype == next_v.dtype == torch.float32
    assert fused_k.dtype == fused_v.dtype == torch.bfloat16
    read = torch.sigmoid(torch.tensor(-2.))
    expected_v = ((1-read)*value.float()+read*attention.v_state_norm(next_v)).bfloat16()
    torch.testing.assert_close(fused_v, expected_v, rtol=0, atol=0)
    decays = {id(p): group['weight_decay'] for group in optimizer_groups(model, .2) for p in group['params']}
    assert decays[id(attention.k_write_gate_proj.weight)] == .2
    assert decays[id(attention.k_read_gate_proj.bias)] == decays[id(attention.k_retention_logit)] == 0


@pytest.mark.parametrize('precision', [torch.float32, torch.bfloat16])
def test_fp32_state_checkpoint_recompute_gradients_and_eos_isolation(precision):
    torch.manual_seed(11)
    plain = MarinCausalLM(configured_tiny()).train()
    checked = MarinCausalLM(configured_tiny(True)).train(); checked.load_state_dict(plain.state_dict())
    inputs = torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6]])
    labels = inputs.roll(-1, 1); labels[:, -1] = -100
    segments = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]])
    state_dtypes = []
    hook = plain.layers[1].register_forward_pre_hook(lambda module, args: state_dtypes.append(args[1].dtype))
    with torch.autocast('cpu', dtype=precision, enabled=precision == torch.bfloat16):
        results = [model(inputs, labels, segment_ids=segments) for model in (plain, checked)]
        changed = inputs.clone(); changed[:, :3] = torch.tensor([7, 8, 0])
        torch.testing.assert_close(plain(changed, segment_ids=segments).logits[:, 3:], results[0].logits[:, 3:], rtol=0, atol=0)
    hook.remove()
    assert state_dtypes == [torch.float32, torch.float32]
    for result in results:
        assert torch.isfinite(result.loss)
        result.loss.backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), checked.named_parameters()):
        assert a.grad is not None and torch.isfinite(a.grad).all(), name
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_full_1p2b_recipe_keeps_baseline_budget_and_architecture():
    config, _ = load_train_config(RECIPE, model_size='1.2b', variant='vertikv', mode='full',
        micro_batch_size=1, seed=0, activation_checkpointing=True)
    assert config.total_steps == 23040 and config.global_batch_size == 256
    assert config.model.vertikv_gate_init_std == .02
    assert config.model.vertikv_write_bias == config.model.vertikv_retention_logit == 0
    assert config.model.vertikv_read_bias == -2
    assert config.model.vertikv_state_precision == 'compute'
    assert vertikv_added_parameter_count(config.model) == 4721728
    with torch.device('meta'):
        model = MarinCausalLM(config.model)
    assert model.embed_tokens.weight.shape == (128256, 1536)
    assert len(model.layers) == 32


def test_formal_checkpoint_reload_keeps_gate_preset_and_rejects_drift(tmp_path, monkeypatch):
    from marin1 import eval_model
    from test_train_end_to_end import fixture_files
    fixture_files(tmp_path)
    configs = tmp_path/'configs'; configs.mkdir()
    base = json.loads((tmp_path/'recipe.json').read_text())
    (configs/'official_1x.json').write_text(json.dumps(base))
    base['vertikv'] = json.loads(RECIPE.read_text())['vertikv']
    recipe = configs/'vertikv_1x.json'; recipe.write_text(json.dumps(base))
    config, _ = load_train_config(recipe, model_size='130m', variant='vertikv', mode='full',
        micro_batch_size=1, seed=0, activation_checkpointing=True)
    model = MarinCausalLM(config.model)
    payload = dict(model_size='130m', variant='vertikv', step=config.full_total_steps,
        model_config=dataclasses.asdict(config.model), model=model.state_dict(), identity=dict(
        recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(), training_protocol='levanter_aligned_v1'))
    checkpoint = tmp_path/'checkpoint.pt'; torch.save(payload, checkpoint)
    monkeypatch.setattr(eval_model, 'ROOT', tmp_path)
    loaded, metadata = eval_model.load_model(checkpoint, 'cpu')
    assert not metadata['partial_checkpoint']
    assert loaded.config.vertikv_state_precision == 'compute'
    inputs = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(loaded(inputs).logits, model.eval()(inputs).logits, rtol=0, atol=0)
    payload['model_config']['vertikv_read_bias'] = -1
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='architecture differs'):
        eval_model.load_model(checkpoint, 'cpu')
