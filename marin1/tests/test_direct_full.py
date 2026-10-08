"""Direct full startup and recovery; CPU/Gloo only, not GPU acceptance."""
import json
import shutil

import pytest
import torch

from marin1.launch import command
from test_launch import environment
from test_train_end_to_end import fixture_files, launch_stage


def test_direct_flag_requires_full_and_is_explicit():
    env = environment()
    assert '--direct-full' not in command(env)
    env['MARIN1_DIRECT_FULL'] = '1'
    with pytest.raises(ValueError, match='requires MARIN1_STAGE=full'):
        command(env)
    env['MARIN1_STAGE'] = 'full'
    assert '--direct-full' in command(env)
    env['MARIN1_DIRECT_FULL'] = 'true'
    with pytest.raises(ValueError, match='must be 0 or 1'):
        command(env)


@pytest.mark.parametrize('variant', ['baseline', 'vertikv'])
def test_two_nodes_direct_full_without_smoke_and_exact_resume(tmp_path, variant):
    fixture_files(tmp_path)
    recipe = tmp_path / 'recipe.json'
    data = json.loads(recipe.read_text())
    data['models']['300m'] = data['models'].pop('130m')
    recipe.write_text(json.dumps(data))
    env = {'MARIN1_DIRECT_FULL': '1', 'MARIN1_VARIANT': variant,
           'MARIN1_MODEL_SIZE': '300m'}
    launch_stage(tmp_path, 2, 'full', per_node=lambda _: env, platform_roles=True)
    base = tmp_path / f'runs/test/2n1g/{variant}'
    assert not (base / 'smoke10').exists()
    assert not (base / 'smoke100').exists()
    ready = json.loads((base / 'preflight/300m/READY.json').read_text())
    assert ready['shared_output_verified'] and ready['all_reduce_sum'] == 3
    full = base / 'full/300m'
    contract = json.loads((full / 'RUN_CONTRACT.json').read_text())
    assert contract['stage_policy'] == 'direct_full'
    assert contract['initialization'] == 'random_from_model_config'
    checkpoint = full / 'checkpoints/step-12/checkpoint.pt'
    original = torch.load(checkpoint, map_location='cpu', weights_only=False)
    shutil.rmtree(checkpoint.parent)
    (full / 'SUCCESS.json').unlink()
    launch_stage(tmp_path, 2, 'full', per_node=lambda _: env, platform_roles=True)
    restored = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for name, value in original['model'].items():
        torch.testing.assert_close(value, restored['model'][name], rtol=0, atol=0)
    assert json.loads((full / 'EFFICIENCY.json').read_text())['start_step'] == 11


def test_direct_full_rejects_different_rank_policy(tmp_path):
    fixture_files(tmp_path)
    output = launch_stage(tmp_path, 2, 'full', False,
                          per_node=lambda rank: {'MARIN1_DIRECT_FULL': str(rank)})
    assert 'nodes disagree on experiment identity' in output
