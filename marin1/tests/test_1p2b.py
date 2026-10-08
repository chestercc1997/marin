import dataclasses
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch

from marin1.config import load_train_config
from marin1.model import MarinCausalLM, core_parameter_count, count_parameters
from marin1.eval_model import load_model
from test_train_end_to_end import fixture_files, launch_stage

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('variant', ['baseline', 'vertikv'])
def test_official_1p2b_configuration_and_exact_counts(variant):
    config, weights = load_train_config(ROOT / 'configs/official_1x.json',
        model_size='1.2b', variant=variant, mode='full', micro_batch_size=1,
        seed=6198, activation_checkpointing=True)
    source = json.loads((ROOT / 'configs/official_1p2b_source_result.json').read_text())['best_config']
    for key in ('beta1', 'beta2', 'epsilon', 'learning_rate', 'max_grad_norm', 'weight_decay'):
        assert getattr(config, key) == source[key]
    assert config.global_batch_size == source['train_batch_size'] == 256
    assert config.warmup_steps == source['warmup'] == 2000
    assert config.total_steps == 23040
    assert core_parameter_count(config.model) == 1207959552
    assert config.total_steps * config.global_batch_size * config.model.sequence_length == 24159191040
    assert config.model.num_layers == 32
    assert config.model.hidden_size == 1536 and config.model.intermediate_size == 6144
    assert config.model.num_heads == config.model.num_kv_heads == 24
    with torch.device('meta'):
        model = MarinCausalLM(config.model)
    expected = 1602061824 + (4721728 if variant == 'vertikv' else 0)
    assert count_parameters(model) == expected
    assert weights == {'dclm_baseline': 3.8, 'starcoderdata': .25, 'proofpile_2': .055}


def test_130m_to_520m_recipe_entries_unchanged():
    # Frozen legacy recipe identity; deployment tests must not depend on a sibling checkout.
    import hashlib
    after = json.loads((ROOT / 'configs/official_1x.json').read_text())
    historical = {'shared': after['shared'], 'models': {k: after['models'][k] for k in ('130m', '300m', '520m')}}
    assert hashlib.sha256(json.dumps(historical, sort_keys=True).encode()).hexdigest() == '952a30d6ece8414db098ad606d6069d904db28ee5ecabe8ff18f0f2b69ff0f0b'


def test_1p2b_two_node_stages_resume_and_eval_loader(tmp_path):
    # Exercise the 1.2B selector and memory settings with tiny real CPU models.
    # This is a CPU/Gloo integration test, not 1.2B GPU acceptance.
    fixture_files(tmp_path)
    path = tmp_path / 'recipe.json'
    config = json.loads(path.read_text())
    config['models']['1.2b'] = config['models'].pop('130m')
    config['models']['1.2b']['max_gradient_norm'] = 2
    path.write_text(json.dumps(config))
    for stage in ('preflight', 'smoke10', 'smoke100', 'full'):
        launch_stage(tmp_path, 2, stage, per_node=lambda node: {'MARIN1_MODEL_SIZE': '1.2b'})
    base = tmp_path / 'runs/test/2n1g/vertikv'
    smoke = torch.load(base / 'smoke100/1.2b/checkpoints/step-100/checkpoint.pt', weights_only=False)
    assert smoke['step'] == 100 and smoke['model_size'] == '1.2b'
    full = base / 'full/1.2b'
    contract = json.loads((full / 'RUN_CONTRACT.json').read_text())
    assert contract['initialization'] == 'random_from_model_config'
    assert contract['optimizer_foreach'] is False and contract['ddp_gradient_as_bucket_view'] is True
    assert contract['max_grad_norm'] == 2
    checkpoint = full / 'checkpoints/step-12'
    with pytest.raises(ValueError, match='formal checkpoint recipe hash'):
        load_model(checkpoint, 'cpu')
    # Independently exercise the final-step guard with a known recipe hash.
    known = torch.load(checkpoint / 'checkpoint.pt', weights_only=False)
    known['identity']['recipe_sha256'] = __import__('hashlib').sha256((ROOT / 'configs/official_1x.json').read_bytes()).hexdigest()
    diagnostic = tmp_path / 'known-recipe-invalid-step.pt'
    torch.save(known, diagnostic)
    with pytest.raises(ValueError, match='final checkpoint'):
        load_model(diagnostic, 'cpu')
    model, metadata = load_model(checkpoint, 'cpu', allow_partial=True)
    assert metadata['model_size'] == '1.2b' and metadata['partial_checkpoint']
    assert torch.isfinite(model(torch.tensor([[1, 2, 3]])).logits).all()


def test_1p2b_platform_entry_with_paper_observer(tmp_path):
    fixture_files(tmp_path)
    recipe = tmp_path / 'recipe.json'
    config = json.loads(recipe.read_text())
    config['models']['1.2b'] = config['models'].pop('130m')
    recipe.write_text(json.dumps(config))
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('MARIN1_', 'LPAI_', 'VC_')) and k not in
           ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT')}
    env.update(MARIN1_TEST_CPU='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               MARIN1_NNODES='1', MARIN1_GPU_COUNT='1', MARIN1_RUN_ID='observer',
               MARIN1_PRECISION='fp32', MARIN1_VARIANT='baseline', MARIN1_MODEL_SIZE='1.2b',
               MARIN1_DATA_MANIFEST=str(tmp_path / 'data.json'), MARIN1_CONTRACT=str(recipe),
               MARIN1_RUN_ROOT=str(tmp_path / 'runs'), MARIN1_SAVE_INTERVAL='10',
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
    for stage in ('preflight', 'smoke10', 'smoke100', 'full'):
        env['MARIN1_STAGE'] = stage
        entry = ([sys.executable, str(ROOT / 'paper_tools/paper_run.py'), '--code-root', str(ROOT)]
                 if stage == 'full' else ['bash', str(ROOT / 'start.sh')])
        result = subprocess.run(entry, env=env,
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    bundle = tmp_path / 'runs/observer/1n1g/baseline/full/1.2b/paper_artifacts/paper_bundle.tar.gz'
    with tarfile.open(bundle) as archive:
        report = json.load(archive.extractfile('paper_bundle/summary.json'))
    assert report['state'] == 'COMPLETE'
    assert report['checkpoint_tokens'] == 192
    assert report['identity']['model_size'] == '1.2b'
