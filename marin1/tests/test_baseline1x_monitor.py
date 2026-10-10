import dataclasses
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marin1.milestones import preserved_evaluation, validate_finite_update
from marin1.model import MarinCausalLM
from marin1.eval_paloma import evaluate_tokens
from test_model import tiny_config

ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_restores_all_rng_streams_and_training_mode_on_error():
    model = MarinCausalLM(tiny_config('baseline')).train()
    torch.manual_seed(8); random.seed(9); np.random.seed(10)
    expected_torch = torch.get_rng_state().clone()
    expected_python = random.getstate()
    expected_numpy = np.random.get_state()
    with pytest.raises(RuntimeError, match='injected'):
        with preserved_evaluation(model):
            assert not model.training
            torch.manual_seed(0); random.seed(0); np.random.seed(0)
            torch.rand(12); random.random(); np.random.random()
            raise RuntimeError('injected')
    assert model.training
    assert torch.equal(torch.get_rng_state(), expected_torch)
    assert random.getstate() == expected_python
    got = np.random.get_state()
    assert got[0] == expected_numpy[0] and np.array_equal(got[1], expected_numpy[1]) and got[2:] == expected_numpy[2:]


def test_inserted_c4_inference_does_not_change_next_optimizer_update():
    torch.manual_seed(4)
    first = MarinCausalLM(tiny_config('baseline')).train()
    second = MarinCausalLM(tiny_config('baseline')).train()
    second.load_state_dict(first.state_dict())
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.001) for m in [first, second]]
    inputs = torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6]])
    labels = inputs.roll(-1, 1); labels[:, -1] = -100
    for model, optimizer in zip([first, second], optimizers):
        model(inputs, labels).loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    with preserved_evaluation(second):
        scores = evaluate_tokens(second, inputs.numpy().astype(np.uint32).ravel(),
                                 eos_token_id=0, precision='fp32')
        assert scores['scored_tokens'] == 7
    for model, optimizer in zip([first, second], optimizers):
        model(inputs, labels).loss.backward(); optimizer.step()
    for a, b in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('loss,norm', [(float('nan'), 1.), (1., float('inf'))])
def test_nonfinite_update_rejected_before_optimizer_mutation(loss, norm):
    parameter = torch.nn.Parameter(torch.tensor(1.))
    parameter.grad = torch.tensor(1.)
    optimizer = torch.optim.AdamW([parameter], lr=.1)
    with pytest.raises(FloatingPointError):
        validate_finite_update(torch.tensor(loss), torch.tensor(norm), 17)
        optimizer.step()
    assert parameter.item() == 1. and not optimizer.state


def test_milestone_plan_uses_actual_completed_update_reference():
    plan = json.loads((ROOT / 'configs/baseline1x_milestones.json').read_text())
    assert plan['c4_updates'] == [1001, 2001, 5001, 10001, 20001]
    assert plan['core13_updates'] == [10001, 20001]
    assert plan['curve_updates'][:3] == [100, 500, 1000]
    assert plan['quality_threshold'] is None


def test_actual_two_rank_c4_partition_matches_full_serial_scoring(tmp_path):
    import os
    import subprocess
    import sys
    (tmp_path / 'plan.json').write_text(json.dumps(dict(quality_threshold=None)))
    env = dict(os.environ, PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'tests'), OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                             str(ROOT/'tests/milestone_distributed_probe.py'), str(tmp_path)],
                            env=env, text=True, capture_output=True, timeout=50)
    assert result.returncode == 0, result.stdout+result.stderr


def test_real_trainer_inline_validation_and_interrupted_milestone_resume(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from test_train_end_to_end import fixture_files
    fixture_files(tmp_path)
    path = tmp_path / 'recipe.json'
    recipe = json.loads(path.read_text()); recipe['models']['130m']['total_steps'] = 1002
    path.write_text(json.dumps(recipe))
    plan = tmp_path/'plan.json'
    plan.write_text(json.dumps(dict(quality_threshold=None, curve_updates=[], c4_updates=[1001], core13_updates=[])))
    env = dict(os.environ, PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'tests'), OMP_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES='', MARIN1_TEST_CPU='1', MARIN1_TIMEOUT_SECONDS='60')
    for name in list(env):
        if name.startswith(('LPAI_', 'VC_', 'TORCHELASTIC_')) or name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
            env.pop(name)
    def launch(run_id, monitored):
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
               str(ROOT/'tests/train_with_milestone_probe.py'), '--mode', 'full', '--direct-full',
               '--variant', 'baseline', '--model-size', '130m', '--run-id', run_id,
               '--data-manifest', str(tmp_path/'data.json'), '--run-root', str(tmp_path/'runs'),
               '--contract', str(path), '--save-interval', '10000', '--precision', 'fp32', '--seed', '0']
        if monitored:
            cmd += ['--milestone-plan', str(plan)]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=75)
        assert result.returncode == 0, (result.stdout+result.stderr)[-10000:]
        return tmp_path/f'runs/{run_id}/1n2g/baseline/full/130m'
    plain = launch('without-monitor', False)
    monitored = launch('with-monitor', True)
    original = torch.load(monitored/'checkpoints/step-1002/checkpoint.pt', weights_only=False)
    comparison = torch.load(plain/'checkpoints/step-1002/checkpoint.pt', weights_only=False)
    for name, value in original['model'].items():
        torch.testing.assert_close(value, comparison['model'][name], rtol=0, atol=0)
    report = monitored/'diagnostics/update-1001/DIAGNOSTIC_SUCCESS.json'
    assert json.loads(report.read_text())['formal_pipeline_success'] is False
    # Recreate a crash immediately after checkpoint save, before evaluation.
    shutil.rmtree(monitored/'diagnostics/update-1001')
    shutil.rmtree(monitored/'checkpoints/step-1002')
    (monitored/'SUCCESS.json').unlink()
    launch('with-monitor', True)
    assert report.is_file()
    restored = torch.load(monitored/'checkpoints/step-1002/checkpoint.pt', weights_only=False)
    for name, value in original['model'].items():
        torch.testing.assert_close(value, restored['model'][name], rtol=0, atol=0)
