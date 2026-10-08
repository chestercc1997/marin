import json
import math
import shutil

import pytest
import torch

from marin1.train import microbatch_partition
from test_train_end_to_end import fixture_files, launch_stage


@pytest.mark.parametrize('batch,world,micro', [(256,24,1),(8,3,1),(2,3,1),(10,3,2),(256,16,1)])
def test_partition_covers_exact_batch_and_weights_every_real_sample_equally(batch, world, micro):
    seen = []
    for tick in range(math.ceil(batch / (world * micro))):
        for rank in range(world):
            ids, weight = microbatch_partition(7, tick, rank, world, micro, batch)
            assert ids and all(7*batch <= i < 8*batch for i in ids)
            if weight:
                seen.extend(ids)
                assert weight / world / len(ids) == pytest.approx(1 / batch)
    assert sorted(seen) == list(range(7*batch, 8*batch))


def test_three_rank_real_trainer_matches_serial_loss_adam_and_same_run_recovery(tmp_path):
    fixture_files(tmp_path)
    p = tmp_path / 'recipe.json'
    recipe = json.loads(p.read_text())
    recipe['models']['130m'].update(global_batch_sequences=8, total_steps=4)
    p.write_text(json.dumps(recipe))
    profile = lambda rank: dict(MARIN1_DIRECT_FULL='1', MARIN1_VARIANT='baseline', MARIN1_SAVE_INTERVAL='2')
    states = {}
    for nodes in (1, 3):
        launch_stage(tmp_path, nodes, 'full', per_node=profile, platform_roles=nodes==3)
        run = tmp_path / f'runs/test/{nodes}n1g/baseline/full/130m'
        states[nodes] = torch.load(run/'checkpoints/step-4/checkpoint.pt', map_location='cpu', weights_only=False)
        metrics = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
        states[nodes]['metrics'] = metrics
    for key, value in states[1]['model'].items():
        torch.testing.assert_close(states[3]['model'][key], value, rtol=1e-4, atol=2e-6)
    for a,b in zip(states[1]['metrics'],states[3]['metrics']):
        assert b['loss'] == pytest.approx(a['loss'], rel=1e-6, abs=1e-6)
        assert b['grad_norm'] == pytest.approx(a['grad_norm'], rel=1e-5, abs=1e-6)
    for param_id, state in states[1]['optimizer']['state'].items():
        for key in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(states[3]['optimizer']['state'][param_id][key], state[key],
                                       rtol=1e-4, atol=1e-7)
    run = tmp_path/'runs/test/3n1g/baseline/full/130m'
    shutil.rmtree(run/'checkpoints/step-4'); (run/'SUCCESS.json').unlink()
    launch_stage(tmp_path, 3, 'full', per_node=profile, platform_roles=True)
    recovered = torch.load(run/'checkpoints/step-4/checkpoint.pt',map_location='cpu',weights_only=False)
    for key,value in states[3]['model'].items():
        # Rebuilding DDP buckets on restart can change FP32 reduction order;
        # observed differences are around 1e-9, so recovery is numerical parity.
        torch.testing.assert_close(recovered['model'][key],value,rtol=1e-6,atol=1e-8)
    for before, after in zip(states[3]['rank_rng_states'],recovered['rank_rng_states']):
        torch.testing.assert_close(after['torch_rng_state'], before['torch_rng_state'],rtol=0,atol=0)
