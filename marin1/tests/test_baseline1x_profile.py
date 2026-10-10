import json
from pathlib import Path
import pytest
from marin1.baseline1x import INPUT_PATHS, resolved_profile


def profile(tmp_path):
    path = tmp_path/'16gpu.json'
    path.write_text(json.dumps(dict({key: key for key in INPUT_PATHS},
        MARIN1_RUN_ID='baseline-clean16-test')))
    return path


def allocation():
    return dict(LPAI_ALL_NUM='2', LPAI_MASTER_NUM='1', LPAI_WORKER_NUM='1',
        LPAI_MASTER_GPU='8', LPAI_WORKER_GPU='8', LPAI_ROLE='worker',
        LPAI_ROLE_INDEX='0', MASTER_ADDR='localhost', MASTER_PORT='29500')


def test_runtime_paths_and_role_local_rank_resolve_to_the_16gpu_recipe(tmp_path):
    env, info = resolved_profile(dict(allocation(), MARIN1_GPU_COUNT='12',
        MARIN1_EVAL_ENV='stale', MARIN1_EVAL_LIMIT='3'), profile(tmp_path))
    assert info['node_rank'] == 1
    assert info['global_batch'] == 256 and info['accumulation'] == 16
    assert info['checkpoint_updates'] == [1001, 2001, 5001, 10001, 20001, 23040]
    assert env['MARIN1_GPU_COUNT'] == '8'
    assert 'MARIN1_EVAL_ENV' not in env and 'MARIN1_EVAL_LIMIT' not in env
    assert Path(env['MARIN1_TOKENIZER']) == tmp_path/'MARIN1_TOKENIZER'


def test_24_card_allocation_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='same GPU count'):
        resolved_profile(dict(allocation(), LPAI_WORKER_GPU='12'), profile(tmp_path))


def test_partial_eval_in_profile_is_rejected(tmp_path):
    path=profile(tmp_path)
    data=json.loads(path.read_text());data['MARIN1_EVAL_LIMIT']='3'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='full datasets'):
        resolved_profile(allocation(), path)
