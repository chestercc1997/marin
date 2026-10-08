import json
from pathlib import Path
import pytest
from marin1.platform_profile import resolve
from marin1.launch import command


def profile():
    return json.loads((Path(__file__).resolve().parents[1] / 'configs/training_profile.example.json').read_text())


def platform(nodes, rank=0, gpus=8):
    return dict(LPAI_ALL_NUM=str(nodes), LPAI_MASTER_NUM='1', LPAI_WORKER_NUM=str(nodes-1),
                LPAI_MASTER_GPU=str(gpus), LPAI_WORKER_GPU=str(gpus),
                LPAI_ROLE='master' if rank==0 else 'worker', LPAI_ROLE_INDEX=str(max(0,rank-1)),
                MASTER_ADDR='node0', MASTER_PORT='2222')


@pytest.mark.parametrize('nodes', [1,2,4])
def test_automatic_training_and_evaluation_allocation(nodes):
    p=profile()
    for rank in range(nodes):
        env=resolve(p, platform(nodes,rank))
        assert env['MARIN1_NNODES']==str(nodes)
        assert env['MARIN1_EVAL_GPU_COUNT']==str(nodes*8)
        assert env['MARIN1_EVAL_GPUS_PER_NODE']=='8'
        assert env['MARIN1_TRAIN_TOPOLOGY']==f'{nodes}n8g'
        assert env['MARIN1_RUN_ID']==p['MARIN1_RUN_ID']+f'-{nodes}n8g'
        assert f'--nnodes={nodes}' in command(env)
        assert '--nproc-per-node=8' in command(env)
    assert p==profile()


def test_16gpu_keeps_global_batch_and_changes_accumulation():
    from marin1.config import load_train_config
    root=Path(__file__).resolve().parents[1]
    cfg,_=load_train_config(root/'configs/official_1x.json',model_size='520m',variant='baseline',mode='full',micro_batch_size=1,seed=0,activation_checkpointing=True)
    assert cfg.global_batch_size==256
    assert cfg.global_batch_size//(16*cfg.micro_batch_size)==16


def test_after_train_uses_16_eval_gpus_and_original_32gpu_checkpoint():
    p=profile();p.update(MARIN1_STAGE='after-train',MARIN1_TRAIN_TOPOLOGY='4n8g',MARIN1_RUN_ID='original-32gpu-run')
    env=resolve(p,platform(2,1))
    assert env['MARIN1_RUN_ID']=='original-32gpu-run'
    assert env['MARIN1_TRAIN_TOPOLOGY']=='4n8g'
    assert env['MARIN1_EVAL_GPU_COUNT']=='16'


@pytest.mark.parametrize('update', [{'LPAI_MASTER_GPU':'0'},{'LPAI_WORKER_GPU':'4'},{'LPAI_ALL_NUM':'3'}])
def test_rejects_inconsistent_platform_allocations(update):
    allocation=platform(2);allocation.update(update)
    with pytest.raises(ValueError):resolve(profile(),allocation)


def test_role_counts_work_without_all_num():
    allocation=platform(2);allocation.pop('LPAI_ALL_NUM')
    assert resolve(profile(),allocation)['MARIN1_EVAL_GPU_COUNT']=='16'


@pytest.mark.parametrize('size', ['130m','300m','520m','1.2b'])
@pytest.mark.parametrize('variant', ['baseline','vertikv'])
def test_published_auto_profiles_produce_valid_launch_ids(size, variant):
    p=profile()
    p.update(MARIN1_MODEL_SIZE=size, MARIN1_VARIANT=variant,
             MARIN1_RUN_ID='example-'+size.replace('1.2b','1p2b')+'-'+variant)
    env=resolve(p,platform(2,1))
    args=command(env)
    assert args[args.index('--model-size')+1]==size
    assert args[args.index('--run-id')+1]==env['MARIN1_RUN_ID']
    assert '.' not in env['MARIN1_RUN_ID']
    assert env['MARIN1_ATTENTION_BACKEND']=='sdpa'
