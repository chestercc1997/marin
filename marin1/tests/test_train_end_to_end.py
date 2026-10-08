"""Real loopback TCP torchrun agents; CPU/Gloo tests, not GPU/NCCL acceptance."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]


def fixture_files(root):
    recipe={'shared':{'sequence_length':8,'layers':1,'vocabulary_size':32,'initializer_range':.02,
                      'rms_norm_epsilon':1e-5,'rope_theta':10000,'beta1':.9,'beta2':.98,
                      'max_gradient_norm':1,'data_mixture_weights':{'tiny':1}},
            'models':{'130m':{'hidden_dimension':8,'intermediate_dimension':16,'attention_heads':2,
                              'kv_heads':2,'total_steps':12,'global_batch_sequences':2,'learning_rate':.001,
                              'weight_decay':.1,'epsilon':1e-8,'warmup_steps':2}}}
    (root/'recipe.json').write_text(json.dumps(recipe))
    (np.arange(1000,dtype=np.uint32)%32).tofile(root/'tokens.bin')
    (root/'data.json').write_text(json.dumps({'schema_version':1,'dtype':'uint32','vocab_size':32,
        'components':{'tiny':[{'path':'tokens.bin','token_count':1000,'byte_count':4000,
                              'min_token_id':0,'max_token_id':31}]}}))


def launch_stage(root, nodes, stage, expected_success=True, per_node=None, platform_roles=False):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    processes=[]; logs=[]
    env=dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
             MARIN1_TEST_CPU='1', MARIN1_NNODES=str(nodes), MARIN1_GPU_COUNT='1',
             MARIN1_MASTER_ADDR='127.0.0.1', MARIN1_MASTER_PORT=str(port),
             MARIN1_RUN_ID='test', MARIN1_STAGE=stage, MARIN1_PRECISION='fp32',
             MARIN1_DATA_MANIFEST=str(root/'data.json'), MARIN1_RUN_ROOT=str(root/'runs'),
             MARIN1_CONTRACT=str(root/'recipe.json'), MARIN1_LOG_INTERVAL='1', MARIN1_SAVE_INTERVAL='10',
             MARIN1_TIMEOUT_SECONDS='30')
    for key in list(env):
        if key.startswith(('LPAI_', 'VC_')) or key in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE'):
            env.pop(key)
    try:
        for node in range(nodes):
            path=root/f'{nodes}-{stage}-{node}.log'; stream=path.open('w'); logs.append((path,stream))
            node_env=dict(env,MARIN1_NODE_RANK=str(node))
            if platform_roles:
                node_env.pop('MARIN1_NODE_RANK')
                role_index = max(0, node - 1)
                node_env.update(LPAI_ROLE='master' if node == 0 else 'worker',
                                LPAI_ROLE_INDEX=str(role_index), VC_TASK_INDEX=str(role_index),
                                RANK=str(node), LPAI_ALL_NUM=str(nodes), LPAI_MASTER_NUM='1',
                                LPAI_WORKER_NUM=str(nodes - 1), LPAI_MASTER_GPU='1', LPAI_WORKER_GPU='1')
            if per_node: node_env.update(per_node(node))
            processes.append(subprocess.Popen([sys.executable,'-m','marin1.launch'],env=node_env,
                                               stdout=stream,stderr=subprocess.STDOUT,start_new_session=True))
        deadline=time.monotonic()+75
        codes=[p.wait(timeout=max(1,deadline-time.monotonic())) for p in processes]
    finally:
        for p in processes:
            if p.poll() is None:
                import signal
                os.killpg(p.pid,signal.SIGKILL);p.wait()
        for _,stream in logs: stream.close()
    output='\n'.join(path.read_text() for path,_ in logs)
    assert all((code==0)==expected_success for code in codes),output[-12000:]
    return output


def test_single_and_two_node_stages_resume_and_match_training(tmp_path):
    fixture_files(tmp_path)
    completed={}
    for nodes in (1,2):
        base=tmp_path/f'runs/test/{nodes}n1g/vertikv'
        for stage,step in [('preflight',None),('smoke10',10),('smoke100',100),('full',12)]:
            launch_stage(tmp_path,nodes,stage)
            directory=base/stage/'130m'
            if step is None:
                ready=json.loads((directory/'READY.json').read_text())
                assert ready['state']=='CPU_TEST_ONLY'
                assert len(ready['ranks'])==nodes and ready['shared_output_verified']
                continue
            assert json.loads((directory/'SUCCESS.json').read_text())['step']==step
            contract=json.loads((directory/'RUN_CONTRACT.json').read_text())
            assert contract['nnodes']==nodes and contract['world_size']==nodes
            assert contract['gradient_accumulation_steps']==2//nodes
            assert contract['initialization']==('same_run_resume' if stage=='smoke100' else 'random_from_model_config')
        full=base/'full/130m'
        checkpoint=full/'checkpoints/step-12/checkpoint.pt'
        completed[nodes]=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert len(completed[nodes]['rank_rng_states'])==nodes
        if nodes==2:
            # Emulate interruption immediately after the last periodic save.
            shutil.rmtree(checkpoint.parent);(full/'SUCCESS.json').unlink()
            launch_stage(tmp_path,nodes,'full')
            restored=torch.load(checkpoint,map_location='cpu',weights_only=False)
            for name,tensor in completed[nodes]['model'].items():
                torch.testing.assert_close(restored['model'][name],tensor,rtol=0,atol=0)
            assert json.loads((full/'EFFICIENCY.json').read_text())['start_step']==11
            assert 'already reached target step 12' in launch_stage(tmp_path,nodes,'full',False)
    # Same global batch and samples across one-process and two-node DDP runs.
    for name,tensor in completed[1]['model'].items():
        torch.testing.assert_close(completed[2]['model'][name],tensor,rtol=1e-4,atol=2e-6)


def test_two_nodes_reject_different_data_and_missing_gates_without_hanging(tmp_path):
    fixture_files(tmp_path)
    other=tmp_path/'other.json';other.write_text((tmp_path/'data.json').read_text()+'\n')
    output=launch_stage(tmp_path,2,'preflight',False,
                        lambda node: {'MARIN1_DATA_MANIFEST':str(other)} if node else {})
    assert 'nodes disagree on experiment identity' in output
    output=launch_stage(tmp_path,2,'full',False)
    assert 'preflight gate failed by rank' in output


def test_four_agents_with_lpai_role_local_indices_join_one_training_group(tmp_path):
    fixture_files(tmp_path)
    recipe_path = tmp_path / 'recipe.json'
    recipe = json.loads(recipe_path.read_text())
    recipe['models']['130m']['global_batch_sequences'] = 4
    recipe_path.write_text(json.dumps(recipe))
    launch_stage(tmp_path, 4, 'preflight', platform_roles=True)
    base = tmp_path / 'runs/test/4n1g/vertikv'
    ready = json.loads((base / 'preflight/130m/READY.json').read_text())
    assert ready['all_reduce_sum'] == 10
    assert [rank['node_rank'] for rank in ready['ranks']] == [0, 1, 2, 3]
    launch_stage(tmp_path, 4, 'smoke10', platform_roles=True)
    success = json.loads((base / 'smoke10/130m/SUCCESS.json').read_text())
    assert success['step'] == 10
    assert success['identity']['nnodes'] == 4
    assert success['identity']['world_size'] == 4
