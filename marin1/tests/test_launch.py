import pytest
from marin1.launch import command, topology


def environment(nodes=2, role='master', index=0):
    return {'MARIN1_NNODES':str(nodes), 'MARIN1_GPU_COUNT':'8', 'LPAI_ALL_NUM':str(nodes),
            'LPAI_MASTER_NUM':'1', 'LPAI_MASTER_GPU':'8', 'LPAI_WORKER_NUM':str(nodes-1),
            'LPAI_WORKER_GPU':'8', 'LPAI_ROLE':role, 'LPAI_ROLE_INDEX':str(index),
            'MASTER_ADDR':'node0', 'MASTER_PORT':'2222', 'MARIN1_RUN_ID':'experiment1',
            'MARIN1_DATA_MANIFEST':'/data/manifest.json', 'MARIN1_RUN_ROOT':'/output/multinode'}


@pytest.mark.parametrize('nodes', [1,2,4,8,16])
def test_one_agent_per_node_and_eight_processes_each(nodes):
    ranks=[]
    for node in range(nodes):
        env=environment(nodes, 'master' if node==0 else 'worker', max(0,node-1))
        assert topology(env)[:3]==(nodes,8,node)
        ranks.append(topology(env)[2])
        args=command(env)
        assert '--nproc-per-node=8' in args and f'--nnodes={nodes}' in args
        assert ('--standalone' in args)==(nodes==1)
        if nodes>1:
            assert f'--node-rank={node}' in args
            assert '--master-addr=node0' in args and '--master-port=2222' in args
    assert ranks==list(range(nodes))


@pytest.mark.parametrize('updates', [
    {'MARIN1_NNODES':'4'}, {'LPAI_MASTER_GPU':'0'}, {'MARIN1_NODE_RANK':'2'},
    {'MARIN1_NODE_RANK':'1','VC_TASK_INDEX':'0'}, {'MASTER_PORT':'99999'},
    {'MARIN1_RUN_ID':'../other'}, {'MARIN1_STAGE':'eval'},
])
def test_reject_ambiguous_or_unsafe_launch(updates):
    env=environment(); env.update(updates)
    with pytest.raises(ValueError): command(env)


def test_multi_node_never_falls_back_to_localhost_or_role_rank():
    env=environment(); del env['MASTER_ADDR']
    with pytest.raises(ValueError,match='MASTER_ADDR'): command(env)
    env=environment(); del env['LPAI_ROLE']; del env['LPAI_ROLE_INDEX']
    env['LPAI_RANK']='0'
    with pytest.raises(ValueError,match='global node rank'): command(env)


def test_lpai_role_local_vc_task_index_from_failed_32gpu_logs():
    # Actual worker-1 log: ROLE_INDEX=1, VC_TASK_INDEX=1, platform RANK=2.
    # MASTER and WORKER both number VC_TASK_INDEX starting at zero.
    ranks = []
    for role, index, expected in [('master', 0, 0), ('worker', 0, 1),
                                  ('worker', 1, 2), ('worker', 2, 3)]:
        env = environment(4, role, index)
        env.update(VC_TASK_INDEX=str(index), RANK=str(expected))
        rank = topology(env)[2]
        assert rank == expected
        assert f'--node-rank={expected}' in command(env)
        ranks.append(rank)
    assert ranks == [0, 1, 2, 3]


def test_explicit_global_rank_is_compared_to_role_layout_not_vc_index():
    env = environment(4, 'worker', 1)
    env.update(VC_TASK_INDEX='1', MARIN1_NODE_RANK='2')
    assert topology(env)[2] == 2
    env['MARIN1_NODE_RANK'] = '1'
    with pytest.raises(ValueError, match='role layout'):
        topology(env)
