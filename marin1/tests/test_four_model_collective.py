"""Real two-node Gloo and RPC with CPU substitutes for GPU scoring."""
import json
import multiprocessing
from pathlib import Path


def node(root, rank, names, nodes):
    import sys
    import os
    import time
    import torch
    import torch.distributed as dist
    from marin1 import four_model_eval as f
    from marin1.eval_queue import queue_request
    from marin1.train import atomic_json

    root = Path(root)
    dist.init_process_group('gloo', init_method='file://' + str(root/'rendezvous'),
                            rank=rank, world_size=nodes)
    torch.cuda.device_count = lambda: 8
    import subprocess
    local_python = str(root/f'node-{rank}-env/bin/python')
    os.environ['MARIN1_EVAL_PYTHON'] = local_python
    os.environ['MARIN1_EVAL_ENV'] = str(root/f'node-{rank}-env')
    def preflight(cmd, **kwargs):
        assert cmd[0] == local_python
    subprocess.run = preflight  # CPU replacement for interpreter preflight.
    f.completed_training = lambda s: dict(identity=s['identity'], step=5120)
    def prepare(env, state):
        state['output'].mkdir(parents=True, exist_ok=True)
        return f.completed_training(state), dict(MARIN1_EVAL_PYTHON=sys.executable,
            MARIN1_EVAL_DATA_ROOT=str(root/'data'), MARIN1_TOKENIZER=str(root/'external-tokenizer'),
            MARIN1_PALOMA_ROOT=str(root/'external-paloma')), {}
    f.prepare_evaluation = prepare
    def consume(commands, directory, offset):
        assert all(cmd[0] == local_python for cmd in commands)
        active = list(range(offset, offset+8))
        affinity = {}
        while active:
            for worker in list(active):
                job = queue_request('claim', worker, preferred_model=affinity.get(worker))
                if job is None:
                    active.remove(worker)
                    continue
                affinity[worker] = job['experiment']
                time.sleep(.002)
                queue_request('finish', worker, job_id=job['id'], error=None)
    f.supervise = consume
    def finalize(args, protocol):
        q = json.loads((args.output/'queue/QUEUE.json').read_text())
        assert len(q['jobs']) == 90
        assert all(j['state']=='COMPLETE' for j in q['jobs'])
    f.finalize_queue = finalize
    f.export_results = lambda *args: dict(state='COMPLETE')
    env = dict(MARIN1_RUN_ROOT=str(root))
    items = [(dict(env, MARIN1_RUN_ID=name), dict(identity={'run':name},
        checkpoint=root/name/'checkpoint', output=root/name/'evaluation', address='127.0.0.1'))
        for name in names]
    try:
        rc = f.collective({'global_run_id':'global','batch_size':32}, items, dist)
        assert rc == 0
        atomic_json(root/f'node-{rank}.json', {'state':'COMPLETE'})
    finally:
        dist.destroy_process_group()


def test_two_nodes_share_all_four_models_and_finalize_only_when_all_complete(tmp_path):
    run_collective(tmp_path, ['130-base','130-vert','300-base','300-vert'])


def test_two_nodes_share_one_baseline_and_all_57_mmlu_subjects(tmp_path):
    run_collective(tmp_path, ['1p2b-baseline'])


def run_collective(tmp_path, names, nodes=2):
    ctx = multiprocessing.get_context('spawn')
    processes = [ctx.Process(target=node, args=(str(tmp_path), rank, names, nodes)) for rank in range(nodes)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
        if process.is_alive():
            process.terminate()
            process.join(5)
        assert process.exitcode == 0
    queue = json.loads((tmp_path/'global/queue/QUEUE.json').read_text())
    assert len(queue['jobs']) == 90 * len(names)
    assert sum('subtask' in j for j in queue['jobs']) == 57 * len(names)
    assert {j['worker'] for j in queue['jobs']} == set(range(nodes * 8))
    assert all(j['state']=='COMPLETE' for j in queue['jobs'])
    runtime = json.loads((tmp_path/'global/RUNTIME.json').read_text())
    assert runtime['tokenizer'] == str(tmp_path/'external-tokenizer')
    assert runtime['paloma_root'] == str(tmp_path/'external-paloma')
    success = json.loads((tmp_path/'global/SUCCESS.json').read_text())
    assert len(success['results']) == len(names)


def test_three_nodes_share_one_baseline_and_all_24_workers(tmp_path):
    run_collective(tmp_path, ['1p2b-baseline'], nodes=3)
