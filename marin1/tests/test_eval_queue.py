import json
import multiprocessing
from pathlib import Path
import pytest
from marin1.eval_queue import claim, finish, make_jobs
from marin1.train import atomic_json


def consume(path, index):
    while (job := claim(path, index)) is not None:
        finish(path, job['id'], index)


def test_concurrent_workers_claim_each_task_once(tmp_path):
    path = tmp_path / 'QUEUE.json'
    atomic_json(path, {'jobs': [{'id': str(i), 'state': 'PENDING'} for i in range(100)]})
    ctx = multiprocessing.get_context('spawn')
    workers = [ctx.Process(target=consume, args=(path, i)) for i in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
        assert worker.exitcode == 0
    state = json.loads(path.read_text())
    assert len(state['jobs']) == 100
    assert all(job['state'] == 'COMPLETE' for job in state['jobs'])
    assert claim(path, 9) is None


def test_failed_task_and_ownership_are_not_silently_completed(tmp_path):
    path = tmp_path / 'QUEUE.json'
    atomic_json(path, {'jobs': [{'id': 'test', 'state': 'PENDING'}]})
    assert claim(path, 2)['id'] == 'test'
    with pytest.raises(ValueError, match='ownership'):
        finish(path, 'test', 3)
    finish(path, 'test', 2, 'test failure')
    assert json.loads(path.read_text())['jobs'][0]['state'] == 'FAILED'
    assert claim(path, 4) is None


def test_formal_queue_covers_all_protocol_rows():
    protocol = json.loads((Path(__file__).resolve().parents[1] / 'configs/evaluation.json').read_text())
    jobs = make_jobs(protocol)
    assert len(jobs) == 90
    assert len({j['id'] for j in jobs}) == 90
    assert jobs[0]['task'].startswith('mmlu_')
    assert sum(j['id'] == 'paloma' for j in jobs) == 1


def test_post_train_dispatches_queue_and_keeps_original_checkpoint(tmp_path, monkeypatch):
    from marin1 import post_train
    monkeypatch.setattr(post_train, 'completed_training', lambda s: {'identity': 'original'})
    monkeypatch.setattr(post_train, 'environment_identity', lambda: {})
    monkeypatch.setattr(post_train, 'export_results', lambda s, training, timings:
                        {'state': 'COMPLETE', 'stages': list(timings)})
    calls = []
    monkeypatch.setattr(post_train.subprocess, 'run', lambda cmd, **kw: calls.append((cmd, kw['env'])))
    import sys
    env = dict(MARIN1_RUN_ROOT=str(tmp_path), MARIN1_EVAL_PYTHON=sys.executable, MARIN1_EVAL_GPU_COUNT='8')
    checkpoint = tmp_path / 'original/checkpoints/step-11520'
    result = post_train.evaluate(env, dict(output=tmp_path / 'eval', checkpoint=checkpoint,
                                          train_topology='4n8g', eval_id='queue'))
    assert result['stages'] == ['prepare', 'eval-queue']
    assert calls[-1][1]['MARIN1_EVAL_GPU_COUNT'] == '8'
    assert calls[-1][1]['MARIN1_EVAL_CHECKPOINT'] == str(checkpoint)
    assert calls[-1][1]['MARIN1_TRAIN_TOPOLOGY'] == '4n8g'


def test_global_worker_ids_map_to_local_devices():
    from marin1.eval_queue import local_worker_ids
    ids = [list(local_worker_ids(32, 4, rank, 8)) for rank in range(4)]
    assert [i for node in ids for i in node] == list(range(32))
    assert all([i % 8 for i in node] == list(range(8)) for node in ids)
    with pytest.raises(ValueError, match='total queue workers'):
        local_worker_ids(32, 4, 0, 32)


def distributed_node(directory, rank, fail):
    """Real two-node Gloo coordination; CPU subprocesses stand in for GPU scorers."""
    import os
    import sys
    from types import SimpleNamespace
    import torch.distributed as dist
    from marin1 import post_train
    from marin1.eval_queue import initialize_queue, coordinator_server
    from contextlib import contextmanager
    import threading
    directory = Path(directory)
    dist.init_process_group('gloo', init_method='file://' + str(directory / 'rendezvous'),
                            rank=rank, world_size=2)
    real_run = post_train.subprocess.run
    output = directory / 'eval'
    def prepare(env, s):
        output.mkdir(parents=True, exist_ok=True)
        return {'identity': 'original'}, dict(env), {'prepare': 0}
    @contextmanager
    def coordinator(clean, s):
        with coordinator_server(output / 'queue/QUEUE.json', 'test-token', host='127.0.0.1') as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield {'MARIN1_EVAL_QUEUE_URL': f'http://127.0.0.1:{server.server_port}',
                       'MARIN1_EVAL_QUEUE_TOKEN': 'test-token'}
            finally:
                server.shutdown()
                thread.join(10)
    def run(command, env, check):
        phase = env.get('MARIN1_EVAL_QUEUE_PHASE')
        if phase == 'initialize':
            protocol = {'suites': {'test': {'tasks': [{'task': str(i), 'shots': 0} for i in range(99)]}}}
            initialize_queue(SimpleNamespace(output=output, workers=4, nnodes=2, gpus_per_node=2), protocol)
        elif phase == 'work':
            if fail and rank == 1:
                raise RuntimeError('injected node failure')
            import subprocess
            code = 'from pathlib import Path; from marin1.eval_queue import claim, finish; import sys\np=Path(sys.argv[1]); i=int(sys.argv[2])\nwhile (job := claim(p,i)) is not None: finish(p,job["id"],i)'
            workers = [subprocess.Popen([sys.executable, '-c', code, str(output / 'queue/QUEUE.json'), str(rank*2+i)], env=dict(os.environ, **env)) for i in range(2)]
            for process in workers:
                assert process.wait(timeout=30) == 0
        elif phase == 'finalize':
            state = json.loads((output / 'queue/QUEUE.json').read_text())
            assert len(state['jobs']) == 100
            assert all(j['state'] == 'COMPLETE' for j in state['jobs'])
    post_train.queue_coordinator = coordinator
    post_train.prepare_evaluation = prepare
    post_train.subprocess.run = run
    post_train.export_results = lambda s, training, timings: {'state': 'COMPLETE'}
    try:
        result = post_train.distributed_evaluate(dict(MARIN1_EVAL_PYTHON=sys.executable,
            MARIN1_EVAL_GPU_COUNT='4', MARIN1_EVAL_GPUS_PER_NODE='2'), {'output': output}, dist)
        (directory / f'result-{rank}.json').write_text(json.dumps(result))
    finally:
        post_train.subprocess.run = real_run
        dist.destroy_process_group()


@pytest.mark.parametrize('fail', [False, True])
def test_multinode_queue_coordinates_completion_and_node_failure(tmp_path, fail):
    ctx = multiprocessing.get_context('spawn')
    nodes = [ctx.Process(target=distributed_node, args=(tmp_path, rank, fail)) for rank in range(2)]
    for node in nodes:
        node.start()
    try:
        for node in nodes:
            node.join(60)
            assert node.exitcode == 0
    finally:
        for node in nodes:
            if node.is_alive():
                node.terminate()
                node.join(10)
    results = [json.loads((tmp_path / f'result-{rank}.json').read_text()) for rank in range(2)]
    assert results[0] == results[1]
    assert results[0]['state'] == ('EVALUATION_FAILED' if fail else 'COMPLETE')
    assert (tmp_path / 'eval/PIPELINE_SUCCESS.json').exists() is not fail


def test_coordinator_claims_once_without_shared_file_locks(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from marin1 import eval_queue
    path = tmp_path / 'QUEUE.json'
    atomic_json(path, {'workers': 32, 'jobs': [{'id': str(i), 'state': 'PENDING'} for i in range(173)]})
    # Reproduce the platform's missing cross-node mutex: neither the server nor
    # remote consumers are allowed to use file-lock based queue_update.
    def forbidden(*args):
        raise AssertionError('RPC consumers must not mutate the shared queue file')
    monkeypatch.setattr(eval_queue, 'queue_update', forbidden)
    with eval_queue.coordinator_server(path, 'test-token', host='127.0.0.1') as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        def consume_rpc(index):
            ids = []
            while (job := claim(path, index, url=url, token='test-token')) is not None:
                ids.append(job['id'])
                finish(path, job['id'], index, url=url, token='test-token')
            return ids
        try:
            with ThreadPoolExecutor(max_workers=32) as pool:
                claims = [job for jobs in pool.map(consume_rpc, range(32)) for job in jobs]
            assert sorted(map(int, claims)) == list(range(173))
            state = json.loads(path.read_text())
            assert all(j['state'] == 'COMPLETE' for j in state['jobs'])
            from urllib.error import HTTPError
            with pytest.raises(HTTPError) as rejected:
                claim(path, 0, url=url, token='wrong-token')
            assert rejected.value.code == 403
            assert json.loads(path.read_text()) == state
        finally:
            server.shutdown()
            thread.join(10)


def test_atomic_json_concurrent_writers_use_distinct_temporary_files(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path = tmp_path / 'EVAL_CONTRACT.json'
    values = [{'writer': i, 'payload': str(i) * 10000} for i in range(64)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda value: atomic_json(path, value), values))
    assert json.loads(path.read_text()) in values
    assert list(tmp_path.glob('*.partial')) == []


def test_real_coordinator_subprocess_starts_and_stops(tmp_path):
    import os
    import sys
    from marin1.post_train import queue_coordinator
    root = tmp_path / 'runs'
    output = root / 'test/evaluations/queue/baseline/520m'
    directory = output / 'queue'
    directory.mkdir(parents=True)
    atomic_json(directory / 'QUEUE.json', {'workers': 2, 'jobs': [{'id': 'one', 'state': 'PENDING'}]})
    env = dict(os.environ, MARIN1_RUN_ROOT=str(root), MARIN1_RUN_ID='test', MARIN1_EVAL_ID='queue',
               MARIN1_VARIANT='baseline', MARIN1_MODEL_SIZE='520m', MARIN1_EVAL_PYTHON=sys.executable,
               MARIN1_EVAL_DATA_ROOT=str(tmp_path), MARIN1_EVAL_GPU_COUNT='2',
               MARIN1_EVAL_NNODES='2', MARIN1_EVAL_GPUS_PER_NODE='1', MARIN1_STAGE='eval-queue')
    with queue_coordinator(env, {'output': output, 'address': '127.0.0.1'}) as rpc:
        options = dict(url=rpc['MARIN1_EVAL_QUEUE_URL'], token=rpc['MARIN1_EVAL_QUEUE_TOKEN'])
        assert claim(directory / 'QUEUE.json', 1, **options)['id'] == 'one'
        finish(directory / 'QUEUE.json', 'one', 1, **options)
    assert json.loads((directory / 'QUEUE.json').read_text())['jobs'][0]['state'] == 'COMPLETE'
    import urllib.error
    from marin1.eval_queue import queue_request
    with pytest.raises(urllib.error.URLError):
        queue_request('status', 0, **options)


def test_worker_supervisor_reads_rpc_state_not_shared_queue(tmp_path, monkeypatch):
    import os
    import sys
    import threading
    from marin1.eval_queue import coordinator_server, supervise
    state_path = tmp_path / 'master-state.json'
    atomic_json(state_path, {'workers': 2, 'jobs': [{'id': str(i), 'state': 'PENDING'} for i in range(7)]})
    # A worker node may have a stale/corrupt cached queue file from the old run.
    # Both claims and progress must use authoritative master state instead.
    (tmp_path / 'QUEUE.json').write_text('{stale cached data')
    with coordinator_server(state_path, 'test-token', host='127.0.0.1') as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv('MARIN1_EVAL_QUEUE_URL', f'http://127.0.0.1:{server.server_port}')
        monkeypatch.setenv('MARIN1_EVAL_QUEUE_TOKEN', 'test-token')
        code = 'from pathlib import Path; from marin1.eval_queue import claim, finish; import sys\np=Path(sys.argv[1]); i=int(sys.argv[2])\nwhile (job := claim(p,i)) is not None: finish(p,job["id"],i)'
        try:
            supervise([[sys.executable, '-c', code, str(tmp_path / 'QUEUE.json'), str(i)] for i in range(2)], tmp_path)
            assert all(j['state'] == 'COMPLETE' for j in json.loads(state_path.read_text())['jobs'])
            assert (tmp_path / 'QUEUE.json').read_text() == '{stale cached data'
        finally:
            server.shutdown()
            thread.join(10)
