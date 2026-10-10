"""One persistent model per GPU; claim independent evaluation tasks from a queue."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, build_opener, ProxyHandler

from .eval_model import ROOT
from .train import atomic_json, utc_now


def queue_update(path, update):
    with path.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text())
        result = update(state)
        atomic_json(path, state)
        return result


def claim_state(state, worker, preferred_model=None):
    pending = [j for j in state['jobs'] if j['state'] == 'PENDING']
    if preferred_model is not None:
        preferred = [j for j in pending if j.get('experiment') == preferred_model]
        pending = preferred or pending
    for job in pending:
        if job['state'] == 'PENDING':
            job.update(state='RUNNING', worker=worker, started_at=utc_now())
            return dict(job)
    return None


def finish_state(state, job_id, worker, error=None):
    job = next(job for job in state['jobs'] if job['id'] == job_id)
    if job['state'] != 'RUNNING' or job['worker'] != worker:
        raise ValueError('task ownership changed')
    job.update(state='FAILED' if error else 'COMPLETE', finished_at=utc_now())
    if error:
        job['error'] = error


def queue_request(operation, worker, *, url=None, token=None, **payload):
    url = url or os.environ['MARIN1_EVAL_QUEUE_URL']
    token = token or os.environ['MARIN1_EVAL_QUEUE_TOKEN']
    request = Request(url, data=json.dumps(dict(operation=operation, worker=worker, **payload)).encode(),
                      headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
    # Cluster-local RPC must not be sent through an image's HTTP proxy.
    with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
        return json.load(response)['result']


def claim(path, worker, *, url=None, token=None):
    if url or os.environ.get('MARIN1_EVAL_QUEUE_URL'):
        return queue_request('claim', worker, url=url, token=token)
    return queue_update(path, lambda state: claim_state(state, worker))


def finish(path, job_id, worker, error=None, *, url=None, token=None):
    if url or os.environ.get('MARIN1_EVAL_QUEUE_URL'):
        return queue_request('finish', worker, url=url, token=token, job_id=job_id, error=error)
    return queue_update(path, lambda state: finish_state(state, job_id, worker, error))


def coordinator_server(path, token, host='0.0.0.0', port=0):
    """A single master owns state in memory and serializes every claim/finish."""
    state = json.loads(path.read_text())
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.headers.get('Authorization') != 'Bearer ' + token:
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1024 * 1024:
                    raise ValueError('invalid queue request size')
                payload = json.loads(self.rfile.read(size))
                worker = payload['worker']
                if not isinstance(worker, int) or not 0 <= worker < state['workers']:
                    raise ValueError('queue worker out of range')
                if payload['operation'] == 'claim':
                    result = claim_state(state, worker, payload.get('preferred_model'))
                elif payload['operation'] == 'finish':
                    result = finish_state(state, payload['job_id'], worker, payload.get('error'))
                elif payload['operation'] == 'status':
                    result = {'workers': state['workers'], 'nnodes': state.get('nnodes'),
                              'gpus_per_node': state.get('gpus_per_node'),
                              'counts': {name: sum(j['state'] == name for j in state['jobs'])
                                         for name in ('PENDING', 'RUNNING', 'COMPLETE', 'FAILED')}}
                else:
                    raise ValueError('unknown queue operation')
                if payload['operation'] != 'status':
                    atomic_json(path, state)
                data = json.dumps({'result': result}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception:
                traceback.print_exc()
                self.send_error(500, 'queue request failed; see coordinator.log')

        def log_message(self, format, *args):
            pass
    # HTTPServer is deliberately single threaded: no shared-volume mutex needed.
    class Server(HTTPServer):
        request_queue_size = 128
    return Server((host, port), Handler)


def make_jobs(protocol):
    # Start the longest groups early, so short jobs can fill the other GPUs.
    priority = {'mmlu': 100, 'arithmetic': 80, 'hellaswag': 60, 'boolq': 50}
    jobs = [{'id': f'{suite}/{spec["task"]}_{spec["shots"]}shot', 'suite': suite,
             'task': f'{spec["task"]}_{spec["shots"]}shot', 'state': 'PENDING',
             'priority': priority.get(spec['task'], 10)}
            for suite, settings in protocol['suites'].items() for spec in settings['tasks']]
    jobs.append({'id': 'paloma', 'state': 'PENDING', 'priority': 70})
    from .mmlu_shards import subjects
    expanded = []
    for job in jobs:
        if job.get('task') == 'mmlu_5shot':
            for subject, count in subjects().items():
                expanded.append(dict(job, id=job['id'] + '/' + subject,
                                     subtask=subject, priority=100 + count))
        else:
            expanded.append(job)
    jobs = expanded
    if len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('duplicate evaluation jobs')
    return sorted(jobs, key=lambda job: -job['priority'])


def worker(args, protocol):
    import torch
    from transformers import AutoTokenizer
    from .eval_model import load_model
    from .evaluate import install_datasets_compat, verify_harness, run_suite
    from .eval_paloma import evaluate_checkpoint
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    index = args.worker_index
    local_index = index % args.gpus_per_node
    args.device = 'cpu' if args.cpu_test else f'cuda:{local_index}'
    if not args.cpu_test:
        torch.cuda.set_device(local_index)
    install_datasets_compat(args.data_root)
    harness = verify_harness()
    from lm_eval.tasks import TaskManager
    manager = TaskManager()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model, metadata = load_model(args.checkpoint, args.device, allow_partial=args.allow_partial)
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError('tokenizer vocabulary differs from checkpoint')
    print(json.dumps({'state': 'WORKER_READY', 'worker': index, 'device': args.device}), flush=True)
    path = args.output / 'queue/QUEUE.json'
    while (job := claim(path, index)) is not None:
        print(json.dumps({'state': 'TASK_STARTED', 'worker': index, 'task': job['id']}), flush=True)
        try:
            if job['id'] == 'paloma':
                paloma = copy.copy(args)
                paloma.output = args.output / 'paloma/report.json'
                paloma.raw_root = Path(os.environ.get('MARIN1_PALOMA_ROOT', ROOT / 'evaluation/paloma_c4_en'))
                evaluate_checkpoint(paloma, model, metadata, tokenizer)
            else:
                run_suite(args, model, tokenizer, metadata, protocol, job['suite'], harness, manager,
                          task_filter=job['task'], finalize=False, subtask=job.get('subtask'))
        except Exception:
            error = traceback.format_exc()
            finish(path, job['id'], index, error)
            print(error, flush=True)
        else:
            finish(path, job['id'], index)
            print(json.dumps({'state': 'TASK_COMPLETE', 'worker': index, 'task': job['id']}), flush=True)


def supervise(commands, directory, worker_offset=0):
    """Wait for all workers, clean up children on platform termination or failures."""
    processes, streams = [], []
    previous = signal.getsignal(signal.SIGTERM)
    def stop(signum, frame):
        raise InterruptedError('evaluation queue received SIGTERM')
    signal.signal(signal.SIGTERM, stop)
    try:
        for index, command in enumerate(commands):
            stream = (directory / f'gpu-{worker_offset + index}.log').open('a')
            streams.append(stream)
            processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
        last_report = 0
        while any(p.poll() is None for p in processes):
            if time.monotonic() - last_report >= 30:
                if os.environ.get('MARIN1_EVAL_QUEUE_URL'):
                    counts = queue_request('status', worker_offset)['counts']
                else:
                    state = json.loads((directory / 'QUEUE.json').read_text())
                    counts = {name: sum(j['state'] == name for j in state['jobs'])
                              for name in ('PENDING', 'RUNNING', 'COMPLETE', 'FAILED')}
                print(json.dumps({'evaluation_queue': counts, 'updated_at': utc_now()}), flush=True)
                if os.environ.get('MARIN1_EVAL_MONITOR_GPU') == '1':
                    from .gpu_monitor import record_sample
                    record_sample(directory, worker_offset)
                last_report = time.monotonic()
            time.sleep(.5)
        codes = [p.wait() for p in processes]
        if any(codes):
            raise RuntimeError(f'evaluation workers failed: {codes}; see {directory}/gpu-*.log')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()
        signal.signal(signal.SIGTERM, previous)


def initialize_queue(args, protocol):
    directory = args.output / 'queue'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'COORDINATOR.json').unlink(missing_ok=True)
    atomic_json(directory / 'QUEUE.json', {'created_at': utc_now(), 'workers': args.workers,
        'nnodes': args.nnodes, 'gpus_per_node': args.gpus_per_node, 'jobs': make_jobs(protocol)})


def finalize_queue(args, protocol):
    directory = args.output / 'queue'
    state = json.loads((directory / 'QUEUE.json').read_text())
    if any(job['state'] != 'COMPLETE' for job in state['jobs']):
        raise RuntimeError(f'evaluation queue incomplete; see {directory}/QUEUE.json')
    from .evaluate import finalize_suite
    metadata = json.loads((args.output / 'paloma/report.json').read_text())['model']
    from .mmlu_shards import merge_mmlu
    for suite, config in protocol['suites'].items():
        for spec in config['tasks']:
            if spec['task'] == 'mmlu':
                merge_mmlu(args, metadata, suite, spec)
    for suite in protocol['suites']:
        saved = json.loads((args.output / suite / 'EVAL_CONTRACT.json').read_text())
        if saved['model'] != metadata:
            raise ValueError('queue tasks used different checkpoints')
        finalize_suite(args, metadata, protocol, suite)
    print(json.dumps({'state': 'QUEUE_COMPLETE', 'tasks': len(state['jobs'])}), flush=True)


def local_worker_ids(workers, nnodes, node_rank, gpus_per_node):
    if nnodes < 1 or gpus_per_node < 1 or workers != nnodes * gpus_per_node:
        raise ValueError('total queue workers must equal nnodes * gpus_per_node')
    if not 0 <= node_rank < nnodes:
        raise ValueError('evaluation node rank out of range')
    return range(node_rank * gpus_per_node, (node_rank + 1) * gpus_per_node)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--nnodes', type=int, default=1)
    parser.add_argument('--node-rank', type=int, default=0)
    parser.add_argument('--gpus-per-node', type=int)
    # Multinode phases are coordinated by post_train's Gloo group and run lock.
    parser.add_argument('--queue-phase', choices=['initialize', 'serve', 'work', 'finalize'])
    parser.add_argument('--queue-port', type=int, default=int(os.environ.get('MARIN1_EVAL_QUEUE_PORT', '0')))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--tokenizer', type=Path, default=Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')))
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/evaluation.json')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--cpu-test', action='store_true')
    parser.add_argument('--worker-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers, batch size and limit must be positive')
    if args.cpu_test and not (args.allow_partial and args.limit is not None):
        parser.error('CPU queue tests require --allow-partial and --limit')
    args.gpus_per_node = args.gpus_per_node or args.workers
    indices = local_worker_ids(args.workers, args.nnodes, args.node_rank, args.gpus_per_node)
    protocol = json.loads(args.protocol.read_text())
    if args.worker_index is not None:
        worker(args, protocol)
        return
    directory = args.output / 'queue'
    directory.mkdir(parents=True, exist_ok=True)
    if args.queue_phase == 'initialize':
        initialize_queue(args, protocol)
        return
    if args.queue_phase == 'finalize':
        finalize_queue(args, protocol)
        return
    if args.queue_phase == 'serve':
        with coordinator_server(directory / 'QUEUE.json', os.environ['MARIN1_EVAL_QUEUE_TOKEN'],
                                port=args.queue_port) as server:
            atomic_json(directory / 'COORDINATOR.json', {'state': 'READY', 'port': server.server_port})
            server.serve_forever()
        return
    if args.nnodes > 1:
        if not os.environ.get('MARIN1_EVAL_QUEUE_URL'):
            raise ValueError('multinode queue requires its master coordinator URL')
        topology = queue_request('status', indices.start)
    import torch
    if not args.cpu_test and torch.cuda.device_count() != args.gpus_per_node:
        raise ValueError(f'queue expects {args.gpus_per_node} visible GPUs per node, '
                         f'found {torch.cuda.device_count()}')
    commands = [[sys.executable, '-m', 'marin1.eval_queue', *sys.argv[1:], '--worker-index', str(i)]
                for i in indices]
    if args.queue_phase == 'work':
        state = topology if args.nnodes > 1 else json.loads((directory / 'QUEUE.json').read_text())
        if (state['workers'], state['nnodes'], state['gpus_per_node']) != (
                args.workers, args.nnodes, args.gpus_per_node):
            raise ValueError('queue topology differs across nodes')
        supervise(commands, directory, args.node_rank * args.gpus_per_node)
        return
    if args.nnodes != 1:
        parser.error('multinode evaluation must be coordinated by MARIN1_STAGE=after-train/full')
    with (directory / '.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize_queue(args, protocol)
        supervise(commands, directory)
        finalize_queue(args, protocol)


if __name__ == '__main__':
    main()
