"""A shared queue of real evaluation work across four models and sixteen GPUs."""
import argparse
import copy
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
import traceback

from .pipeline import ROOT, completed_training, settings
from .post_train import prepare_evaluation, export_results, evaluation_env
from .eval_queue import (make_jobs, local_worker_ids, coordinator_server, queue_request,
                         finish, supervise, finalize_queue)
from .train import atomic_json, utc_now


PLAN = ROOT / 'configs/four_model_evaluation.example.json'


def evaluation_items(allocated, plan):
    items = []
    for profile in plan['evaluations']:
        env = dict(allocated, **profile)
        env.update(MARIN1_STAGE='after-train', MARIN1_EVAL_BATCH_SIZE=str(plan['batch_size']))
        state = settings(env)
        if (state['nodes'] != 2 or env['MARIN1_EVAL_GPU_COUNT'] != '16'
                or env['MARIN1_EVAL_GPUS_PER_NODE'] != '8'
                or env.get('MARIN1_EVAL_LIMIT') or env.get('MARIN1_EVAL_ALLOW_PARTIAL', '0') != '0'):
            raise ValueError('four-model evaluation requires two nodes, 16 GPUs, and full datasets')
        items.append((env, state))
    if [(e['MARIN1_MODEL_SIZE'], e['MARIN1_VARIANT']) for e, _ in items] != [
            ('130m', 'baseline'), ('130m', 'vertikv'), ('300m', 'baseline'), ('300m', 'vertikv')]:
        raise ValueError('four-model evaluation plan differs from the requested experiment set')
    return items


def shared_jobs(protocol, experiments):
    jobs = []
    for experiment in experiments:
        jobs.extend(dict(job, id=experiment + '/' + job['id'], experiment=experiment)
                    for job in make_jobs(protocol))
    return sorted(jobs, key=lambda job: -job['priority'])


def worker(index, runtime_path):
    import torch
    from transformers import AutoTokenizer
    from lm_eval.tasks import TaskManager
    from .eval_model import load_model
    from .evaluate import install_datasets_compat, verify_harness, run_suite
    from .eval_paloma import evaluate_checkpoint
    from types import SimpleNamespace

    runtime = json.loads(runtime_path.read_text())
    local_gpu = index % runtime['gpus_per_node']
    torch.set_num_threads(1)
    torch.cuda.set_device(local_gpu)
    install_datasets_compat(Path(runtime['data_root']))
    harness = verify_harness()
    manager = TaskManager()
    tokenizer = AutoTokenizer.from_pretrained(Path(runtime.get('tokenizer', ROOT / 'evaluation/tokenizer')), local_files_only=True)
    protocol = json.loads((ROOT / 'configs/evaluation.json').read_text())
    current, model, metadata = None, None, None
    while (job := queue_request('claim', index, preferred_model=current)) is not None:
        descriptor = runtime['models'][job['experiment']]
        if current != job['experiment']:
            if model is not None:
                del model
                torch.cuda.empty_cache()
            model, metadata = load_model(Path(descriptor['checkpoint']), f'cuda:{local_gpu}')
            if (metadata['training_identity'] != descriptor['training_identity']
                    or metadata['step'] != descriptor['step']):
                raise ValueError('shared worker checkpoint differs from the verified training identity')
            current = job['experiment']
        args = SimpleNamespace(output=Path(descriptor['output']),
            data_root=Path(runtime['data_root']), tokenizer=Path(runtime.get('tokenizer', ROOT / 'evaluation/tokenizer')),
            checkpoint=Path(descriptor['checkpoint']), device=f'cuda:{local_gpu}',
            batch_size=runtime['batch_size'], precision='bf16', limit=None, allow_partial=False)
        start = time.monotonic()
        print(json.dumps(dict(state='TASK_STARTED', worker=index, task=job['id'],
                              time_utc=utc_now())), flush=True)
        try:
            if job['id'].endswith('/paloma'):
                paloma = copy.copy(args)
                # C4 scores every position; its full-vocabulary loss uses far more
                # memory than short multiple-choice continuations.
                paloma.batch_size = 8
                paloma.output = args.output / 'paloma/report.json'
                paloma.raw_root = Path(runtime.get('paloma_root', ROOT / 'evaluation/paloma_c4_en'))
                evaluate_checkpoint(paloma, model, metadata, tokenizer)
            else:
                run_suite(args, model, tokenizer, metadata, protocol, job['suite'], harness, manager,
                          task_filter=job['task'], finalize=False, subtask=job.get('subtask'))
        except Exception:
            error = traceback.format_exc()
            finish(Path(runtime['queue_dir']) / 'QUEUE.json', job['id'], index, error)
            print(error, flush=True)
        else:
            finish(Path(runtime['queue_dir']) / 'QUEUE.json', job['id'], index)
            print(json.dumps(dict(state='TASK_COMPLETE', worker=index, task=job['id'],
                                  elapsed_seconds=time.monotonic() - start)), flush=True)


def collective(plan, items, dist):
    from types import SimpleNamespace
    rank = dist.get_rank()
    nodes = dist.get_world_size()
    per_node = int(items[0][0].get('MARIN1_EVAL_GPUS_PER_NODE', '8'))
    workers = int(items[0][0].get('MARIN1_EVAL_GPU_COUNT', str(nodes * per_node)))
    if workers != nodes * per_node:
        raise ValueError('evaluation worker count differs from the allocated nodes')
    root = Path(items[0][0]['MARIN1_RUN_ROOT']) / plan['global_run_id']
    directory = root / 'queue'
    runtime_path = root / 'RUNTIME.json'
    setup = [None]
    lock = server = thread = None
    try:
        if rank == 0:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                lock = (directory / '.run.lock').open('w')
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                models = {}
                protocol = json.loads((ROOT / 'configs/evaluation.json').read_text())
                for env, state in items:
                    training, clean, _ = prepare_evaluation(env, state)
                    models[env['MARIN1_RUN_ID']] = dict(checkpoint=str(state['checkpoint']),
                        output=str(state['output']), training_identity=training['identity'],
                        step=training['step'])
                atomic_json(runtime_path, dict(models=models, data_root=clean['MARIN1_EVAL_DATA_ROOT'],
                    tokenizer=clean.get('MARIN1_TOKENIZER', str(ROOT / 'evaluation/tokenizer')),
                    paloma_root=clean.get('MARIN1_PALOMA_ROOT', str(ROOT / 'evaluation/paloma_c4_en')),
                    batch_size=plan['batch_size'], queue_dir=str(directory), gpus_per_node=per_node))
                jobs = shared_jobs(protocol, models)
                atomic_json(directory / 'QUEUE.json', dict(created_at=utc_now(), workers=workers,
                    nnodes=nodes, gpus_per_node=per_node, jobs=jobs))
                token = secrets.token_urlsafe(32)
                server = coordinator_server(directory / 'QUEUE.json', token)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                address = items[0][1]['address']
                if ':' in address:
                    address = '[' + address + ']'
                setup[0] = dict(state='READY', clean=clean,
                    url=f'http://{address}:{server.server_port}', token=token)
                atomic_json(root / 'STATUS.json', dict(state='EVALUATING', tasks=len(jobs),
                    mmlu_subject_tasks=sum('subtask' in j for j in jobs), models=list(models)))
            except Exception:
                setup[0] = dict(state='FAILED', error=traceback.format_exc())
        dist.broadcast_object_list(setup, src=0)
        if setup[0]['state'] != 'READY':
            raise RuntimeError(setup[0]['error'])
        env = dict(setup[0]['clean'], MARIN1_EVAL_QUEUE_URL=setup[0]['url'],
            MARIN1_EVAL_QUEUE_TOKEN=setup[0]['token'], MARIN1_EVAL_MONITOR_GPU='1')
        # Node-local visibility and dynamic linker paths stay node-local.
        for key in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'PATH', 'MARIN1_EVAL_PYTHON', 'MARIN1_EVAL_ENV'):
            if key in os.environ:
                env[key] = os.environ[key]
            elif key not in ('MARIN1_EVAL_PYTHON', 'MARIN1_EVAL_ENV'):
                env.pop(key, None)
        cache = str(Path(items[0][0]['MARIN1_RUN_ROOT']) / 'eval-cache')
        env.update(PYTHONPATH=str(ROOT), OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
            HF_HOME=cache, HF_DATASETS_CACHE=cache + '/datasets', HF_HUB_CACHE=cache + '/hub',
            HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HUB_DISABLE_XET='1')
        started = time.monotonic()
        error = None
        previous = dict(os.environ)
        try:
            import torch
            import subprocess
            if torch.cuda.device_count() != per_node:
                raise ValueError('visible GPU count differs from evaluation GPUs per node')
            # Check the pinned interpreter on both nodes before starting workers.
            subprocess.run([env['MARIN1_EVAL_PYTHON'], '-m', 'marin1.eval_preflight'],
                           env=env, check=True)
            commands = [[env['MARIN1_EVAL_PYTHON'], '-m', 'marin1.four_model_eval',
                         '--worker-index', str(i), '--runtime', str(runtime_path)]
                        for i in local_worker_ids(workers, nodes, rank, per_node)]
            os.environ.clear()
            os.environ.update(env)
            supervise(commands, directory, rank * per_node)
        except Exception:
            error = traceback.format_exc()
        finally:
            os.environ.clear()
            os.environ.update(previous)
        errors = [None] * nodes
        dist.all_gather_object(errors, error)
        result = [None]
        if rank == 0:
            try:
                if any(errors):
                    raise RuntimeError(f'evaluation nodes failed: {errors}')
                queue = json.loads((directory / 'QUEUE.json').read_text())
                if any(j['state'] != 'COMPLETE' for j in queue['jobs']):
                    raise ValueError('shared evaluation queue is incomplete')
                results = {}
                for env, state in items:
                    experiment = env['MARIN1_RUN_ID']
                    jobs = [dict(j, id=j['id'].removeprefix(experiment + '/'))
                            for j in queue['jobs'] if j['experiment'] == experiment]
                    atomic_json(state['output'] / 'queue/QUEUE.json', dict(jobs=jobs,
                        shared_queue=str(directory), workers=workers, nnodes=nodes, gpus_per_node=per_node))
                    args = SimpleNamespace(output=state['output'], limit=None)
                    finalize_queue(args, protocol)
                    result_one = export_results(state, completed_training(state),
                        dict(shared_four_model_evaluation=time.monotonic() - started))
                    atomic_json(state['output'] / 'PIPELINE_SUCCESS.json', result_one)
                    atomic_json(state['output'] / 'PIPELINE_STATUS.json', result_one)
                    results[experiment] = result_one
                result[0] = dict(state='COMPLETE', completed_at_utc=utc_now(), results=results,
                    evaluation_tasks=len(queue['jobs']), evaluation_gpus=workers)
                atomic_json(root / 'SUCCESS.json', result[0])
            except Exception:
                result[0] = dict(state='EVALUATION_FAILED', error=traceback.format_exc())
            atomic_json(root / 'STATUS.json', result[0])
        dist.broadcast_object_list(result, src=0)
        print(json.dumps(result[0]), flush=True)
        return 0 if result[0]['state'] == 'COMPLETE' else 1
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(5)
        if lock is not None:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-index', type=int)
    parser.add_argument('--runtime', type=Path)
    args = parser.parse_args()
    if args.worker_index is not None:
        worker(args.worker_index, args.runtime)
        return 0
    import torch.distributed as dist
    dist.init_process_group('gloo', timeout=dt.timedelta(seconds=604800))
    try:
        plan = json.loads(PLAN.read_text())
        return collective(plan, evaluation_items(os.environ, plan), dist)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    raise SystemExit(main())
