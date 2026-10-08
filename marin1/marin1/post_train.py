"""Coordinate single-GPU or shared multinode independent-task evaluation."""
from __future__ import annotations
import csv
import fcntl
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
import secrets
from contextlib import contextmanager, ExitStack

from .pipeline import ROOT, completed_training, settings, sha
from .eval_preflight import environment_identity


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def evaluation_env(env, s):
    clean = {k: v for k, v in env.items() if not k.startswith(('LPAI_', 'VC_', 'TORCHELASTIC_', 'ROLE_', 'GROUP_'))
             and k not in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT')}
    clean.update(MARIN1_NNODES='1', MARIN1_GPU_COUNT='1', MARIN1_NODE_RANK='0',
                 MARIN1_EVAL_SUITE='all', MARIN1_TRAIN_TOPOLOGY=s['train_topology'],
                 MARIN1_EVAL_CHECKPOINT=str(s['checkpoint']), MARIN1_EVAL_ID=s['eval_id'], PYTHONPATH=str(ROOT))
    clean.setdefault('MARIN1_EVAL_ENV', str(Path(env['MARIN1_RUN_ROOT']) / 'eval-env-fix-20261003'))
    clean.setdefault('MARIN1_EVAL_PYTHON', str(Path(clean['MARIN1_EVAL_ENV']) / 'bin/python'))
    return clean


def export_results(s, training, timings):
    output = s['output']
    paloma = json.loads((output / 'paloma/report.json').read_text())
    suites = {name: json.loads((output / name / 'EVALUATION_SUCCESS.json').read_text())
              for name in ('paper10', 'core13', 'v100_10')}
    reports = [paloma, *suites.values()]
    if any(r.get('state') != 'COMPLETE' for r in reports):
        raise ValueError('incomplete/limited evaluation cannot produce PIPELINE_SUCCESS')
    metadata = paloma['model']
    if any(r['model'] != metadata for r in reports):
        raise ValueError('evaluation reports refer to different checkpoints')
    if (metadata.get('training_identity') != training['identity'] or metadata.get('step') != training['step']
            or Path(metadata['checkpoint']).resolve() != (s['checkpoint'] / 'checkpoint.pt').resolve()
            or metadata['checkpoint_sha256'] != sha(s['checkpoint'] / 'checkpoint.pt')):
        raise ValueError('evaluation checkpoint differs from the completed training run')
    summary = {'state': 'COMPLETE', 'training': training, 'paloma': paloma,
               'downstream': {k: {'aggregate': v['aggregate'], 'metrics': v['metrics'],
                                  'shared10_with_historical_figures': v.get('shared10_with_historical_figures')}
                              for k, v in suites.items()},
               'evaluation_session_seconds': timings, 'pipeline_manifest_sha256': sha(ROOT / 'MANIFEST.sha256'),
               'efficiency': json.loads((s['train'] / 'EFFICIENCY.json').read_text())}
    atomic_json(output / 'SUMMARY.json', summary)
    with (output / 'scores.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['suite', 'task', 'shots', 'metric', 'value'])
        for suite, report in suites.items():
            for row in report['metrics']:
                writer.writerow([suite, row['task'], row['shots'], row['metric'], row['score']])
            writer.writerow([suite, 'macro_average', '', report['aggregate']['name'], report['aggregate']['value']])
        for key in ('paloma_c4_en_loss', 'perplexity'):
            writer.writerow(['paloma', 'c4_en', '', key, paloma[key]])
    # Include detailed task samples and training curves, never the large model/optimizer checkpoint.
    files = [(p, str(Path('evaluation') / p.relative_to(output))) for p in output.rglob('*')
             if p.is_file() and p.name not in ('results_bundle.tar.gz', 'RESULTS.sha256', 'PIPELINE_STATUS.json', 'PIPELINE_SUCCESS.json')]
    for name in ('RUN_CONTRACT.json', 'SUCCESS.json', 'EFFICIENCY.json', 'metrics.jsonl', 'efficiency.jsonl'):
        p = s['train'] / name
        if p.exists():
            files.append((p, 'training/' + name))
    for directory in ('efficiency_sessions', 'paper_raw', 'diagnostics'):
        files.extend((p, str(Path('training') / p.relative_to(s['train'])))
                     for p in (s['train'] / directory).rglob('*') if p.is_file() and p.suffix != '.gz')
    manifest = output / 'RESULTS.sha256'
    manifest.write_text(''.join(f'{sha(p)}  {arc}\n' for p, arc in sorted(files, key=lambda pair: pair[1])))
    archive = output / 'results_bundle.tar.gz'
    temporary = archive.with_suffix('.tmp')
    with tarfile.open(temporary, 'w:gz') as tar:
        for p, arc in files:
            tar.add(p, arcname=arc)
        tar.add(manifest, arcname='RESULTS.sha256')
    temporary.replace(archive)
    return {'state': 'COMPLETE', 'completed_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'summary': str(output / 'SUMMARY.json'), 'bundle': str(archive), 'bundle_sha256': sha(archive),
            'checkpoint_sha256': metadata['checkpoint_sha256'], 'evaluation_session_seconds': timings}


def prepare_evaluation(env, s):
    training = completed_training(s)
    if training is None:
        raise ValueError('training is not complete')
    clean = evaluation_env(env, s)
    output = s['output']
    output.mkdir(parents=True, exist_ok=True)
    # A failure during a new attempt must not leave a stale combined-success marker.
    (output / 'PIPELINE_SUCCESS.json').unlink(missing_ok=True)
    atomic_json(output / 'PIPELINE_STATUS.json', {'state': 'EVALUATING', 'training_complete': True})
    timings = {}
    start = time.monotonic()
    eval_python = Path(clean['MARIN1_EVAL_PYTHON'])
    ready = Path(clean['MARIN1_EVAL_ENV']) / 'PREPARED.json'
    expected = environment_identity()
    if 'MARIN1_EVAL_PYTHON' not in env:
        ready.parent.mkdir(parents=True, exist_ok=True)
        with (ready.parent / '.prepare.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not eval_python.is_file() or not ready.exists() or json.loads(ready.read_text()) != expected:
                subprocess.run(['bash', str(ROOT / 'jobs/04_prepare_eval.sh')], env=clean, check=True)
                atomic_json(ready, expected)
    elif not eval_python.is_file():
        raise FileNotFoundError(eval_python)
    # Validate explicitly supplied interpreters too; a PREPARED marker alone is
    # insufficient if the image or installed packages changed.
    subprocess.run([str(eval_python), '-m', 'marin1.eval_preflight'], env=clean, check=True)
    timings['prepare'] = time.monotonic() - start
    return training, clean, timings


def evaluate(env, s):
    training, clean, timings = prepare_evaluation(env, s)
    output = s['output']
    workers = int(clean.get('MARIN1_EVAL_GPU_COUNT', '1'))
    stages = ('eval-queue',) if workers > 1 else ('paloma', 'eval-all')
    for stage in stages:
        start = time.monotonic()
        subprocess.run(['bash', str(ROOT / 'jobs/05_eval.sh')], env=dict(clean, MARIN1_STAGE=stage), check=True)
        timings[stage] = time.monotonic() - start
    result = export_results(s, training, timings)
    atomic_json(output / 'PIPELINE_SUCCESS.json', result)
    atomic_json(output / 'PIPELINE_STATUS.json', result)
    return result


@contextmanager
def queue_coordinator(clean, s):
    directory = s['output'] / 'queue'
    token = secrets.token_urlsafe(32)
    ready = directory / 'COORDINATOR.json'
    ready.unlink(missing_ok=True)
    with (directory / 'coordinator.log').open('a') as stream:
        process = subprocess.Popen(['bash', str(ROOT / 'jobs/05_eval.sh')],
            env=dict(clean, MARIN1_EVAL_QUEUE_PHASE='serve', MARIN1_EVAL_QUEUE_TOKEN=token),
            stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while not ready.exists():
                if process.poll() is not None:
                    raise RuntimeError(f'queue coordinator exited; see {directory}/coordinator.log')
                if time.monotonic() >= deadline:
                    raise TimeoutError('queue coordinator startup timed out')
                time.sleep(.1)
            port = json.loads(ready.read_text())['port']
            address = s['address']
            if ':' in address:
                address = '[' + address + ']'
            yield {'MARIN1_EVAL_QUEUE_URL': f'http://{address}:{port}', 'MARIN1_EVAL_QUEUE_TOKEN': token}
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def distributed_evaluate(env, s, dist):
    """Only rank zero mutates run state; every node launches its own GPU workers."""
    rank, nodes = dist.get_rank(), dist.get_world_size()
    setup, lock = [None], None
    resources = ExitStack()
    try:
        if rank == 0:
            try:
                directory = s['output'] / 'queue'
                directory.mkdir(parents=True, exist_ok=True)
                lock = (directory / '.run.lock').open('w')
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                training, clean, timings = prepare_evaluation(env, s)
                clean.update(MARIN1_EVAL_NNODES=str(nodes), MARIN1_EVAL_NODE_RANK='0',
                             MARIN1_EVAL_GPUS_PER_NODE=env['MARIN1_EVAL_GPUS_PER_NODE'],
                             MARIN1_STAGE='eval-queue')
                subprocess.run(['bash', str(ROOT / 'jobs/05_eval.sh')],
                               env=dict(clean, MARIN1_EVAL_QUEUE_PHASE='initialize'), check=True)
                clean.update(resources.enter_context(queue_coordinator(clean, s)))
                setup[0] = {'state': 'READY', 'training': training, 'clean': clean, 'timings': timings}
            except Exception:
                setup[0] = {'state': 'EVALUATION_FAILED', 'error': traceback.format_exc()}
        dist.broadcast_object_list(setup, src=0)
        if setup[0]['state'] != 'READY':
            return setup[0]
        clean = dict(setup[0]['clean'], MARIN1_EVAL_NODE_RANK=str(rank))
        # Keep local runtime settings local; rank zero's CUDA visibility may differ.
        for name in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'PATH'):
            if name in env:
                clean[name] = env[name]
            else:
                clean.pop(name, None)
        started = time.monotonic()
        error = None
        try:
            subprocess.run([clean['MARIN1_EVAL_PYTHON'], '-m', 'marin1.eval_preflight'], env=clean, check=True)
            subprocess.run(['bash', str(ROOT / 'jobs/05_eval.sh')],
                           env=dict(clean, MARIN1_EVAL_QUEUE_PHASE='work'), check=True)
        except Exception:
            error = traceback.format_exc()
        errors = [None] * nodes
        dist.all_gather_object(errors, error)
        result = [None]
        if rank == 0:
            try:
                if any(errors):
                    raise RuntimeError(f'evaluation node failures: {errors}')
                subprocess.run(['bash', str(ROOT / 'jobs/05_eval.sh')],
                               env=dict(clean, MARIN1_EVAL_QUEUE_PHASE='finalize'), check=True)
                timings = setup[0]['timings']
                timings['eval-queue'] = time.monotonic() - started
                result[0] = export_results(s, setup[0]['training'], timings)
                atomic_json(s['output'] / 'PIPELINE_SUCCESS.json', result[0])
            except Exception:
                result[0] = {'state': 'EVALUATION_FAILED', 'error': traceback.format_exc()}
        dist.broadcast_object_list(result, src=0)
        return result[0]
    finally:
        resources.close()
        if lock is not None:
            lock.close()


def main():
    import torch.distributed as dist
    dist.init_process_group('gloo', timeout=dt.timedelta(seconds=int(os.environ.get('MARIN1_EVAL_TIMEOUT_SECONDS', '604800'))))
    result = [None]
    s = None
    try:
        if int(os.environ.get('MARIN1_EVAL_GPU_COUNT', '1')) > 1 and dist.get_world_size() > 1:
            s = settings(os.environ)
            result[0] = distributed_evaluate(os.environ, s, dist)
        else:
            if dist.get_rank() == 0:
                try:
                    s = settings(os.environ)
                    result[0] = evaluate(os.environ, s)
                except Exception:
                    result[0] = {'state': 'EVALUATION_FAILED', 'error': traceback.format_exc()}
            dist.broadcast_object_list(result, src=0)
        if dist.get_rank() == 0 and s is not None:
            atomic_json(s['output'] / 'PIPELINE_STATUS.json', result[0])
        print(json.dumps(result[0], ensure_ascii=False), flush=True)
        return 0 if result[0]['state'] == 'COMPLETE' else 1
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    raise SystemExit(main())
