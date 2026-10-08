"""Actual two-node CPU training/coordination with isolated synthetic evaluator boundary."""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

import pytest
from marin1.pipeline import settings, completed_training
from marin1.post_train import evaluation_env
from test_train_end_to_end import fixture_files
from test_launch import environment as platform_environment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('rank', range(4))
def test_after_train_log14_allocation_only_coordinates_workers(tmp_path, rank):
    from marin1.pipeline import post_command
    env = fixture_pipeline(tmp_path)
    env.update(platform_environment(4, 'master' if rank == 0 else 'worker', max(0, rank - 1)))
    env.update(MARIN1_STAGE='after-train', MARIN1_NNODES='1', MARIN1_GPU_COUNT='1',
               MARIN1_TRAIN_TOPOLOGY='4n8g', MARIN1_DATA_MANIFEST=str(tmp_path / 'data.json'))
    s = settings(env)
    assert (s['nodes'], s['rank']) == (4, rank)
    assert s['identity']['nnodes'] == 4 and s['identity']['gpus_per_node'] == 8
    args = post_command(s, env)
    assert '--nnodes=4' in args and '--nproc-per-node=1' in args
    # Training must retain its strict hardware/configuration checks.
    with pytest.raises(ValueError, match='MARIN1_NNODES differs'):
        settings(dict(env, MARIN1_STAGE='full'))


def fixture_pipeline(tmp):
    fixture_files(tmp)
    recipe = json.loads((tmp / 'recipe.json').read_text())
    recipe['models']['1.2b'] = recipe['models'].pop('130m')
    (tmp / 'recipe.json').write_text(json.dumps(recipe))
    code = tmp / 'code'
    shutil.copytree(ROOT, code, ignore=shutil.ignore_patterns('artifacts', '__pycache__', '.pytest_cache'))
    # Synthetic reports exist only in pytest's temporary directory. No formal data is touched.
    (code / 'marin1/eval_preflight.py').write_text('''import json
def environment_identity():
    return {'scope': 'synthetic CPU evaluator fixture'}
if __name__ == '__main__':
    print(json.dumps({'state': 'EVAL_ENVIRONMENT_READY', **environment_identity()}))
''')
    (code / 'jobs/05_eval.sh').write_text('exec "$MARIN1_EVAL_PYTHON" "$PYTHONPATH/tests/fake_eval.py"\n')
    (code / 'tests/fake_eval.py').write_text('''import os,json,time
from pathlib import Path
from marin1.pipeline import settings,completed_training,sha
from marin1.post_train import atomic_json
s=settings(dict(os.environ,MARIN1_STAGE='after-train')); training=completed_training(s)
assert not any(k in os.environ for k in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','MASTER_ADDR','GROUP_RANK'))
if (s['output']/'inject_failure').exists(): raise RuntimeError('injected evaluator failure')
with (s['output']/'evaluator_calls.log').open('a') as log: log.write(os.environ['MARIN1_STAGE']+'\\n')
time.sleep(.3)
meta={'checkpoint':str(s['checkpoint']/'checkpoint.pt'),'checkpoint_sha256':sha(s['checkpoint']/'checkpoint.pt'),'step':s['steps'],'training_identity':training['identity']}
r={'state':'COMPLETE','model':meta}
if os.environ['MARIN1_STAGE']=='paloma':
 r.update(paloma_c4_en_loss=3.,perplexity=20.)
 atomic_json(s['output']/'paloma/report.json',r)
else:
 for suite in ('paper10','core13','v100_10'):
  r.update(aggregate={'name':'test_only','value':.5},metrics=[{'task':'synthetic','shots':0,'metric':'acc','score':.5}])
  atomic_json(s['output']/suite/'EVALUATION_SUCCESS.json',r)
''')
    subprocess.run([sys.executable, str(code / 'tools/package_deployment.py')], check=True, capture_output=True)
    (tmp / 'DATA_MANIFEST.json').write_text('{}')
    env = dict(os.environ, PYTHONPATH=str(code), PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'],
               MARIN1_TEST_CPU='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               MARIN1_NNODES='2', MARIN1_GPU_COUNT='1', MARIN1_MASTER_ADDR='127.0.0.1',
               MARIN1_RUN_ID='pipeline-test', MARIN1_STAGE='full', MARIN1_DIRECT_FULL='1',
               MARIN1_MODEL_SIZE='1.2b', MARIN1_VARIANT='vertikv', MARIN1_PRECISION='fp32',
               MARIN1_DATA_MANIFEST=str(tmp / 'data.json'), MARIN1_RUN_ROOT=str(tmp / 'runs'),
               MARIN1_CONTRACT=str(tmp / 'recipe.json'), MARIN1_SAVE_INTERVAL='10',
               MARIN1_EVAL_DATA_ROOT=str(tmp), MARIN1_EVAL_PYTHON=sys.executable,
               MARIN1_CODE_ROOT=str(code), MARIN1_TIMEOUT_SECONDS='30', MARIN1_EVAL_TIMEOUT_SECONDS='60')
    for k in list(env):
        if k.startswith(('LPAI_', 'VC_', 'TORCHELASTIC_', 'ROLE_', 'GROUP_')) or k in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
            env.pop(k)
    return env


def run_nodes(tmp, env, success=True):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    procs, streams = [], []
    try:
        for rank in range(int(env.get('LPAI_ALL_NUM', env['MARIN1_NNODES']))):
            stream = (tmp / f'pipeline-{rank}.log').open('w'); streams.append(stream)
            procs.append(subprocess.Popen(['bash', str(Path(env.get('MARIN1_PIPELINE_ROOT', env['MARIN1_CODE_ROOT'])) / 'start.sh')],
                         env=dict(env, MARIN1_NODE_RANK=str(rank), MARIN1_MASTER_PORT=str(port)),
                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True))
        deadline = time.monotonic() + 100
        codes = [p.wait(timeout=max(1, deadline-time.monotonic())) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
        for stream in streams: stream.close()
    assert all((c == 0) == success for c in codes), '\n'.join(Path(s.name).read_text()[-12000:] for s in streams)


def test_pipeline_full_failure_and_single_gpu_resume(tmp_path):
    env = fixture_pipeline(tmp_path)
    run_nodes(tmp_path, env)
    train = tmp_path / 'runs/pipeline-test/2n1g/vertikv/full/1.2b'
    output = tmp_path / 'runs/pipeline-test/evaluations/after-full-v1/vertikv/1.2b'
    original = (train / 'metrics.jsonl').read_bytes()
    assert (output / 'PIPELINE_SUCCESS.json').is_file()
    assert (output / 'results_bundle.tar.gz').is_file()
    assert len((output / 'scores.csv').read_text().splitlines()) == 9
    (output / 'inject_failure').touch()
    run_nodes(tmp_path, env, success=False)
    assert not (output / 'PIPELINE_SUCCESS.json').exists()
    assert (train / 'SUCCESS.json').exists()
    assert (train / 'metrics.jsonl').read_bytes() == original
    (output / 'inject_failure').unlink()
    # Independent one-GPU allocation can finish a previous two-node training run.
    env.update(MARIN1_STAGE='after-train', MARIN1_NNODES='1', MARIN1_TRAIN_TOPOLOGY='2n1g')
    # A separately deployed evaluation fix must preserve the original training
    # manifest/identity and must never re-enter training under its own code hash.
    eval_code = tmp_path / 'evaluation-fix'
    shutil.copytree(Path(env['MARIN1_CODE_ROOT']), eval_code,
                    ignore=shutil.ignore_patterns('artifacts', '__pycache__', '.pytest_cache'))
    (eval_code / 'README.md').write_text('Independent evaluation repair\n')
    subprocess.run([sys.executable, str(eval_code / 'tools/package_deployment.py')], check=True, capture_output=True)
    env['MARIN1_PIPELINE_ROOT'] = str(eval_code)
    run_nodes(tmp_path, env)
    assert (output / 'PIPELINE_SUCCESS.json').is_file()
    assert (train / 'metrics.jsonl').read_bytes() == original
    calls = (output / 'evaluator_calls.log').read_text().splitlines()
    # Replay log-14: single-GPU eval JSON submitted on a multi-node allocation.
    env.update(LPAI_ALL_NUM='2', LPAI_MASTER_NUM='1', LPAI_WORKER_NUM='1',
               LPAI_MASTER_GPU='8', LPAI_WORKER_GPU='8')
    run_nodes(tmp_path, env)
    assert (output / 'PIPELINE_SUCCESS.json').is_file()
    assert (train / 'metrics.jsonl').read_bytes() == original
    assert (output / 'evaluator_calls.log').read_text().splitlines() == calls + ['paloma', 'eval-all']
    # Wrong original recipe/data/variant must never silently reuse completed training.
    env.update(MARIN1_PRECISION='bf16', MARIN1_NODE_RANK='0', MARIN1_MASTER_PORT='2222')
    with pytest.raises(ValueError, match='identity differs'):
        completed_training(settings(env))


def test_eval_env_removes_training_distributed_context():
    env = dict(MARIN1_RUN_ROOT='/tmp/test', RANK='0', WORLD_SIZE='32', LOCAL_RANK='0',
               LOCAL_WORLD_SIZE='8', GROUP_RANK='0', ROLE_RANK='0', MASTER_ADDR='host',
               TORCHELASTIC_RUN_ID='id', LPAI_ALL_NUM='4')
    clean = evaluation_env(env, {'checkpoint': Path('/tmp/ckpt'), 'train_topology': '4n8g', 'eval_id': 'test'})
    assert clean['MARIN1_NNODES'] == clean['MARIN1_GPU_COUNT'] == '1'
    assert clean['MARIN1_TRAIN_TOPOLOGY'] == '4n8g'
    assert not (set(env) - {'MARIN1_RUN_ROOT'}) & set(clean)
