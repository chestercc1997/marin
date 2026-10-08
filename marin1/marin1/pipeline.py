"""Full training followed by collective post-training evaluation; existing runs are immutable."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from .config import load_train_config
from .data_gate import validate_data_gate
from .launch import topology

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def settings(env):
    coordination = dict(env)
    if env['MARIN1_STAGE'] == 'after-train':
        # A completed model needs one scorer, not a homogeneous training group.
        # Use the actual platform node layout for CPU coordination so workers
        # wait for rank zero instead of starting duplicate evaluation writers.
        coordination['MARIN1_NNODES'] = env.get('LPAI_ALL_NUM', env.get('MARIN1_NNODES', '1'))
        for role in ('MASTER', 'WORKER'):
            coordination.pop(f'LPAI_{role}_GPU', None)
    nodes, gpus, rank, address, port = topology(coordination)
    code = Path(env.get('MARIN1_CODE_ROOT', str(ROOT))).resolve()
    run_id = env['MARIN1_RUN_ID']
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', run_id):
        raise ValueError('invalid MARIN1_RUN_ID')
    eval_id = env.get('MARIN1_EVAL_ID', 'after-full-v1')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', eval_id):
        raise ValueError('invalid MARIN1_EVAL_ID')
    train_topology = env.get('MARIN1_TRAIN_TOPOLOGY', f"{env.get('MARIN1_NNODES', nodes)}n{gpus}g")
    match = re.fullmatch(r'([1-9][0-9]*)n([1-9][0-9]*)g', train_topology)
    if not match:
        raise ValueError('invalid MARIN1_TRAIN_TOPOLOGY')
    if env['MARIN1_STAGE'] == 'full' and train_topology != f'{nodes}n{gpus}g':
        raise ValueError('full training topology must equal allocated topology')
    tn, tg = map(int, match.groups())
    recipe = Path(env.get('MARIN1_CONTRACT', str(code / 'configs/official_1x.json')))
    size, variant = env['MARIN1_MODEL_SIZE'], env['MARIN1_VARIANT']
    aligned = 'levanter_aligned_v1' in (code / 'marin1/train.py').read_text()
    seed = int(env.get('MARIN1_SEED', '0' if aligned else '6198'))
    config, _ = load_train_config(recipe, model_size=size, variant=variant, mode='full',
                                 micro_batch_size=int(env.get('MARIN1_MICRO_BATCH_SIZE', '1')),
                                 seed=seed, activation_checkpointing=True)
    base = Path(env['MARIN1_RUN_ROOT']) / run_id
    train = base / train_topology / variant / 'full' / size
    output = base / 'evaluations' / eval_id / variant / size
    data = Path(env['MARIN1_DATA_MANIFEST']).resolve()
    if env['MARIN1_STAGE'] == 'full':
        validate_data_gate(recipe, data, env.get('MARIN1_SAMPLING_PLAN', str(code / f'configs/sampling/seed-{seed}.json')))
    identity = dict(run_id=run_id, nnodes=tn, gpus_per_node=tg, world_size=tn*tg,
                    model_size=size, variant=variant, seed=seed,
                    precision=env.get('MARIN1_PRECISION', 'bf16'),
                    micro_batch_size=config.micro_batch_size, global_batch_size=config.global_batch_size,
                    activation_checkpointing=True, data_manifest=str(data), data_sha256=sha(data),
                    recipe_sha256=sha(recipe), code_manifest_sha256=sha(code / 'MANIFEST.sha256'),
                    backend='gloo_cpu_test' if env.get('MARIN1_TEST_CPU') == '1' else 'nccl')
    if env.get('MARIN1_ATTENTION_BACKEND', 'sdpa') != 'sdpa':
        identity['attention_backend'] = env['MARIN1_ATTENTION_BACKEND']
    if '--direct-full' in (code / 'marin1/train.py').read_text():
        identity['stage_policy'] = 'direct_full' if env.get('MARIN1_DIRECT_FULL', '0') == '1' else 'staged'
    if aligned:
        sampling_path = Path(env.get('MARIN1_SAMPLING_PLAN', str(code / f'configs/sampling/seed-{seed}.json')))
        identity['training_protocol'] = 'levanter_aligned_v1'
        identity['sampling_plan_sha256'] = sha(sampling_path)
    if env.get('MARIN1_MILESTONE_PLAN'):
        identity['milestone_plan_sha256'] = sha(Path(env['MARIN1_MILESTONE_PLAN']))
    return dict(code=code, train=train, output=output, identity=identity, steps=config.total_steps,
                nodes=nodes, rank=rank, address=address, port=port, train_topology=train_topology,
                checkpoint=train / 'checkpoints' / f'step-{config.total_steps}', eval_id=eval_id)


def completed_training(s):
    marker = s['train'] / 'SUCCESS.json'
    if not marker.exists():
        return None
    saved = json.loads(marker.read_text())
    contract = json.loads((s['train'] / 'RUN_CONTRACT.json').read_text())
    if saved.get('identity') != s['identity'] or contract.get('identity') != s['identity']:
        raise ValueError('existing training identity differs; use original code/config or a NEW run ID')
    if saved.get('state') != 'TRAINING_RETURNED_SUCCESS' or saved.get('mode') != 'full' or saved.get('step') != s['steps']:
        raise ValueError('training success is not the requested complete full run')
    if Path(saved['checkpoint']).resolve() != s['checkpoint'].resolve():
        raise ValueError('training success points to a different checkpoint')
    if not (s['checkpoint'] / 'checkpoint.pt').is_file():
        raise FileNotFoundError('final checkpoint is missing')
    return saved


def training_command(s, env):
    if (s['code'] / 'train_start.sh').exists():
        return [sys.executable, str(s['code'] / 'paper_tools/paper_run.py'), '--code-root', str(s['code'])]
    observer = env.get('MARIN1_OBSERVER_ENTRY', str(s['code'].parent / 'marin1-paper-tools-20261002/start.sh'))
    return ['bash', observer]


def post_command(s, env):
    args = [sys.executable, '-m', 'torch.distributed.run', f"--nnodes={s['nodes']}",
            '--nproc-per-node=1', '--max-restarts=0',
            f"--rdzv-conf=timeout={env.get('MARIN1_TIMEOUT_SECONDS', '300')}"]
    if s['nodes'] == 1:
        args += ['--standalone']
    else:
        args += [f"--node-rank={s['rank']}", f"--master-addr={s['address']}",
                 f"--master-port={s['port']}", '--rdzv-backend=static']
    return args + ['-m', 'marin1.post_train']


def run_child(command, env):
    child = subprocess.Popen(command, env=env)
    previous = {}
    def forward(signum, frame):
        if child.poll() is None:
            child.send_signal(signum)
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, forward)
    try:
        return child.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    env = dict(os.environ)
    s = settings(env)
    eval_gpus = int(env.get('MARIN1_EVAL_GPU_COUNT', '1'))
    if eval_gpus < 1:
        raise ValueError('MARIN1_EVAL_GPU_COUNT must be positive')
    train_only = env.get('MARIN1_EVAL_AFTER_TRAIN', '1') == '0' and env['MARIN1_STAGE'] == 'full'
    if env.get('MARIN1_EVAL_AFTER_TRAIN', '1') not in ('0', '1'):
        raise ValueError('MARIN1_EVAL_AFTER_TRAIN must be 0 or 1')
    if not train_only and eval_gpus > 1:
        per_node = int(env.get('MARIN1_EVAL_GPUS_PER_NODE', str(eval_gpus)))
        if eval_gpus != s['nodes'] * per_node:
            raise ValueError('evaluation GPU count must equal allocated nodes * GPUs per node')
        env['MARIN1_EVAL_GPUS_PER_NODE'] = str(per_node)
    if env['MARIN1_STAGE'] == 'after-train' and s['rank'] == 0:
        print(f"After-train: {s['nodes']} allocated node(s), {eval_gpus} evaluation GPU(s) in the shared task queue. "
              f"Reading training topology {s['train_topology']}; training will not restart.", flush=True)
    # Reject diagnostic evaluation flags before starting a long full training job.
    if not train_only and (env.get('MARIN1_EVAL_LIMIT') or env.get('MARIN1_EVAL_ALLOW_PARTIAL', '0') != '0'):
        raise ValueError('automatic final evaluation requires the complete checkpoint and full task datasets')
    if not train_only and not Path(env['MARIN1_EVAL_DATA_ROOT'], 'DATA_MANIFEST.json').is_file():
        raise FileNotFoundError('offline evaluation data bundle DATA_MANIFEST.json missing')
    env.update(MARIN1_CODE_ROOT=str(s['code']), MARIN1_TRAIN_TOPOLOGY=s['train_topology'],
               MARIN1_EVAL_ID=s['eval_id'], PYTHONPATH=str(ROOT), OMP_NUM_THREADS=env.get('OMP_NUM_THREADS', '1'))
    complete = completed_training(s)
    if env['MARIN1_STAGE'] == 'full' and complete is None:
        result = run_child(training_command(s, env), env)
        if result:
            return result
    elif env['MARIN1_STAGE'] not in ('full', 'after-train'):
        raise ValueError('pipeline stage must be full or after-train')
    if completed_training(s) is None:
        raise ValueError('final full training SUCCESS.json is required before evaluation')
    if train_only:
        print('Training complete; MARIN1_EVAL_AFTER_TRAIN=0, training-only run finished', flush=True)
        return 0
    print('Training complete; starting collective post-training evaluation', flush=True)
    return run_child(post_command(s, env), env)


if __name__ == '__main__':
    raise SystemExit(main())
