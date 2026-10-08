"""One torchrun agent per homogeneous GPU node (no Ray dependency)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


def topology(env):
    nodes = int(env.get('MARIN1_NNODES', env.get('LPAI_ALL_NUM', '1')))
    gpus = int(env.get('MARIN1_GPU_COUNT', '8'))
    if nodes < 1 or gpus < 1:
        raise ValueError('node count and GPUs per node must be positive')
    if env.get('LPAI_ALL_NUM') and int(env['LPAI_ALL_NUM']) != nodes:
        raise ValueError('MARIN1_NNODES differs from LPAI_ALL_NUM; use only GPU training roles')
    for role in ('MASTER', 'WORKER'):
        if int(env.get(f'LPAI_{role}_NUM', '0')) and int(env.get(f'LPAI_{role}_GPU', str(gpus))) != gpus:
            raise ValueError('all master/worker nodes must have the same GPU count (no CPU-only master)')
    # LPAI's VC_TASK_INDEX is role-local in real master+worker jobs:
    # master-0 and worker-0 both receive zero. Order GPU masters before workers.
    role = env.get('LPAI_ROLE', '').lower()
    index = env.get('LPAI_ROLE_INDEX')
    masters = int(env.get('LPAI_MASTER_NUM', '0'))
    workers = int(env.get('LPAI_WORKER_NUM', '0'))
    role_rank = None
    if role in ('master', 'worker') and index is not None and masters + workers:
        if masters + workers != nodes:
            raise ValueError('master/worker role counts differ from requested node count')
        index = int(index)
        if not 0 <= index < (masters if role == 'master' else workers):
            raise ValueError('role index is outside the configured role count')
        role_rank = index + (masters if role == 'worker' else 0)
    rank = env.get('MARIN1_NODE_RANK')
    if rank is None:
        if role_rank is not None:
            rank = role_rank
        elif nodes == 1:
            rank = 0
        else:
            raise ValueError('missing global node rank: LPAI master/worker role layout or MARIN1_NODE_RANK required; VC_TASK_INDEX is not global')
    rank = int(rank)
    if not 0 <= rank < nodes:
        raise ValueError('node rank must be in [0, nnodes)')
    if role_rank is not None and rank != role_rank:
        raise ValueError('explicit node rank differs from platform role layout')
    address = env.get('MARIN1_MASTER_ADDR') or env.get('MASTER_ADDR') or env.get('LPAI_MASTER_0_HOST') or env.get('LPAI_MASTER_HOST') or env.get('LPAI_WORKER_0_HOST')
    port = env.get('MARIN1_MASTER_PORT') or env.get('MASTER_PORT') or env.get('LPAI_MASTER_0_PORT') or env.get('LPAI_MASTER_PORT') or env.get('LPAI_WORKER_0_PORT')
    if nodes > 1 and (not address or not port):
        raise ValueError('multi-node launch needs platform MASTER_ADDR/MASTER_PORT or MARIN1_MASTER_ADDR/MARIN1_MASTER_PORT')
    if port is not None and not 0 < int(port) < 65536:
        raise ValueError('invalid rendezvous port')
    return nodes, gpus, rank, address, port


def command(env):
    nodes, gpus, rank, address, port = topology(env)
    stage = env.get('MARIN1_STAGE', 'preflight')
    if stage not in ('preflight', 'smoke10', 'smoke100', 'full'):
        raise ValueError('stage must be preflight, smoke10, smoke100 or full')
    run_id = env.get('MARIN1_RUN_ID', '')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', run_id):
        raise ValueError('set a stable MARIN1_RUN_ID (letters, digits, underscores or hyphens)')
    for field in ('MARIN1_DATA_MANIFEST', 'MARIN1_RUN_ROOT'):
        if not env.get(field):
            raise ValueError(f'{field} is required')
    args = [sys.executable, '-m', 'torch.distributed.run', f'--nnodes={nodes}',
            f'--nproc-per-node={gpus}', '--max-restarts=0']
    timeout = int(env.get('MARIN1_TIMEOUT_SECONDS', '300'))
    if timeout < 1:
        raise ValueError('MARIN1_TIMEOUT_SECONDS must be positive')
    args += [f'--rdzv-conf=timeout={timeout}']
    if nodes == 1:
        args += ['--standalone']
    else:
        args += [f'--node-rank={rank}', f'--master-addr={address}', f'--master-port={port}', '--rdzv-backend=static']
    args += ['-m', 'marin1.train', '--mode', stage, '--variant', env.get('MARIN1_VARIANT', 'vertikv'),
             '--model-size', env.get('MARIN1_MODEL_SIZE', '130m'), '--run-id', run_id,
             '--data-manifest', env['MARIN1_DATA_MANIFEST'], '--run-root', env['MARIN1_RUN_ROOT'],
             '--micro-batch-size', env.get('MARIN1_MICRO_BATCH_SIZE', '1'),
             '--precision', env.get('MARIN1_PRECISION', 'bf16'), '--resume', env.get('MARIN1_RESUME', 'auto'),
             '--save-interval', env.get('MARIN1_SAVE_INTERVAL', '100'), '--log-interval', env.get('MARIN1_LOG_INTERVAL', '1')]
    if env.get('MARIN1_ATTENTION_BACKEND'):
        args += ['--attention-backend', env['MARIN1_ATTENTION_BACKEND']]
    if env.get('MARIN1_FLASH_VALIDATION_REPORT'):
        args += ['--flash-validation-report', env['MARIN1_FLASH_VALIDATION_REPORT']]
    direct_full = env.get('MARIN1_DIRECT_FULL', '0')
    if direct_full not in ('0', '1'):
        raise ValueError('MARIN1_DIRECT_FULL must be 0 or 1')
    if direct_full == '1':
        if stage != 'full':
            raise ValueError('MARIN1_DIRECT_FULL=1 requires MARIN1_STAGE=full')
        args += ['--direct-full']
    args += ['--seed', env.get('MARIN1_SEED', '0')]
    if env.get('MARIN1_SAMPLING_PLAN'):
        args += ['--sampling-plan', env['MARIN1_SAMPLING_PLAN']]
    if env.get('MARIN1_CONTRACT'):
        args += ['--contract', env['MARIN1_CONTRACT']]
    if env.get('MARIN1_MILESTONE_PLAN'):
        args += ['--milestone-plan', env['MARIN1_MILESTONE_PLAN']]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cmd = command(os.environ)
    print(json.dumps({'launch': cmd, 'topology': topology(os.environ)}, ensure_ascii=False), flush=True)
    if not args.dry_run:
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                   OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '1'), TOKENIZERS_PARALLELISM='false')
        os.execvpe(cmd[0], cmd, env)


if __name__ == '__main__':
    main()
