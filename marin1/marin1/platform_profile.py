"""Resolve a training/evaluation profile against the platform's allocated nodes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .launch import topology


def resolve(profile, allocated):
    env = dict(allocated, **profile)
    role_nodes = sum(int(allocated.get(f'LPAI_{role}_NUM', '0')) for role in ('MASTER', 'WORKER'))
    nodes = int(allocated.get('LPAI_ALL_NUM', str(role_nodes or allocated.get('MARIN1_NNODES', profile['MARIN1_NNODES']))))
    role_gpus = {int(allocated[f'LPAI_{role}_GPU']) for role in ('MASTER', 'WORKER')
                 if int(allocated.get(f'LPAI_{role}_NUM', '0')) and f'LPAI_{role}_GPU' in allocated}
    if len(role_gpus) > 1:
        raise ValueError('automatic allocation requires equal GPUs per master/worker node')
    gpus = next(iter(role_gpus)) if role_gpus else int(allocated.get('MARIN1_GPU_COUNT', profile['MARIN1_GPU_COUNT']))
    env.update(MARIN1_NNODES=str(nodes), MARIN1_GPU_COUNT=str(gpus),
               MARIN1_EVAL_GPU_COUNT=str(nodes * gpus), MARIN1_EVAL_GPUS_PER_NODE=str(gpus))
    topology(env)  # Validate role counts, rank, GPU symmetry and rendezvous metadata.
    if env['MARIN1_STAGE'] == 'full':
        train_topology = f'{nodes}n{gpus}g'
        env['MARIN1_TRAIN_TOPOLOGY'] = train_topology
        # Different allocations must not share evaluation contracts or checkpoints.
        env['MARIN1_RUN_ID'] = profile['MARIN1_RUN_ID'] + '-' + train_topology
    elif env['MARIN1_STAGE'] == 'after-train':
        if not profile.get('MARIN1_TRAIN_TOPOLOGY'):
            raise ValueError('after-train auto allocation requires the ORIGINAL training topology')
    else:
        raise ValueError('automatic profiles support full and after-train stages')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    env = resolve(json.loads(args.profile.read_text()), os.environ)
    print(json.dumps({'nodes': int(env['MARIN1_NNODES']), 'gpus_per_node': int(env['MARIN1_GPU_COUNT']),
                      'evaluation_gpus': int(env['MARIN1_EVAL_GPU_COUNT']), 'run_id': env['MARIN1_RUN_ID'],
                      'training_topology': env['MARIN1_TRAIN_TOPOLOGY']}, ensure_ascii=False), flush=True)
    if not args.dry_run:
        root = Path(__file__).resolve().parents[1]
        os.execvpe('bash', ['bash', str(root / 'start.sh')], env)


if __name__ == '__main__':
    main()
