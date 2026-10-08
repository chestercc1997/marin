"""Collective validation and topology-scoped staged training contracts."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import socket
import uuid
from pathlib import Path

import torch
import torch.distributed as dist


def initialize():
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', str(world)))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    cpu_test = os.environ.get('MARIN1_TEST_CPU') == '1'
    if cpu_test:
        device, backend = torch.device('cpu'), 'gloo'
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count() != local_world:
            raise RuntimeError('each node must expose the requested number of CUDA GPUs')
        torch.cuda.set_device(local_rank)
        device, backend = torch.device('cuda', local_rank), 'nccl'
    if world > 1:
        dist.init_process_group(backend=backend, init_method='env://',
                                timeout=dt.timedelta(seconds=int(os.environ.get('MARIN1_TIMEOUT_SECONDS', '300'))))
    return rank, world, local_rank, device


def gather(value):
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def checked(label, function):
    """Propagate local validation errors to every rank before the next collective."""
    value, error = None, None
    try:
        value = function()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    errors = gather(error)
    if any(errors):
        raise RuntimeError(f'{label} failed by rank: {errors}')
    return value


def barrier():
    if dist.is_initialized():
        dist.barrier()


def identity(args, config, world, device):
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', str(world)))
    if world % local_world:
        raise ValueError('world size is not divisible by local world size')
    root = Path(__file__).resolve().parents[1]
    return {
        'run_id': args.run_id, 'nnodes': world // local_world, 'gpus_per_node': local_world,
        'world_size': world, 'variant': args.variant, 'model_size': args.model_size,
        'seed': config.seed, 'precision': args.precision, 'micro_batch_size': args.micro_batch_size,
        'global_batch_size': config.global_batch_size,
        'activation_checkpointing': config.model.activation_checkpointing,
        'data_manifest': str(args.data_manifest.resolve()),
        'data_sha256': hashlib.sha256(args.data_manifest.read_bytes()).hexdigest(),
        'recipe_sha256': hashlib.sha256(args.contract.read_bytes()).hexdigest(),
        'code_manifest_sha256': hashlib.sha256((root / 'MANIFEST.sha256').read_bytes()).hexdigest(),
        'backend': 'nccl' if device.type == 'cuda' else 'gloo_cpu_test',
    }


def validate_gate(path, expected, step=None):
    record = json.loads(path.read_text())
    if record.get('identity') != expected:
        raise ValueError(f'gate configuration differs from current experiment: {path}')
    if step is not None:
        if record.get('step') != step or record.get('state') != 'TRAINING_RETURNED_SUCCESS':
            raise ValueError(f'invalid training gate: {path}')
    elif record.get('state') != ('READY' if expected['backend'] == 'nccl' else 'CPU_TEST_ONLY'):
        raise ValueError(f'invalid preflight gate: {path}')


def preflight(args, config, dataset, run_base, ident, rank, world, local_rank, device, atomic_json):
    local_world = ident['gpus_per_node']
    sample = checked('data sample', lambda: dataset.sample(0))
    def validate_sample():
        if sample.shape != (config.model.sequence_length,) or sample.dtype != torch.int64:
            raise ValueError('unexpected token sample shape or dtype')
        if sample.min().item() < 0 or sample.max().item() >= config.model.vocab_size:
            raise ValueError('sampled tokens are outside the model vocabulary')
    checked('sample range', validate_sample)
    def validate_model():
        from .model import MarinCausalLM, count_parameters
        with torch.device('meta'):
            model = MarinCausalLM(config.model)
        return count_parameters(model)
    parameters = checked('model topology', validate_model)
    report = {'rank': rank, 'local_rank': local_rank, 'node_rank': rank // local_world,
              'host': socket.gethostname(), 'identity': ident, 'parameters': parameters,
              'sample_sha256': hashlib.sha256(sample.numpy().tobytes()).hexdigest(),
              'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}
    reports = gather(report)
    if any(r['identity'] != ident or r['sample_sha256'] != report['sample_sha256'] for r in reports):
        raise ValueError('nodes have inconsistent config, code, or sampled training data')
    if [r['rank'] for r in reports] != list(range(world)):
        raise ValueError('global rank assignment is invalid')
    hosts_by_node = [{r['host'] for r in reports if r['node_rank'] == node} for node in range(ident['nnodes'])]
    if any(len(hosts) != 1 for hosts in hosts_by_node):
        raise ValueError('ranks assigned to the same node disagree on hostname')
    if device.type == 'cuda' and len(set(r['host'] for r in reports)) != ident['nnodes']:
        raise ValueError('requested GPU nodes do not have distinct hostnames')
    probe = torch.tensor([rank + 1.0], device=device)
    if dist.is_initialized():
        dist.all_reduce(probe)
    if probe.item() != world * (world + 1) / 2:
        raise ValueError('all-reduce validation failed')
    # Broadcast a fresh nonce, then require every rank to read rank 0's write.
    nonces = gather(uuid.uuid4().hex if rank == 0 else None)
    nonce = nonces[0]
    probe_file = run_base / '.preflight' / f'{nonce}.json'
    checked('shared storage write', lambda: atomic_json(probe_file, {'nonce': nonce}) if rank == 0 else None)
    barrier()
    def read_probe():
        if json.loads(probe_file.read_text()) != {'nonce': nonce}:
            raise ValueError('shared output visibility check failed')
    checked('shared storage read', read_probe)
    checked('shared storage cleanup', lambda: probe_file.unlink() if rank == 0 else None)
    marker = run_base / args.variant / 'preflight' / args.model_size / 'READY.json'
    checked('preflight marker', lambda: atomic_json(marker, {
        'state': 'READY' if device.type == 'cuda' else 'CPU_TEST_ONLY', 'identity': ident,
        'all_reduce_sum': probe.item(), 'shared_output_verified': True, 'ranks': reports,
    }) if rank == 0 else None)
    barrier()
    checked('preflight marker visibility', lambda: validate_gate(marker, ident))
    if rank == 0:
        print(json.dumps({'preflight': str(marker), 'world_size': world, 'nnodes': ident['nnodes']}), flush=True)
