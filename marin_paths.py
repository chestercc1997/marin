"""Repository-relative defaults shared by training and analysis entrypoints."""
from functools import lru_cache
import json
import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get('MARIN_ROOT', Path(__file__).resolve().parent)).expanduser().resolve()


def repo_path(path='.'):
    value = Path(path).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def checkpoint_path(path='.'):
    return repo_path(os.environ.get('MARIN_CHECKPOINT_ROOT', 'checkpoints')) / path


def supplementary_path(path='.'):
    return repo_path(os.environ.get('MARIN_SUPPLEMENTARY_ROOT',
                                   'provenance/scaling_inputs/vertikv-supplementary')) / path


def environment_path(path='.'):
    return repo_path(os.environ.get('MARIN_ENV', 'envs/marin-v100-jax052')) / path


def cluster_value(alias, field='private_ip'):
    config = repo_path(os.environ.get('MARIN_CLUSTER_CONFIG', 'training/configs/V100_32GPU_CLUSTER.json'))
    nodes = json.loads(config.read_text())['nodes']
    return next(node[field] for node in nodes if node['alias'] == alias)


def levanter_source(path='.'):
    return repo_path('provenance/scaling_inputs/levanter') / path


@lru_cache(maxsize=1)
def _archived_paths():
    manifest = repo_path('provenance/releases/20260911/publication_manifest.json')
    records = json.loads(manifest.read_text())['files']
    return {item['source']: repo_path(name) for name, item in records.items()}


def artifact_path(value):
    """Resolve repository-relative artifacts or an original recorded input ID.

    Historical IDs are looked up in the release manifest, never read from the
    original machine even if such a path happens to exist on this machine.
    """
    value = str(value)
    if value in _archived_paths():
        return _archived_paths()[value]
    return repo_path(value)


def artifact_id(path):
    """Store portable paths in newly generated manifests."""
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix()


def resolve_cluster_paths(manifest):
    """Expand a deployment config's relative paths without changing its file."""
    manifest = json.loads(json.dumps(manifest))
    storage = manifest.get('storage', {})
    for key in ('marin_root', 'tokenized_root', 'tokenized_manifest',
                'tokenized_replica_status', 'checkpoint_root'):
        if key in storage:
            value = str(storage[key])
            if key == 'checkpoint_root' and value.startswith('checkpoints/'):
                storage[key] = str(checkpoint_path(value.removeprefix('checkpoints/')))
            else:
                storage[key] = str(repo_path(value))
    environment = manifest.get('environment', {})
    if 'runtime_tree_manifest' in environment:
        environment['runtime_tree_manifest'] = str(repo_path(environment['runtime_tree_manifest']))
    return manifest
