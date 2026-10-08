"""Split pinned MMLU into 57 subjects and pool accuracy by example count."""
import json
from pathlib import Path

from .eval_model import ROOT, sha256
from .train import atomic_json


def subjects():
    counts = json.loads((ROOT / 'configs/eval_expected_counts.json').read_text())
    result = {name: count for name, count in counts.items() if name.startswith('mmlu_')}
    if len(result) != 57 or sum(result.values()) != 14042:
        raise ValueError('pinned MMLU must have 57 subjects and 14042 examples')
    return result


def merge_mmlu(args, metadata, suite, spec):
    if spec['shots'] != 5 or spec['primary_metric'] != 'acc':
        raise ValueError('MMLU shard pooling requires the pinned 5-shot accuracy protocol')
    directory = args.output / suite / 'mmlu_5shot'
    contract = json.loads((args.output / suite / 'EVAL_CONTRACT.json').read_text())
    if contract['model'] != metadata:
        raise ValueError('MMLU checkpoint differs from the suite contract')
    scores, configs, counts, shard_hashes = {}, {}, {}, {}
    for name, expected in subjects().items():
        shard = directory / 'shards' / name
        saved = json.loads((shard / 'SUCCESS.json').read_text())
        result_path = shard / 'results.json'
        digest = sha256(result_path)
        if digest != saved['result_sha256']:
            raise ValueError(f'MMLU shard checksum changed: {name}')
        row = saved['record']
        if (row['task'], row['shots'], row['metric']) != (name, 5, 'acc'):
            raise ValueError(f'MMLU shard protocol differs: {name}')
        sample_count = row['n_samples'][name]
        if (sample_count['original'] != expected or sample_count['effective'] != expected
                or not 0 <= row['score'] <= 1):
            raise ValueError(f'MMLU shard is incomplete: {name}')
        result = json.loads(result_path.read_text())
        if result['results'][name]['acc,none'] != row['score']:
            raise ValueError(f'MMLU shard score differs from raw result: {name}')
        scores[name] = row['score']
        counts[name] = sample_count
        configs.update(saved['task_configs'])
        shard_hashes[name] = digest
    total = sum(subjects().values())
    score = sum(scores[name] * count for name, count in subjects().items()) / total
    result = {'results': {'mmlu': {'acc,none': score}}, 'n-samples': counts,
              'configs': configs, 'shard_sha256': shard_hashes,
              'aggregation': 'example-count-weighted mean; pinned MMLU weight_by_size=True'}
    atomic_json(directory / 'results.json', result)
    record = {'size': metadata['model_size'].upper(), 'variant': metadata['variant'],
              'task': 'mmlu', 'shots': 5, 'metric': 'acc', 'score': score,
              'n_samples': counts, 'source': str(directory / 'results.json'),
              'sharded_subjects': 57, 'evaluated_examples': total}
    atomic_json(directory / 'SUCCESS.json', {'record': record,
        'result_sha256': sha256(directory / 'results.json'), 'task_configs': configs})
    return record
