import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from marin1 import mmlu_shards
from marin1.eval_queue import make_jobs, claim_state, finish_state
from marin1.train import atomic_json
from marin1.eval_model import sha256


def test_formal_mmlu_has_multiple_claimable_jobs_for_every_gpu():
    root = Path(__file__).resolve().parents[1]
    protocol = json.loads((root / 'configs/evaluation.json').read_text())
    jobs = make_jobs(protocol)
    assert len(jobs) == 90
    assert len({j['id'] for j in jobs}) == 90
    assert sum('subtask' in j for j in jobs) == 57
    state = {'jobs': jobs}
    first = [claim_state(state, worker) for worker in range(16)]
    assert len({j['subtask'] for j in first}) == 16
    assert all(j['state'] == 'RUNNING' for j in first)
    # All GPUs can pick a further MMLU subject after their first one completes.
    for worker, job in enumerate(first):
        finish_state(state, job['id'], worker)
        assert claim_state(state, worker)['subtask']


def make_shards(tmp_path, monkeypatch):
    # Unequal-size subjects detect accidentally taking an unweighted subject mean.
    monkeypatch.setattr(mmlu_shards, 'subjects', lambda: {'mmlu_a': 2, 'mmlu_b': 6})
    suite = tmp_path / 'v100_10'
    metadata = dict(model_size='130m', variant='baseline')
    atomic_json(suite / 'EVAL_CONTRACT.json', {'model': metadata})
    for name, size, score in [('mmlu_a', 2, 1.), ('mmlu_b', 6, 0.)]:
        directory = suite / 'mmlu_5shot/shards' / name
        result = {'results': {name: {'acc,none': score}}}
        atomic_json(directory / 'results.json', result)
        atomic_json(directory / 'SUCCESS.json', {
            'record': {'task': name, 'shots': 5, 'metric': 'acc', 'score': score,
                       'n_samples': {name: {'original': size, 'effective': size}}},
            'result_sha256': sha256(directory / 'results.json'), 'task_configs': {}})
    return SimpleNamespace(output=tmp_path), metadata, dict(shots=5, primary_metric='acc')


def test_merge_matches_harness_weighted_pooling(tmp_path, monkeypatch):
    args, metadata, spec = make_shards(tmp_path, monkeypatch)
    row = mmlu_shards.merge_mmlu(args, metadata, 'v100_10', spec)
    assert row['score'] == .25
    assert row['evaluated_examples'] == 8


@pytest.mark.parametrize('failure', ['missing', 'corrupt', 'limited', 'wrong_shots'])
def test_merge_cannot_certify_incomplete_or_changed_results(tmp_path, monkeypatch, failure):
    args, metadata, spec = make_shards(tmp_path, monkeypatch)
    directory = tmp_path / 'v100_10/mmlu_5shot/shards/mmlu_a'
    if failure == 'missing':
        (directory / 'SUCCESS.json').unlink()
    elif failure == 'corrupt':
        (directory / 'results.json').write_text('{}')
    else:
        path = directory / 'SUCCESS.json'
        data = json.loads(path.read_text())
        if failure == 'limited':
            data['record']['n_samples']['mmlu_a']['effective'] = 1
        else:
            data['record']['shots'] = 0
        path.write_text(json.dumps(data))
    with pytest.raises((FileNotFoundError, ValueError)):
        mmlu_shards.merge_mmlu(args, metadata, 'v100_10', spec)
    assert not (tmp_path / 'v100_10/mmlu_5shot/SUCCESS.json').exists()


def test_four_model_queue_covers_all_models_and_uses_idle_gpu_for_other_models():
    from marin1.four_model_eval import shared_jobs
    root = Path(__file__).resolve().parents[1]
    protocol = json.loads((root / 'configs/evaluation.json').read_text())
    jobs = shared_jobs(protocol, ['130-baseline', '130-vertikv', '300-baseline', '300-vertikv'])
    assert len(jobs) == len({j['id'] for j in jobs}) == 360
    assert sum('subtask' in j for j in jobs) == 228
    assert sum(j['id'].endswith('/paloma') for j in jobs) == 4
    # Affinity avoids repeated checkpoint loading but must never strand a GPU.
    state = {'jobs': [{'id': 'a/one', 'experiment': 'a', 'state': 'PENDING'},
                      {'id': 'b/two', 'experiment': 'b', 'state': 'PENDING'}]}
    assert claim_state(state, 0, 'b')['id'] == 'b/two'
    assert claim_state(state, 1, 'b')['id'] == 'a/one'


def test_pinned_mmlu_names_and_weighting_match_harness_without_remote_data():
    import importlib.util
    if importlib.util.find_spec('lm_eval') is None:
        pytest.skip('requires the pinned evaluation environment')
    from lm_eval.tasks import TaskManager
    from lm_eval.evaluator_utils import aggregate_subtask_metrics
    manager = TaskManager()
    for name in mmlu_shards.subjects():
        assert manager.task_index[name]['type'] == 'task'
    assert aggregate_subtask_metrics([1., 0.], [2, 6], weight_by_size=True) == .25
