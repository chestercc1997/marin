import pytest
datasets = pytest.importorskip('datasets')

from marin1.evaluate import normalize_dataset


def test_boolq_google_schema_matches_superglue_targets_and_fewshot(monkeypatch):
    TaskManager = pytest.importorskip('lm_eval.tasks').TaskManager
    raw = datasets.DatasetDict({split: datasets.Dataset.from_dict({
        'passage': ['Water is wet.', 'Ice is cold.'],
        'question': ['is water wet', 'is ice hot'], 'answer': [True, False],
    }) for split in ('train', 'validation')})
    fixed = normalize_dataset('super_glue', 'boolq', raw)
    monkeypatch.setattr(datasets, 'load_dataset', lambda *a, **k: fixed)
    task = TaskManager().load_task_or_group(['boolq'])['boolq']
    for doc, expected in zip(task.eval_docs, [1, 0]):
        assert task.doc_to_target(doc) == expected
        assert task.doc_to_choice(doc)[expected] in ('yes', 'no')
        assert task.process_results(doc, [(0.0, False), (1.0, False)])["acc"] == float(expected == 1)
    task.set_fewshot_seed(0)
    prompt = task.fewshot_context(task.eval_docs[0], 1)
    assert 'Answer: label' not in prompt
    assert any('Answer: ' + value in prompt for value in ('yes', 'no'))
    assert 'label' not in raw['train'].column_names


def test_boolq_invalid_schema_fails_before_scoring():
    raw = datasets.DatasetDict({'validation': datasets.Dataset.from_dict({'passage': ['x']})})
    with pytest.raises(ValueError, match='BoolQ'):
        normalize_dataset('super_glue', 'boolq', raw)


def test_existing_boolq_labels_and_other_datasets_are_preserved():
    raw = datasets.DatasetDict({'validation': datasets.Dataset.from_dict({'label': [0, 1]})})
    assert normalize_dataset('super_glue', 'boolq', raw) is raw
    assert normalize_dataset('other', None, raw) is raw
