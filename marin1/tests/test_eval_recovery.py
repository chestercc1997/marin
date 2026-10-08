"""Resume the real Paloma CLI after a subsequent downstream failure."""
import importlib.util
import json
import sys

import numpy as np
import pytest

from marin1 import eval_paloma
from marin1.model import MarinCausalLM
from test_evaluation import Tokenizer
from test_model import tiny_config


@pytest.fixture
def paloma_cli(tmp_path, monkeypatch):
    from types import SimpleNamespace
    tok = Tokenizer()
    monkeypatch.setattr(Tokenizer, '__len__', lambda self: 32, raising=False)
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tok)))
    tokenizer_path = tmp_path / 'tokenizer'
    tokenizer_path.mkdir()
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        (tokenizer_path / name).write_text('{}')
    monkeypatch.setattr(eval_paloma, 'tokenize_paloma', lambda *a: np.arange(19, dtype=np.uint32))
    model = MarinCausalLM(tiny_config('baseline')).eval()
    metadata = {'checkpoint': str(tmp_path / 'checkpoint.pt'), 'checkpoint_sha256': 'test',
                'partial_checkpoint': False, 'step': 23040}
    monkeypatch.setattr(eval_paloma, 'load_model', lambda *a, **kw: (model, metadata))
    output = tmp_path / 'paloma.json'
    argv = ['paloma', '--checkpoint', str(tmp_path / 'checkpoint.pt'), '--output', str(output),
            '--device', 'cpu', '--precision', 'fp32', '--tokenizer', str(tokenizer_path)]
    monkeypatch.setattr(sys, 'argv', argv)
    return output, argv


def test_completed_paloma_is_reused_after_downstream_failure(paloma_cli, monkeypatch):
    output, _ = paloma_cli
    assert eval_paloma.main() == 0
    original = output.read_bytes()
    monkeypatch.setattr(eval_paloma, 'evaluate_tokens', lambda *a, **kw: pytest.fail('reran completed C4'))
    assert eval_paloma.main() == 0
    assert output.read_bytes() == original


def test_paloma_resume_rejects_changed_protocol(paloma_cli):
    _, argv = paloma_cli
    assert eval_paloma.main() == 0
    argv.extend(['--limit', '1'])
    with pytest.raises(ValueError, match='contract'):
        eval_paloma.main()


def test_paloma_resume_rejects_invalid_result(paloma_cli):
    output, _ = paloma_cli
    assert eval_paloma.main() == 0
    report = json.loads(output.read_text())
    report['paloma_c4_en_loss'] = float('nan')
    output.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='invalid'):
        eval_paloma.main()
