"""Synthetic CPU/Gloo probe invoked by test_baseline1x_monitor, never formal evaluation."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from marin1.milestones import MilestoneMonitor, preserved_evaluation
from marin1.eval_paloma import evaluate_tokens
from marin1.model import MarinCausalLM
from test_model import tiny_config


dist.init_process_group('gloo')
try:
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    plan = root / 'plan.json'
    torch.manual_seed(11)
    model = MarinCausalLM(tiny_config('baseline')).train()
    args = SimpleNamespace(model_size='130m', variant='baseline', precision='fp32')
    monitor = MilestoneMonitor(plan, root, args, {'test_scope': 'synthetic CPU only'})
    # Three blocks over two ranks exercise unequal counts and weighted averaging.
    monitor.tokens = np.array([1,2,0,3,4,0,5,6, 2,5,1,2,0,4,6,7, 3,4,5,6,7,8,9,10], dtype=np.uint32)
    monitor.tokenizer = SimpleNamespace(eos_token_id=0)
    with preserved_evaluation(model):
        expected = evaluate_tokens(model, monitor.tokens, eos_token_id=0, precision='fp32')
        monitor.c4(1001, model, {'scope':'synthetic CPU test'}, root)
    assert model.training
    dist.barrier()
    result = json.loads((root / 'paloma/report.json').read_text())
    assert result['scored_tokens'] == expected['scored_tokens'] == 21
    assert abs(result['paloma_c4_en_loss'] - expected['paloma_c4_en_loss']) < 1e-6
    assert not (root / 'PIPELINE_SUCCESS.json').exists()
finally:
    dist.destroy_process_group()
