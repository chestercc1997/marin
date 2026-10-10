"""Collective, in-memory checkpoint evaluation without changing training RNG or LR."""
from contextlib import contextmanager
import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from . import distributed as runtime

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def preserved_evaluation(model=None):
    training = model.training if model is not None else None
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
             torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        if model is not None:
            model.eval()
        yield
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state_all(state[3])
        if model is not None:
            model.train(training)


def validate_finite_update(loss, norm, completed):
    finite = torch.tensor(int(bool(torch.isfinite(loss) & torch.isfinite(norm))), device=loss.device)
    if dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError(f'non-finite loss or gradient norm before optimizer update {completed}')


class MilestoneMonitor:
    def __init__(self, plan_path, run_root, train_args, identity):
        self.plan = json.loads(Path(plan_path).read_text())
        if self.plan['quality_threshold'] is not None:
            raise ValueError('no validated automatic quality threshold is available')
        self.run_root, self.train_args, self.identity = run_root, train_args, identity
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.reference = ROOT / 'configs/reference/1p2b_1x_calibration'
        self.protocol = json.loads((ROOT / 'configs/evaluation.json').read_text())
        self.tokens = self.tokenizer = self.harness = self.task_manager = None
        self.source = None

    def requires_checkpoint(self, step):
        return step in self.plan['c4_updates'] or step in self.plan['core13_updates']

    def prepare(self):
        from transformers import AutoTokenizer
        from .eval_paloma import tokenize_paloma
        from .evaluate import install_datasets_compat, verify_harness
        from lm_eval.tasks import TaskManager
        source = json.loads((ROOT / 'evaluation/PALOMA_SOURCE.json').read_text())
        self.source = source
        self.tokenizer = AutoTokenizer.from_pretrained(Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')), local_files_only=True)
        self.tokens = tokenize_paloma(Path(os.environ.get('MARIN1_PALOMA_ROOT', ROOT / 'evaluation/paloma_c4_en')), self.tokenizer, source)
        install_datasets_compat(Path(os.environ['MARIN1_EVAL_DATA_ROOT']))
        self.harness = verify_harness()
        self.task_manager = TaskManager()
        boolq = self.task_manager.load_task_or_group(['boolq'])['boolq']
        if any(boolq.doc_to_target(doc) not in (0, 1) for doc in boolq.eval_docs):
            raise ValueError('BoolQ schema must be correct before starting training')

    def checkpoint_metadata(self, step, model):
        from .eval_model import sha256
        checkpoint = self.run_root / f'checkpoints/step-{step}/checkpoint.pt'
        digest = runtime.checked('milestone checkpoint checksum', lambda: sha256(checkpoint) if self.rank == 0 else None)
        digest = runtime.gather(digest)[0]
        return dict(checkpoint=str(checkpoint), checkpoint_sha256=digest, step=step,
                    model_size=self.train_args.model_size, variant=self.train_args.variant,
                    model_config=dataclasses.asdict(dataclasses.replace(model.config, activation_checkpointing=False)),
                    training_identity=self.identity, partial_checkpoint=True)

    def c4(self, step, model, metadata, output):
        from .eval_paloma import evaluate_tokens
        from .train import atomic_json
        blocks = len(self.tokens) // model.config.sequence_length
        lo, hi = blocks * self.rank // self.world, blocks * (self.rank + 1) // self.world
        def local_score():
            if lo == hi:
                return (0., 0)
            part = self.tokens[lo * model.config.sequence_length:hi * model.config.sequence_length]
            result = evaluate_tokens(model, part, eos_token_id=self.tokenizer.eos_token_id,
                                     precision=self.train_args.precision, batch_size=1)
            return result['paloma_c4_en_loss'] * result['scored_tokens'], result['scored_tokens']
        loss_sum, count = runtime.checked('milestone full C4 scoring', local_score)
        totals = torch.tensor([loss_sum, count], dtype=torch.float64, device=next(model.parameters()).device)
        if dist.is_initialized():
            dist.all_reduce(totals)
        value = (totals[0] / totals[1]).item()
        if not math.isfinite(value) or int(totals[1]) != blocks * (model.config.sequence_length - 1):
            raise ValueError('invalid full validation scored-token count or loss')
        reference = list(csv.DictReader((self.reference / 'official_1p2b_1x_history.csv').open()))
        official = next(r for r in reference if r['global_step'] == str(step - 1))['eval/paloma/c4_en/loss']
        if not official:
            raise ValueError(f'no official validation reference at completed update {step}')
        report = dict(state='PARTIAL_CHECKPOINT_FULL_C4_EVALUATED', model=metadata, limit=None,
                      paloma_c4_en_loss=value, perplexity=math.exp(value),
                      sequence_count=blocks, scored_tokens=int(totals[1]), sequence_length=model.config.sequence_length,
                      token_stream_sha256=hashlib.sha256(self.tokens.tobytes()).hexdigest(),
                      official_global_step=step-1, official_c4_loss=float(official), delta=value-float(official),
                      quality_status='REVIEW_REQUIRED_NO_VALIDATED_LOSS_THRESHOLD',
                      protocol='full C4; EOS segments; final target masked; weighted sum over all ranks',
                      precision=self.train_args.precision)
        if self.source is not None:
            from .eval_model import sha256
            report.update(raw_files=self.source['raw_files'], dataset_commit=self.source['resolved_commit'],
                          tokenizer_sha256=sha256(Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')) / 'tokenizer.json'),
                          tokenizer_config_sha256=sha256(Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')) / 'tokenizer_config.json'))
        runtime.checked('milestone C4 report', lambda: atomic_json(output / 'paloma/report.json', report) if self.rank == 0 else None)
        if self.rank == 0:
            print(json.dumps(dict(event='EARLY_C4_COMPARISON', completed_updates=step,
                local_loss=value, official_loss=float(official), delta=value-float(official))), flush=True)

    def core13(self, step, model, metadata, output):
        from .evaluate import run_suite, finalize_suite
        from .train import atomic_json
        args = SimpleNamespace(output=output, batch_size=1, precision=self.train_args.precision,
                               tokenizer=Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')), limit=None,
                               data_root=Path(os.environ['MARIN1_EVAL_DATA_ROOT']))
        def local_tasks():
            for i, task in enumerate(self.protocol['suites']['core13']['tasks']):
                if i % self.world == self.rank:
                    run_suite(args, model, self.tokenizer, metadata, self.protocol, 'core13',
                              self.harness, self.task_manager,
                              task_filter=f"{task['task']}_{task['shots']}shot", finalize=False)
        runtime.checked('milestone full core13 tasks', local_tasks)
        def finalize():
            report = finalize_suite(args, metadata, self.protocol, 'core13')
            refs = {(r['task'], int(r['shots']), r['primary_metric']): float(r['official_score'])
                    for r in csv.DictReader((self.reference / 'official_downstream_checkpoints.csv').open())
                    if int(r['completed_updates']) == step}
            rows = [dict(task=r['task'], shots=r['shots'], metric=r['metric'], local_score=r['score'],
                         official_score=refs[(r['task'], r['shots'], r['metric'])],
                         delta_percentage_points=(r['score']-refs[(r['task'], r['shots'], r['metric'])])*100)
                    for r in report['metrics']]
            if len(rows) != 13:
                raise ValueError('full core13 requires 13 valid settings including correctly mapped BoolQ')
            atomic_json(output / 'core13/official_comparison.json', dict(
                state='PARTIAL_CHECKPOINT_FULL_CORE13_EVALUATED', completed_updates=step,
                official_global_step=step-1, metrics=rows, model=metadata,
                official_primary_mean=sum(r['official_score'] for r in rows)/len(rows),
                local_primary_mean=report['aggregate']['value'],
                quality_status='REVIEW_REQUIRED_EXACT_HISTORICAL_DATASET_AND_PROMPT_HASHES_UNVERIFIED'))
            print(json.dumps(dict(event='EARLY_CORE13_COMPARISON', completed_updates=step,
                official_primary_mean=sum(r['official_score'] for r in rows)/len(rows),
                local_primary_mean=report['aggregate']['value'], metrics=rows)), flush=True)
        runtime.checked('milestone core13 finalize', lambda: finalize() if self.rank == 0 else None)

    def after_update(self, step, wrapped_model):
        from .train import atomic_json
        output = self.run_root / f'diagnostics/update-{step}'
        if step in self.plan['curve_updates']:
            def curve():
                subprocess.run([sys.executable, str(ROOT / 'tools/calibrate_1p2b_baseline.py'),
                                '--run-dir', str(self.run_root), '--output', str(output / 'curve'),
                                '--recipe', str(self.train_args.contract),
                                '--variant', self.train_args.variant], check=True)
            runtime.checked('milestone recipe and LR calibration', lambda: curve() if self.rank == 0 else None)
        if not self.requires_checkpoint(step):
            return
        model = wrapped_model.module if hasattr(wrapped_model, 'module') else wrapped_model
        metadata = self.checkpoint_metadata(step, model)
        with preserved_evaluation(model):
            if step in self.plan['c4_updates']:
                self.c4(step, model, metadata, output)
            if step in self.plan['core13_updates']:
                self.core13(step, model, metadata, output)
        runtime.checked('milestone diagnostic completion', lambda: atomic_json(output / 'DIAGNOSTIC_SUCCESS.json', dict(
            state='PARTIAL_CHECKPOINT_EVALUATION_COMPLETED_REVIEW_REQUIRED', model=metadata,
            completed_updates=step, c4=step in self.plan['c4_updates'], core13=step in self.plan['core13_updates'],
            quality_threshold=None, formal_pipeline_success=False)) if self.rank == 0 else None)
