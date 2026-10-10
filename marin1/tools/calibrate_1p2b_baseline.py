#!/usr/bin/env python3
"""Compare local completed updates with the official 1.2B AdamW 1x history.

Recipe/LR failures return 2. Loss differences are descriptive, never an
automatic quality acceptance threshold. Reads run files without changing them.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / 'configs/reference/1p2b_1x_calibration/official_1p2b_1x_history.csv'
DEFAULT_RECIPE = ROOT / 'configs/official_1x.json'
MILESTONES = (1, 100, 500, 1000, 1001, 2000, 2001, 5000, 10000, 23040)


def read_reference(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {int(r['global_step']) + 1: r for r in rows if r['train/loss']}
    if sorted(result) != list(range(1, 23041)):
        raise ValueError('official reference does not contain all 23040 training updates')
    return result


def read_metrics(path):
    result, duplicates = {}, 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if 'step' not in row or 'loss' not in row:
            continue
        step = int(row['step'])
        duplicates += step in result
        result[step] = row  # A resumed run may log the same step again.
    return result, duplicates


def mean100(rows, step, key):
    values = [float(rows[i][key]) for i in range(step - 99, step + 1) if i in rows]
    return statistics.mean(values) if len(values) == 100 else ''


def configuration_errors(contract, recipe, variant='baseline'):
    errors = []
    selected = json.loads(recipe.read_text())
    canonical = json.loads(DEFAULT_RECIPE.read_text())
    for section in ('shared', 'training_protocol'):
        if selected.get(section) != canonical[section]:
            errors.append(f'recipe.{section} differs from the pinned official aligned 1x recipe')
    if selected.get('models', {}).get('1.2b') != canonical['models']['1.2b']:
        errors.append('recipe.models.1.2b differs from the pinned official aligned 1x recipe')
    if variant=='vertikv':
        gates=json.loads((ROOT/'configs/vertikv_1x.json').read_text())['vertikv']
        if selected.get('vertikv') != gates:
            errors.append('recipe.vertikv differs from the pinned VertiKV gate configuration')
    expected = dict(model_size='1.2b', variant=variant, mode='full', total_steps=23040,
                    full_schedule_steps=23040, global_batch_size=256, warmup_steps=2000,
                    max_grad_norm=2, precision='bf16')
    for key, value in expected.items():
        if contract.get(key) != value:
            errors.append(f'{key}: got {contract.get(key)!r}, expected {value!r}')
    identity = contract.get('identity', {})
    for key, value in dict(seed=0, training_protocol='levanter_aligned_v1').items():
        if identity.get(key) != value:
            errors.append(f'identity.{key}: got {identity.get(key)!r}, expected {value!r}')
    digest = hashlib.sha256(recipe.read_bytes()).hexdigest()
    if identity.get('recipe_sha256') != digest:
        errors.append('recorded recipe_sha256 differs from the selected recipe file')
    world = contract.get('world_size', 0)
    micro = contract.get('micro_batch_size', 0)
    accumulation = contract.get('gradient_accumulation_steps', 0)
    if world * micro * accumulation != 256:
        errors.append('world_size * micro_batch_size * gradient_accumulation_steps must equal 256')
    return errors


def compare(contract, local, official, recipe, variant='baseline'):
    errors = configuration_errors(contract, recipe, variant)
    lr_errors, rows = [], []
    for step in sorted(set(local) & set(official)):
        a, b = local[step], official[step]
        lr = float(a['learning_rate'])
        reference_lr = float(b['optim/learning_rate'])
        if not math.isfinite(float(a['loss'])):
            errors.append(f'non-finite training loss at completed update {step}')
        if not math.isclose(lr, reference_lr, rel_tol=2e-5, abs_tol=5e-10):
            lr_errors.append(step)
        local_mean, official_mean = mean100(local, step, 'loss'), mean100(official, step, 'train/loss')
        rows.append(dict(completed_updates=step, official_global_step=step-1,
                         official_train_loss=float(b['train/loss']), local_train_loss=float(a['loss']),
                         local_grad_norm=a.get('grad_norm', ''),
                         official_lr=reference_lr, local_lr=lr,
                         official_mean100=official_mean, local_mean100=local_mean,
                         mean100_delta=local_mean-official_mean if local_mean != '' else '',
                         official_c4_loss=b['eval/paloma/c4_en/loss']))
    return errors, lr_errors, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='directory containing RUN_CONTRACT.json and metrics.jsonl')
    parser.add_argument('--output', type=Path, required=True, help='a separate audit output directory')
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--recipe', type=Path, default=DEFAULT_RECIPE)
    parser.add_argument('--variant', choices=('baseline','vertikv'), default='baseline')
    args = parser.parse_args()
    contract = json.loads((args.run_dir/'RUN_CONTRACT.json').read_text())
    local, duplicates = read_metrics(args.run_dir/'metrics.jsonl')
    errors, lr_errors, rows = compare(contract, local, read_reference(args.reference), args.recipe, args.variant)
    if not rows:
        errors.append('no overlapping training updates')
    args.output.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.output/'comparison.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(state='CONFIGURATION_OR_LR_MISMATCH' if errors or lr_errors else 'CONFIGURATION_AND_LR_CHECKS_PASSED',
                  quality_status='REVIEW_REQUIRED_NO_VALIDATED_LOSS_THRESHOLD',
                  run_id=contract.get('identity', {}).get('run_id'),
                  variant=args.variant, reference_variant='baseline',
                  configuration_errors=errors, lr_mismatch_count=len(lr_errors),
                  first_lr_mismatch_steps=lr_errors[:20], duplicate_steps=duplicates,
                  latest_completed_update=max(local, default=0), compared_updates=len(rows),
                  milestones=[r for r in rows if r['completed_updates'] in MILESTONES],
                  latest_comparison=rows[-1] if rows else None,
                  highest_local_loss_after_1000_updates=max(
                      (r for r in rows if r['completed_updates'] > 1000),
                      key=lambda r: r['local_train_loss'], default=None),
                  limitations=['official and local training data pools and RNG differ',
                               '100-update means describe one trajectory, not statistical confidence bounds',
                               'this checks recorded recipe/LR metadata, not actual live GPU weight tensors',
                               'validation checkpoints must be evaluated separately with the fixed C4 protocol'])
    (args.output/'REPORT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(state=report['state'], quality_status=report['quality_status'],
                         configuration_errors=errors, lr_mismatch_count=len(lr_errors),
                         latest_comparison=report['latest_comparison']), ensure_ascii=False, indent=2))
    return 2 if errors or lr_errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
