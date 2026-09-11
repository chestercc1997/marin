#!/usr/bin/env python3
"""CPU-only evidence follow-up: archived trajectories and baseline provenance.

Intermediate checkpoints retain their original full-run LR schedules. Their
cross-sectional slopes are diagnostics, NOT newly trained shorter-budget runs.
"""
import csv
import hashlib
import json
import re
from pathlib import Path
from artifact_paths import artifact_id, artifact_path, levanter_source, repo_path, supplementary_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import rebuild_scaling as base

OUT = Path(__file__).resolve().parent
FRACTIONS = (.25, .5, .75, .9, 1.)
METRICS = {'macro': 'eval/validation_macro_ce',
           'c4': 'eval/c4_en-validation/CrossEntropyLoss'}


def interpolate(rows, target, metric):
    """Linear interpolation only, with explicit bracketing archived evals."""
    steps = np.asarray([int(r['step']) for r in rows])
    assert np.all(np.diff(steps) > 0)
    assert steps[0] <= target <= steps[-1], 'Extrapolation is forbidden'
    right = int(np.searchsorted(steps, target))
    left = right if steps[right] == target else right - 1
    weight = 0. if left == right else (target-steps[left])/(steps[right]-steps[left])
    loss = (1-weight)*float(rows[left][metric])+weight*float(rows[right][metric])
    return {'target_step': target, 'left_step': int(steps[left]),
            'right_step': int(steps[right]), 'right_weight': float(weight),
            'loss': float(loss)}


def analyze(audit):
    sources = [Path(__file__), OUT/'audit.json']
    models, points = [], []
    for model in audit['olmo']:
        size = model['size']
        path = base.OLMO/'runs'/size/'derived'/f'{size.lower()}_baseline_history.csv'
        sources += [path, artifact_path(model['config_path'])]
        with path.open() as stream:
            history = list(csv.DictReader(stream))
        rows = [r for r in history if r[METRICS['macro']]]
        last = int(rows[-1]['step'])
        assert last == model['config']['max_duration']
        assert last == max(int(r['step']) for r in history)
        assert int(float(rows[-1]['throughput/total_tokens'])) == int(model['baseline']['training_tokens'])
        domains = [k for k in rows[0] if k.startswith('eval/') and k.endswith('/CrossEntropyLoss')]
        assert len(domains) == 11
        for row in rows:
            np.testing.assert_allclose(np.mean([float(row[k]) for k in domains]),
                                       float(row[METRICS['macro']]), atol=1e-12)
        samples = {}
        for metric, key in METRICS.items():
            samples[metric] = {}
            for fraction in FRACTIONS:
                point = interpolate(rows, fraction*last, key)
                samples[metric][str(fraction)] = point
                points.append({'size': size, 'metric': metric, 'budget_fraction': fraction, **point})
        cfg = model['config']
        models.append({'size': size, 'history_path': artifact_id(path), 'eval_count': len(rows),
                       'final_step': last, 'completed_fraction': last/cfg['max_duration'],
                       'configured_final_lr': cfg['optimizer']['learning_rate']*cfg['scheduler']['alpha_f'],
                       'runtime_lr_observed': False,
                       'samples': samples,
                       'observed_evals': [{'step': int(r['step']), 'fraction': int(r['step'])/last,
                                           **{k: float(r[v]) for k,v in METRICS.items()}} for r in rows],
                       'macro_last_quarter_drop': samples['macro']['0.75']['loss']-samples['macro']['1.0']['loss'],
                       'macro_last_tenth_drop': samples['macro']['0.9']['loss']-samples['macro']['1.0']['loss']})
    fits = {}
    for metric in METRICS:
        fits[metric] = {}
        for axis in ('paper', 'full'):
            x = [float(m['baseline']['compute_6nd_pflop_days']) if axis == 'paper' else m['full_C'] for m in audit['olmo']]
            fits[metric][axis] = {str(f): base.fit(np.asarray(x)*f, [m['samples'][metric][str(f)]['loss'] for m in models]) for f in FRACTIONS}
    marin = []
    for size, suffix in ((130, ''), (300, '_4gpu_resume'), (520, '_4gpu_resume')):
        name = f'official_1x_adamw_subset_v1_{size}m{suffix}.log'
        logpath = base.ROOT/'training/logs'/name
        markerpath = base.ROOT/'training/runs/official_1x_adamw_subset_v1'/f'{size}m/PIPELINE_STAGE_SUCCESS.json'
        sources += [logpath, markerpath]
        marker = json.loads(markerpath.read_text())
        log = logpath.read_text()
        assert marker['state'] == 'EXECUTOR_RETURNED_SUCCESS'
        assert marker['model_evaluation_run'] is False
        assert marker['token_budget'] == marker['total_steps']*marker['global_batch_sequences']*4096
        contract = next(m for m in audit['marin'] if m['size'] == size)
        assert contract['tokens'] == marker['token_budget']
        assert marker['completed_at_utc'] in log
        losses = re.findall(r'wandb:\s+train/loss\s+(\d+\.\d+)\s*$', log, re.M)
        assert len(losses) == 1
        missing_validation = [s for s in log.splitlines() if 'No source for' in s and 'validation split' in s]
        assert missing_validation
        marin.append({'size': size, 'log_path': artifact_id(logpath), 'completion_marker': artifact_id(markerpath),
                      'completion': marker, 'wandb_final_train_loss_not_eval': float(losses[0]),
                      'missing_validation_warnings': len(missing_validation),
                      'paloma_endpoint_recovered_from_these_logs': False})
    source_figure = base.AN/'906778B2-D516-42CD-BF2E-F99FF2D1A73C.png'
    sources += [source_figure, base.AN/'vertikv_130m_incremental/README.md',
                base.AN/'vertikv_130m_incremental/data/baseline_loss_scaling.json']
    wrapper = OUT/'public_sources/lm_engine_model_wrapper_a5c65ed.py'
    sources.append(wrapper)
    text = wrapper.read_text()
    assert 'for param in model.parameters():' in text and 'num_parameters += param.numel()' in text
    result = {'scope': 'Read-only archived-evidence analysis; no new training/eval. Interpolated intermediate checkpoints are not compute-optimal endpoints.',
              'fractions': FRACTIONS, 'olmo_models': models, 'trajectory_fits': fits,
              'marin_training_provenance': marin,
              'original_loss_figure': artifact_id(source_figure),
              'original_figure_visual_check': 'Legend says Our reconstruction. Point losses are not printed; final-checkpoint differences are printed. Does not resolve raw-eval vs fitted-curve provenance.',
              'lm_engine_counting_check': {'commit': 'a5c65ed15e67f6ab5471744d16ccc97e2d481acf',
                  'source': artifact_id(wrapper),
                  'url': 'https://github.com/open-lm-engine/lm-engine/blob/a5c65ed15e67f6ab5471744d16ccc97e2d481acf/lm_engine/training/model_wrapper/base.py',
                  'finding': 'Fallback total-parameter counting sums model.parameters().numel(), with no explicit output-head exclusion in that loop; cached metadata path also exists.',
                  'limit': 'Current pinned public implementation, NOT an identified Dynamic Conv paper training commit/config. Does not resolve Table 8 vs untied-embedding discrepancy.'}}
    return result, points, sources


def plot(result):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    for model in result['olmo_models']:
        final = model['samples']['macro']['1.0']['loss']
        rows = model['observed_evals']
        left.plot([r['fraction'] for r in rows], [100*(r['macro']/final-1) for r in rows],
                  marker='o', ms=4, label=model['size'])
    left.set(xlim=(.48,1.01), ylim=(-.2,11), xlabel='Fraction of each original training budget',
             ylabel='Macro CE above own final checkpoint (%)', title='Observed late-training validation points')
    left.legend(); left.grid(alpha=.2)
    for metric, label in (('macro', '11-domain macro CE'), ('c4', 'C4-en CE')):
        fits = result['trajectory_fits'][metric]['paper']
        right.plot(FRACTIONS, [fits[str(f)]['alpha'] for f in FRACTIONS], marker='o', label=label)
    right.axhline(.054, color='#555', ls=':', label='Reference 0.054 (not a requirement)')
    right.set(xlabel='Fraction of each original training budget', ylabel=r'Diagnostic exponent $\alpha$',
              title='Cross-scale slopes: original paper compute axis')
    right.legend(fontsize=8); right.grid(alpha=.2)
    fig.text(.5,.015,'Left: archived evals. Right: linearly interpolated CE where needed; original full-run schedules, not new short-budget runs.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'11_olmo_training_trajectory.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    result, points, sources = analyze(json.loads((OUT/'audit.json').read_text()))
    (OUT/'training_trajectory_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'olmo_fraction_aligned_validation.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(points[0])); writer.writeheader(); writer.writerows(points)
    (OUT/'training_trajectory_sources.json').write_text(json.dumps({artifact_id(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    plot(result)
    print('Training trajectory and Marin baseline provenance audit complete (CPU only).')


if __name__ == '__main__':
    main()
