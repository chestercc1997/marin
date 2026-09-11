#!/usr/bin/env python3
"""Build the existing four experiment figures with 130M, 300M and 520M data."""

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path, checkpoint_path
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = repo_path('')
METHOD = checkpoint_path('official_1x_v100_bf16/vertikv_ours')
BASE = ROOT / 'training/analysis/downstream_crosscheck'
OUT = BASE / 'vertikv_520m_incremental'


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    # Once calibrated, keep the historical evaluation audit immutable. Re-running
    # this entrypoint must not silently restore the old compute proxy figure.
    calibration_marker = OUT / 'figures/scaling_figure_artifact_manifest.json'
    if calibration_marker.is_file():
        scaling = ROOT / 'training/analysis/vertikv_scaling_audit'
        subprocess.run([sys.executable, str(scaling / 'rebuild_scaling.py'), '--install'], check=True)
        subprocess.run([sys.executable, str(scaling / 'verify_scaling.py')], check=True)
        print('520M_CALIBRATED_FIGURES_REFRESHED_EXISTING_EVALUATIONS_PRESERVED', flush=True)
        return
    from run_vertikv_downstream_ray import FAMILIES
    from run_vertikv_marin_core_ray import TASKS

    checkpoint = METHOD / '520m/full/step-10240'
    metadata = load(checkpoint / 'metadata.json')
    assert metadata['step'] == 10240 and metadata['is_temporary'] is False
    contract = load(checkpoint.parent / 'RUN_CONTRACT.json')
    assert contract['model'] == '520m' and contract['precision'] == 'bf16'
    assert contract['architecture'] == 'vertikv_ours'
    assert contract['execution_steps'] == 10240
    paper = METHOD / 'eval_paper/520m_step10240'
    core = METHOD / 'eval_marin_core/520m_step10240'
    for directory, tasks in ((paper, FAMILIES), (core, TASKS)):
        for task in tasks:
            assert (directory / task / 'COMPLETE').is_file(), task
            result = load(directory / task / 'results.json')
            assert result, task
        assert load(directory / 'summary.json')['state'] == 'COMPLETE'
    paloma = load(OUT / 'results/vertikv_520m_paloma_c4_en.json')
    assert paloma['state'] == 'COMPLETE' and paloma['max_eval_batches'] is None
    assert math.isfinite(paloma['paloma_c4_en_loss'])

    official = load(ROOT / 'training/recipes/520m_1x_adamw_official_contract.json')
    method = load(ROOT / 'training/recipes/VERTIKV_OURS_MARIN_CONTRACT.json')
    # Derive the proxy from the same contract fields used for the 300M plot.
    model_records = next(v for v in method.values() if isinstance(v, dict) and '520m' in v)
    added = model_records['520m']['added_parameters']
    parameters = official['model']['core_parameters']
    tokens = contract['execution_steps'] * contract['global_batch_sequences'] * official['model']['sequence_length']
    assert tokens == official['model']['token_budget']
    baseline_data = BASE / 'vertikv_300m_incremental/data'
    loss_data = load(baseline_data / 'baseline_loss_scaling.json')
    baseline_compute = next(p['compute_pflop_days'] for p in loss_data['reconstruction_points'] if p['scale_millions'] == 520)
    compute = baseline_compute * (parameters + added) / parameters
    write(OUT / 'results/training_compute_audit.json', {
        'training_tokens': tokens, 'core_parameters': parameters, 'added_parameters': added,
        'baseline_compute_pflop_days': baseline_compute,
        'compute_pflop_days': compute,
        'formula': f'{baseline_compute} * ({parameters} + {added}) / {parameters}',
        'scope_note': 'Same-token parameter proxy used in earlier figures; not measured hardware FLOPs.',
        'run_contract': str(checkpoint.parent / 'RUN_CONTRACT.json'),
    })
    command = [sys.executable, str(BASE / 'vertikv_130m_incremental/build_four_figures.py'),
        '--candidate-scores', str(core / 'task_scores.csv'),
        '--candidate-label', 'VertiKV 520M', '--candidate-scale-millions', '520',
        '--candidate-compute-pflop-days', str(compute),
        '--candidate-paloma-loss', str(paloma['paloma_c4_en_loss']),
        '--baseline-tasks', str(baseline_data / 'baseline_task_values.csv'),
        '--baseline-macros', str(baseline_data / 'baseline_macro_values.csv'),
        '--baseline-loss', str(baseline_data / 'baseline_loss_scaling.json'),
        '--output-dir', str(OUT / 'figures')]
    for scale, step, coordinate in ((130, 5120, 0.047766245069503784), (300, 11520, 0.2273859656651815)):
        prior = load(BASE / f'vertikv_{scale}m_incremental/results/vertikv_{scale}m_paloma_c4_en.json')
        assert prior['state'] == 'COMPLETE'
        command.extend(['--additional-candidate-scores', str(METHOD / f'eval_marin_core/{scale}m_step{step}/task_scores.csv'),
            '--additional-candidate-label', f'VertiKV {scale}M',
            '--additional-candidate-scale-millions', str(scale),
            '--additional-candidate-compute-pflop-days', str(coordinate),
            '--additional-candidate-paloma-loss', str(prior['paloma_c4_en_loss'])])
    subprocess.run(command, check=True)
    stems = ('01_official_task_scores_plus_candidate', '02_score_minus_official_plus_candidate',
             '03_loss_scaling_plus_candidate', '04_downstream_crosscheck_plus_candidate')
    artifacts = [OUT / 'figures' / f'{stem}.{ext}' for stem in stems for ext in ('png', 'pdf')]
    artifacts += [OUT / 'figures/candidate_incremental_values.csv', OUT / 'figures/run_metadata.json',
                  core / 'task_scores.csv', paper / 'summary.json', core / 'summary.json',
                  OUT / 'results/vertikv_520m_paloma_c4_en.json']
    hashes = {}
    for path in artifacts:
        assert path.stat().st_size > 0, path
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(OUT / 'results/completion_audit.json', {
        'state': 'COMPLETE', 'completed_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'checkpoint': str(checkpoint), 'paper_families': list(FAMILIES), 'marin_core_tasks': list(TASKS),
        'paloma_c4_en_loss': paloma['paloma_c4_en_loss'], 'compute_pflop_days': compute,
        'artifacts_sha256': hashes,
    })
    (OUT / 'SUMMARY.md').write_text(
        '# VertiKV 520M evaluation\n\n'
        'Completed 10 paper families, 13 Marin CORE tasks and full Paloma C4-en validation.\n\n'
        f'Paloma C4-en loss: {paloma["paloma_c4_en_loss"]}\n\n'
        'The four figures include the previous 130M and 300M results. '
        'See figures/candidate_incremental_values.csv and results/completion_audit.json.\n')
    print('520M_EVALUATION_AND_FIGURES_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
