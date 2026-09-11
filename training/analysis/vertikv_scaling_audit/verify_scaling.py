#!/usr/bin/env python3
"""CPU-only checks of the formulas, fits, provenance and installed plots."""
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from artifact_paths import artifact_id, artifact_path, levanter_source, repo_path, supplementary_path

import numpy as np
import rebuild_scaling as r


def main():
    audit = json.loads((r.OUT / 'audit.json').read_text())
    assert audit['comparison_baseline'] == 'reproduction'
    assert audit['downstream_context'] == r.downstream_context()
    source = levanter_source('utils/flop_utils.py')
    # Execute only the pure arithmetic function, without importing JAX or using GPUs.
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'lm_flops_per_token')
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
    count = 0
    for row in audit['marin']:
        forward = scope['lm_flops_per_token'](
            row['width'], row['width'] * 4, row['layers'], row['heads'],
            row['heads'], 4096, 128256, True)
        np.testing.assert_allclose(row['full_C'], 3 * forward * row['tokens'] / r.DEN, rtol=1e-14)
        np.testing.assert_allclose(row['full_V_C'] - row['full_C'],
                                   6 * row['extra_params'] * row['tokens'] / r.DEN, rtol=1e-12)
        assert row['tokens'] == row['contract']['execution_steps'] * row['contract']['global_batch_sequences'] * 4096
        count += 3
    for mode, results in audit['marin_fits'].items():
        assert results['comparison_baseline'] == 'reproduction'
        assert results['target_315'] == results['vs_reproduction_315']
        assert results['target_315'] != results['vs_official_315']
        count += 3
        for key, fit in results['fits'].items():
            x = [p[f'{mode}_V_C' if key == 'vertikv' else f'{mode}_C'] for p in audit['marin']]
            y = [p[f'{key}_loss'] for p in audit['marin']]
            # Explicit least squares independently checks np.polyfit; all values are unrounded.
            slope, intercept = np.linalg.lstsq(np.column_stack([np.log(x), np.ones(len(x))]), np.log(y), rcond=None)[0]
            np.testing.assert_allclose([-slope, math.exp(intercept)], [fit['alpha'], fit['a']], rtol=1e-12)
            unit_changed = r.fit(np.asarray(x) * r.DEN, y)
            np.testing.assert_allclose(unit_changed['alpha'], fit['alpha'], rtol=1e-12)
            count += 2
        for advantage in results['target_sensitivity']:
            assert advantage['both_interpolated']
            for key, field in [('reproduction', 'baseline_compute'), ('vertikv', 'vertikv_compute')]:
                f = results['fits'][key]
                np.testing.assert_allclose(f['a'] * advantage[field] ** (-f['alpha']), advantage['loss'], rtol=1e-13)
            np.testing.assert_allclose(advantage['saved_percent'], 100 * (1 - 1 / advantage['ratio']))
            count += 4
    assert audit['olmo_advantage_292']['both_interpolated']
    assert len(audit['olmo']) == 4 and len(audit['marin']) == 3
    for manifest_name in ('source_manifest.json', 'sampling_source_manifest.json',
                          'exponent_reference_sources.json', 'training_trajectory_sources.json'):
        for name, sha in json.loads((r.OUT / manifest_name).read_text()).items():
            assert hashlib.sha256(artifact_path(name).read_bytes()).hexdigest() == sha, name
            count += 1
    sampling = json.loads((r.OUT / 'sampling_audit.json').read_text())
    assert sampling['olmo_all_paths_match'] and sampling['olmo_data_seeds'] == [6198]
    assert sum(sampling['marin']['counts_per_block'].values()) == 2048
    for budget in sampling['token_budgets']:
        np.testing.assert_allclose(budget['tokens_per_total_parameter'], budget['tokens'] / budget['total_parameters'])
        np.testing.assert_allclose(budget['tokens_per_core_parameter'], budget['tokens'] / budget['core_parameters'])
        count += 2
    import audit_exponent_reference as exponent
    exp = json.loads((r.OUT / 'exponent_reference_audit.json').read_text())
    for placement,item in exp['dynamic_conv'].items():
        extracted = exponent.extract_figure(artifact_path(item['source']))
        assert extracted['series'] == item['series']
        assert extracted['arrow'] == item['arrow']
        for s in item['series'].values():
            slope,intercept = np.linalg.lstsq(np.column_stack([
                np.log(s['compute']),np.ones(5)]),np.log(s['loss']),rcond=None)[0]
            np.testing.assert_allclose([-slope,math.exp(intercept)],
                                       [s['drawn_curve_fit']['alpha'],s['drawn_curve_fit']['a']],rtol=2e-6)
            count += 1
        assert item['recomputed_arrow']['both_interpolated']
        np.testing.assert_allclose(item['arrow']['ratio'],item['recomputed_arrow']['ratio'],rtol=2e-6)
        count += 4
    np.testing.assert_allclose(exp['dynamic_conv']['qkv']['series']['baseline']['compute'],
                               [.09,.37,1.15,4.46,15.07],rtol=1e-6)
    np.testing.assert_allclose(exp['dynamic_conv']['qkv']['series']['baseline']['loss'],
                               [3.2528,2.9509,2.8089,2.5818,2.4607],rtol=1e-6)
    for d in exp['olmo_domains']:
        for axis, f in d['fits'].items():
            x = np.log(exp['axes']['olmo'][axis]);y=np.log(d['loss'])
            alpha = -np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)
            np.testing.assert_allclose(alpha,f['alpha'],rtol=1e-12)
            count += 1
    count += 2
    trajectory = json.loads((r.OUT/'training_trajectory_audit.json').read_text())
    for model in trajectory['olmo_models']:
        with artifact_path(model['history_path']).open() as stream:
            rows = list(csv.DictReader(stream))
        by_step = {int(row['step']): row for row in rows}
        assert model['completed_fraction'] == 1
        assert model['runtime_lr_observed'] is False
        for metric, key in (('macro','eval/validation_macro_ce'),
                            ('c4','eval/c4_en-validation/CrossEntropyLoss')):
            for fraction, point in model['samples'][metric].items():
                left, right = point['left_step'], point['right_step']
                target = float(fraction)*model['final_step']
                assert left <= target <= right
                assert point['target_step'] == target
                expected = float(by_step[left][key])
                if left != right:
                    expected += (float(by_step[right][key])-expected)*(target-left)/(right-left)
                np.testing.assert_allclose(point['loss'], expected, atol=1e-12)
                count += 3
    for metric, axes in trajectory['trajectory_fits'].items():
        for axis, fits in axes.items():
            for fraction, fitted in fits.items():
                x = np.log([float(p['baseline']['compute_6nd_pflop_days']) if axis == 'paper' else p['full_C'] for p in audit['olmo']])
                y = np.log([m['samples'][metric][fraction]['loss'] for m in trajectory['olmo_models']])
                alpha = -np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)
                np.testing.assert_allclose(alpha, fitted['alpha'], rtol=1e-12)
                count += 1
    for item in trajectory['marin_training_provenance']:
        marker = json.loads(artifact_path(item['completion_marker']).read_text())
        assert marker == item['completion']
        assert not marker['model_evaluation_run']
        assert not item['paloma_endpoint_recovered_from_these_logs']
        assert marker['token_budget'] == marker['total_steps']*marker['global_batch_sequences']*4096
        count += 4
    artifact_manifest = json.loads((r.OUT / 'figure_artifact_manifest.json').read_text())
    assert artifact_manifest['comparison_baseline'] == 'reproduction'
    for path, field in ((Path(r.__file__), 'script_sha256'),
                        (r.OUT / 'source_manifest.json', 'input_manifest_sha256'),
                        (r.OUT / 'audit.json', 'audit_sha256')):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact_manifest[field]
        count += 1
    files = artifact_manifest['files']
    installed = (r.TARGET / 'scaling_figure_artifact_manifest.json').exists()
    for name, meta in files.items():
        assert hashlib.sha256((r.OUT / name).read_bytes()).hexdigest() == meta['sha256']
        if installed:
            assert hashlib.sha256((r.TARGET / name).read_bytes()).hexdigest() == meta['sha256']
        count += 1
    if installed:
        assert (r.TARGET / 'scaling_calibration_audit.json').read_bytes() == (r.OUT / 'audit.json').read_bytes()
        assert (r.TARGET / 'scaling_figure_artifact_manifest.json').read_bytes() == (r.OUT / 'figure_artifact_manifest.json').read_bytes()
        count += 2
    # Preserve the completed evaluation: only Figure03 was replaced, with its
    # original bytes retained in the initial calibration backup.
    completion = r.TARGET.parent / 'results/completion_audit.json'
    for name, sha in json.loads(completion.read_text())['artifacts_sha256'].items():
        path = artifact_path(name)
        if path.parent == r.TARGET and path.stem == '03_loss_scaling_plus_candidate':
            path = r.TARGET / 'before_scaling_calibration_20260911' / path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
        count += 1
    doc = r.ROOT / 'training/analysis/VERTIKV_SCALING_TECHNICAL_REPORT.md'
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', doc.read_text()):
        if not target.startswith(('http:', 'https:', '#')):
            assert (doc.parent / target).exists(), target
            count += 1
    rendering = json.loads((r.OUT/'report_rendering_manifest.json').read_text())
    for name, sha in rendering['inputs'].items():
        assert hashlib.sha256(artifact_path(name).read_bytes()).hexdigest() == sha, name
        count += 1
    assert hashlib.sha256((r.OUT/'render_report.py').read_bytes()).hexdigest() == rendering['script_sha256']
    assert hashlib.sha256(artifact_path(rendering['output']).read_bytes()).hexdigest() == rendering['output_sha256']
    assert rendering['network_assets'] is False
    assert rendering['display_equations'] == len(re.findall(r'^\$\$$',doc.read_text(),re.M))//2
    count += 4
    result = {'state': 'PASS', 'checks': count, 'installed_files_checked': installed,
              'scope': 'Pure arithmetic, source/artifact hashes and Markdown local links; no GPU or new training.'}
    (r.OUT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
