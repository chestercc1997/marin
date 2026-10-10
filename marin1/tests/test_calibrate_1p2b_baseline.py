import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('calibration', ROOT/'tools/calibrate_1p2b_baseline.py')
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


def contract():
    return dict(model_size='1.2b', variant='baseline', mode='full', total_steps=23040,
                full_schedule_steps=23040, global_batch_size=256, warmup_steps=2000,
                max_grad_norm=2, precision='bf16', world_size=16, micro_batch_size=1,
                gradient_accumulation_steps=16, identity=dict(seed=0,
                training_protocol='levanter_aligned_v1',
                recipe_sha256=calibration.hashlib.sha256(calibration.DEFAULT_RECIPE.read_bytes()).hexdigest()))


def test_official_step_mapping_and_loss_are_actual_records():
    rows = calibration.read_reference(calibration.DEFAULT_REFERENCE)
    assert len(rows) == 23040
    assert float(rows[500]['train/loss']) == pytest.approx(4.420284271240234)
    assert float(rows[1000]['train/loss']) == pytest.approx(3.751826286315918)
    assert rows[1000]['eval/paloma/c4_en/loss'] == ''
    assert float(rows[1001]['eval/paloma/c4_en/loss']) == pytest.approx(3.9966225624084473)


def test_matching_recorded_recipe_and_lr_pass_but_loss_is_descriptive():
    official = calibration.read_reference(calibration.DEFAULT_REFERENCE)
    local = {i: dict(step=i, learning_rate=float(official[i]['optim/learning_rate']),
             loss=float(official[i]['train/loss'])+.2) for i in range(401,501)}
    errors, lr_errors, rows = calibration.compare(contract(), local, official, calibration.DEFAULT_RECIPE)
    assert not errors and not lr_errors
    assert rows[-1]['mean100_delta'] == pytest.approx(.2)
    assert rows[0]['local_mean100'] == ''


def test_first_update_lr_shift_is_caught():
    official = calibration.read_reference(calibration.DEFAULT_REFERENCE)
    local = {1: dict(step=1, loss=12.0, learning_rate=1e-6)}
    errors, lr_errors, rows = calibration.compare(contract(), local, official, calibration.DEFAULT_RECIPE)
    assert not errors
    assert lr_errors == [1]


def test_8x_warmup_clip_and_legacy_protocol_are_rejected():
    cfg = contract()
    cfg.update(total_steps=184320, full_schedule_steps=184320, warmup_steps=1000, max_grad_norm=1)
    cfg['identity']['training_protocol'] = 'legacy_pytorch'
    errors = calibration.configuration_errors(cfg, calibration.DEFAULT_RECIPE)
    assert len(errors) == 5


@pytest.mark.parametrize('section,field,value', [('shared','beta2',.95),
                          ('model','weight_decay',.1), ('model','learning_rate',.003)])
def test_alternate_recipe_cannot_hide_optimizer_changes(tmp_path, section, field, value):
    recipe = json.loads(calibration.DEFAULT_RECIPE.read_text())
    target = recipe['shared'] if section == 'shared' else recipe['models']['1.2b']
    target[field] = value
    path = tmp_path/'modified_recipe.json'
    path.write_text(json.dumps(recipe))
    cfg = contract()
    cfg['identity']['recipe_sha256'] = calibration.hashlib.sha256(path.read_bytes()).hexdigest()
    errors = calibration.configuration_errors(cfg, path)
    assert len(errors) == 1
    assert 'recipe.' in errors[0]
