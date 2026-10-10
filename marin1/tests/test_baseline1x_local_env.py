import json
from pathlib import Path
import subprocess

from marin1 import eval_environment as baseline1x


def bootstrap_fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(baseline1x, 'LOCAL_ENV_ROOT', tmp_path/'node-local',raising=False)
    root = baseline1x.ROOT
    shared = tmp_path/'shared-env'
    (shared/'bin').mkdir(parents=True)
    (shared/'bin/python').touch()
    (shared/'ENVIRONMENT.json').write_text('{"state":"EVAL_ENVIRONMENT_READY"}')
    env = dict(MARIN1_CODE_ROOT=str(root), MARIN1_EVAL_ENV=str(shared),
        MARIN1_EVAL_DATA_ROOT=str(tmp_path/'data'), MARIN1_RUN_ROOT=str(tmp_path/'runs'),
        MARIN1_RUN_ID='1p2b-baseline1x-test')
    calls = []
    def run(cmd, *, env, check):
        calls.append(cmd)
        if cmd[0] == 'bash':
            path = Path(env['MARIN1_EVAL_ENV'])
            (path/'bin').mkdir(parents=True,exist_ok=True)
            (path/'bin/python').touch()
            from marin1.eval_preflight import environment_identity
            (path/'ENVIRONMENT.json').write_text(json.dumps(dict(environment_identity(),state='EVAL_ENVIRONMENT_READY')))
        elif Path(cmd[0]).is_relative_to(shared):
            raise subprocess.CalledProcessError(1,cmd,stderr='Stale file handle: _cffi_backend.so')
    monkeypatch.setattr(baseline1x.subprocess,'run',run)
    return env, shared, calls


def test_stale_shared_venv_is_never_used_or_modified(monkeypatch,tmp_path):
    env,shared,calls = bootstrap_fixture(monkeypatch,tmp_path)
    original=(shared/'ENVIRONMENT.json').read_bytes()
    result=baseline1x.prepare(env)
    assert Path(result['MARIN1_EVAL_ENV']).is_relative_to(tmp_path/'node-local')
    assert result['MARIN1_TRAIN_PYTHON']==result['MARIN1_EVAL_PYTHON']
    assert (shared/'ENVIRONMENT.json').read_bytes()==original
    assert sum(cmd[0]=='bash' for cmd in calls)==1
    baseline1x.prepare(env)
    assert sum(cmd[0]=='bash' for cmd in calls)==1


def test_incompatible_cached_environment_is_reprepared(monkeypatch,tmp_path):
    env,shared,calls=bootstrap_fixture(monkeypatch,tmp_path)
    result=baseline1x.prepare(env)
    marker=Path(result['MARIN1_EVAL_ENV'])/'ENVIRONMENT.json'
    data=json.loads(marker.read_text());data['torch_version']='wrong-image';marker.write_text(json.dumps(data))
    baseline1x.prepare(env)
    assert sum(cmd[0]=='bash' for cmd in calls)==2
