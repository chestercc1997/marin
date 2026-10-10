"""Prepare text evaluation dependencies on each node's local filesystem."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .eval_preflight import environment_identity

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ENV_ROOT = Path('/tmp/marin1-eval-envs')


def local_path():
    key = hashlib.sha256(json.dumps(environment_identity(),sort_keys=True).encode()).hexdigest()[:20]
    return LOCAL_ENV_ROOT / key


def prepare(env):
    expected = environment_identity()
    path = local_path()
    path.mkdir(parents=True,exist_ok=True)
    env['MARIN1_EVAL_ENV'] = str(path)
    python = str(path/'bin/python')
    base = dict(env,MARIN1_BASE_PYTHON=sys.executable)
    print(json.dumps(dict(event='NODE_LOCAL_EVAL_ENV',path=str(path),runtime=expected)),flush=True)
    with (path/'.prepare.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            saved = json.loads((path/'ENVIRONMENT.json').read_text())
        except (OSError,ValueError):
            saved = {}
        if (not Path(python).is_file() or saved.get('state')!='EVAL_ENVIRONMENT_READY'
                or any(saved.get(k)!=v for k,v in expected.items())):
            subprocess.run(['bash',str(ROOT/'jobs/04_prepare_eval.sh')],env=base,check=True)
        subprocess.run([python,'-m','marin1.eval_preflight'],env=base,check=True)
    env.update(MARIN1_TRAIN_PYTHON=python,MARIN1_EVAL_PYTHON=python)
    return env
