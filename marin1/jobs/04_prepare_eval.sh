#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${MARIN1_RUN_ROOT:?set persistent MARIN1_RUN_ROOT}"
eval_env=${MARIN1_EVAL_ENV:-$MARIN1_RUN_ROOT/eval-env}
"${MARIN1_BASE_PYTHON:-python}" -m venv --system-site-packages "$eval_env"
# The CUDA torch build belongs to the training image. Never replace it as a
# transitive dependency of accelerate/peft while preparing text evaluation.
"${MARIN1_BASE_PYTHON:-python}" - "$eval_env/torch-constraint.txt" <<'PY'
import pathlib, sys, torch
pathlib.Path(sys.argv[1]).write_text('torch==' + torch.__version__ + '\n')
PY
"$eval_env/bin/python" -m pip install -c "$eval_env/torch-constraint.txt" -r "$root/requirements-eval.txt" wheel
if [[ -n "${MARIN1_HARNESS_ARCHIVE:-}" ]]; then
  "$eval_env/bin/python" - "$root" "$MARIN1_HARNESS_ARCHIVE" "$eval_env/harness-source" <<'PY'
import hashlib, json, pathlib, sys, tarfile
root, archive, target = map(pathlib.Path, sys.argv[1:])
expected = json.loads((root/'evaluation/HARNESS_SOURCE.json').read_text())['snapshot_sha256']
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise ValueError('harness archive differs from the pinned source snapshot')
target.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive) as bundle:
    bundle.extractall(target, filter='data')
PY
  "$eval_env/bin/python" -m pip install --no-deps --no-build-isolation "$eval_env/harness-source"
else
  "$eval_env/bin/python" -m pip install --no-deps --no-build-isolation \
    'git+https://github.com/stanford-crfm/lm-evaluation-harness.git@0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c'
fi
PYTHONPATH="$root" "$eval_env/bin/python" -m marin1.eval_preflight --output "$eval_env/ENVIRONMENT.json"
"$eval_env/bin/python" -m pip freeze > "$eval_env/requirements-resolved.txt"
