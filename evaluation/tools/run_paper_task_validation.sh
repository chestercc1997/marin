#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT="$MARIN_ROOT"
ENV="$ROOT/envs/eval-paper-0ba88df-linked"
export HF_ENDPOINT=https://huggingface.co
export HF_HUB_DISABLE_XET=1
export HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH="$ROOT/code/lm-eval-0ba88df"

for _ in $(seq 1 360); do
  if "$ENV/bin/python" -c 'import datasets; from lm_eval.tasks import TaskManager' >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
"$ENV/bin/python" -c 'import datasets; from lm_eval.tasks import TaskManager'

"$ENV/bin/python" "$ROOT/evaluation/tools/validate_lm_eval_tasks.py" \
  --cache "$ROOT/data/evaluation/hf_cache" \
  --manifest "$ROOT/evaluation/manifests/paper_lm_eval_0ba88df.json" \
  --suite paper \
  --harness-commit 0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c
