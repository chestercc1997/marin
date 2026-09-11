#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
DATA_ENV="$ROOT/envs/marin-97cfef-cuda12"
PAPER_ENV="$ROOT/envs/marin-97cfef-cuda12"
CACHE="$ROOT/data/evaluation/hf_cache"
TOOLS="$ROOT/evaluation/tools"
MANIFESTS="$ROOT/evaluation/manifests"
export HF_HUB_DISABLE_XET=1
export PYTHONPATH="$ROOT/code/lm-eval-0ba88df"

mkdir -p "$MANIFESTS"

for _ in $(seq 1 180); do
  if "$DATA_ENV/bin/python" -c 'import huggingface_hub' >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
"$DATA_ENV/bin/python" -c 'import huggingface_hub'

"$DATA_ENV/bin/python" "$TOOLS/download_pinned_hf_snapshots.py" \
  --cache "$CACHE" \
  --manifest "$MANIFESTS/pinned_hf_snapshots.json"

for _ in $(seq 1 360); do
  if "$PAPER_ENV/bin/python" -c 'import lm_eval, datasets' >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
"$PAPER_ENV/bin/python" -c 'import lm_eval, datasets'

"$PAPER_ENV/bin/python" "$TOOLS/validate_lm_eval_tasks.py" \
  --cache "$CACHE" \
  --manifest "$MANIFESTS/paper_lm_eval_0ba88df.json" \
  --suite paper \
  --harness-commit 0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c
