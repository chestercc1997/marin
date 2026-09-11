#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -Eeuo pipefail

ROOT="$MARIN_ROOT"
PIPELINE_STATUS="$ROOT/provenance/training/MARIN_130_300_520_PIPELINE.status.tsv"
STATUS="$ROOT/provenance/evaluation/OFFICIAL_OPTIMIZER_EVAL_FINALIZER.status.tsv"
LOG="$ROOT/evaluation/logs/official_optimizer_eval_finalizer.log"
PYTHON="$ROOT/envs/marin-97cfef-cuda12/bin/python"

write_status() {
  local state=$1
  local detail=$2
  local temporary="${STATUS}.partial"
  {
    printf 'state\t%s\n' "$state"
    printf 'detail\t%s\n' "$detail"
    printf 'updated_at_utc\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'model_evaluation_run\tfalse\n'
    printf 'training_configuration_changed\tfalse\n'
  } >"$temporary"
  mv "$temporary" "$STATUS"
}

mkdir -p "$(dirname "$STATUS")" "$(dirname "$LOG")"
write_status WAITING_TRAINING "Waiting for the unchanged 130M-300M-520M pipeline to complete"

while true; do
  pipeline_state=$(awk -F '\t' '$1=="state" {print $2}' "$PIPELINE_STATUS" 2>/dev/null || true)
  case "$pipeline_state" in
    COMPLETE) break ;;
    ERROR)
      write_status BLOCKED_TRAINING "Training pipeline ended in ERROR; evaluation data remains prepared"
      exit 3
      ;;
    *) sleep 60 ;;
  esac
done

write_status RUNNING_DATA_ONLY_FINALIZATION "Refreshing the pinned ten-task manifest without loading a model"
export CUDA_VISIBLE_DEVICES=
export HF_HOME="$ROOT/data/evaluation/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export PYTHONPATH="$ROOT/code/lm-eval-0ba88df"

"$PYTHON" "$ROOT/evaluation/tools/validate_lm_eval_tasks.py" \
  --cache "$HF_HOME" \
  --manifest "$ROOT/evaluation/manifests/paper_lm_eval_0ba88df.json" \
  --suite paper \
  --harness-commit 0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c \
  >>"$LOG" 2>&1

"$ROOT/envs/eval-data-download/bin/python" \
  "$ROOT/evaluation/tools/prepare_official_optimizer_evals.py" \
  >>"$LOG" 2>&1

for model in 130m 300m 520m; do
  "$ROOT/envs/eval-data-download/bin/python" \
    "$ROOT/evaluation/tools/run_official_optimizer_eval.py" \
    --model-size "$model" --gpu 0 \
    >>"$LOG" 2>&1
done

write_status READY_DATA_AND_PLANS "All three final HF exports and official ten-task plans are ready; model evaluation not run"
