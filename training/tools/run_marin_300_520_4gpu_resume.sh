#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -Eeuo pipefail

ROOT=${MARIN_ROOT}
PYTHON="$ROOT/envs/marin-97cfef-cuda12/bin/python"
RUNNER="$ROOT/training/tools/run_official_1x_gpu4_train.py"
STATUS="$ROOT/provenance/training/MARIN_300_520_4GPU_RESUME.status.tsv"
PIPELINE_STATUS="$ROOT/provenance/training/MARIN_130_300_520_PIPELINE.status.tsv"
LOG_ROOT="$ROOT/training/logs"
SESSION=marin_official_300_520_4gpu

latest_checkpoint() {
  local model=${1:-}
  local directory="$ROOT/training/runs/official_1x_adamw_subset_v1/$model/checkpoints"
  if [[ -n "$model" && -d "$directory" ]]; then
    find "$directory" -mindepth 1 -maxdepth 1 -type d -name 'step-*' -printf '%f\n' \
      | sort -V | tail -1
  fi
}

write_status() {
  local state=$1
  local stage=$2
  local detail=$3
  local checkpoint target temporary
  checkpoint=$(latest_checkpoint "${current_model:-300m}")
  checkpoint=${checkpoint:-none}
  for target in "$STATUS" "$PIPELINE_STATUS"; do
    temporary="${target}.partial"
    {
      printf 'state\t%s\n' "$state"
      printf 'stage\t%s\n' "$stage"
      printf 'detail\t%s\n' "$detail"
      printf 'updated_at_utc\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      printf 'tmux_session\t%s\n' "$SESSION"
      printf 'gpu_ids\t0,1,2,3\n'
      printf 'resume_checkpoint\t%s\n' "$checkpoint"
      printf 'global_batch_changed\tfalse\n'
      printf 'model_evaluation\tDISABLED\n'
    } >"$temporary"
    mv "$temporary" "$target"
  done
}

on_error() {
  local exit_code=$?
  trap - ERR
  write_status ERROR "${current_model:-unknown}" \
    "Four-GPU resume failed with exit_code=${exit_code}; inspect stage log"
  exit "$exit_code"
}
trap on_error ERR

mkdir -p "$ROOT/provenance/training" "$LOG_ROOT"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export GIT_PYTHON_REFRESH=quiet

for current_model in 300m 520m; do
  marker="$ROOT/training/runs/official_1x_adamw_subset_v1/$current_model/PIPELINE_STAGE_SUCCESS.json"
  if [[ -f "$marker" ]]; then
    continue
  fi

  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3 \
      | awk '{sum+=$1} END {print sum+0}')
    if [[ "$used" -le 400 ]]; then
      break
    fi
    write_status WAITING "$current_model" "GPUs 0-3 busy: aggregate ${used} MiB"
    sleep 30
  done

  write_status RUNNING "$current_model-preflight" \
    "Resolve native Marin executor graph for four GPUs"
  "$PYTHON" "$RUNNER" --model-size "$current_model" --executor-dry-run \
    >>"$LOG_ROOT/official_1x_adamw_subset_v1_${current_model}_4gpu_resume.log" 2>&1

  preflight="$ROOT/provenance/training/OFFICIAL_1X_GPU4_PREFLIGHT_${current_model}.json"
  "$ROOT/envs/eval-data-download/bin/python" - "$preflight" "$current_model" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
ok = (
    value.get("state") == "READY_EXECUTOR_DRY_RUN"
    and value.get("model_size") == sys.argv[2]
    and value.get("gpu_count") == 4
    and value.get("per_device_parallelism") == 1
    and value.get("training_run") is False
    and value.get("model_evaluation_run") is False
)
raise SystemExit(0 if ok else 1)
PY

  write_status RUNNING "$current_model" \
    "Four-GPU resume; official global batch and token schedule preserved"
  "$PYTHON" "$RUNNER" --model-size "$current_model" \
    >>"$LOG_ROOT/official_1x_adamw_subset_v1_${current_model}_4gpu_resume.log" 2>&1

  "$ROOT/envs/eval-data-download/bin/python" - "$marker" "$current_model" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
ok = (
    value.get("state") == "EXECUTOR_RETURNED_SUCCESS"
    and value.get("model_size") == sys.argv[2]
    and value.get("gpu_count") == 4
    and value.get("per_device_parallelism") == 1
    and value.get("model_evaluation_run") is False
)
raise SystemExit(0 if ok else 1)
PY
done

write_status COMPLETE complete \
  "130M already complete; 300M and 520M four-GPU stages returned success"
