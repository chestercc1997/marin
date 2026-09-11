#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -uo pipefail

root=${MARIN_ROOT}
python="$root/envs/marin-97cfef-cuda12/bin/python"
runner="$root/evaluation/tools/eval_final_checkpoint_paloma.py"
result_dir="$root/evaluation/results/final_checkpoint_paloma_c4_en_v1"
log_dir="$root/evaluation/logs/final_checkpoint_paloma_c4_en_v1"
status="$result_dir/RUN_STATUS.tsv"

mkdir -p "$result_dir" "$log_dir"
: > "$status"

run_one() {
  local size=$1
  local step=$2
  local devices=$3
  local checkpoint="$root/training/runs/official_1x_adamw_subset_v1/$size/hf/step-$step"
  local output="$result_dir/$size.json"
  local log="$log_dir/$size.log"

  printf '%s\tRUNNING\t%s\t%s\n' "$size" "$devices" "$checkpoint" >> "$status"
  CUDA_VISIBLE_DEVICES="$devices" "$python" "$runner" \
    --size "$size" \
    --checkpoint "$checkpoint" \
    --output "$output" > "$log" 2>&1
  local rc=$?
  if [[ $rc -eq 0 && -s "$output" ]]; then
    printf '%s\tCOMPLETE\t%s\t%s\n' "$size" "$devices" "$output" >> "$status"
  else
    printf '%s\tFAILED(%s)\t%s\t%s\n' "$size" "$rc" "$devices" "$log" >> "$status"
  fi
  return "$rc"
}

export PYTHONPATH="$root/code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime"
export GIT_PYTHON_REFRESH=quiet
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

devices=${EVAL_GPUS:-0}
rc=0
run_one 130m 5119 "$devices" || rc=1
run_one 300m 11519 "$devices" || rc=1
run_one 520m 10239 "$devices" || rc=1
printf 'all\t%s\t-\t-\n' "$([[ $rc -eq 0 ]] && echo COMPLETE || echo FAILED)" >> "$status"
exit "$rc"
