#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
STAGE=$ROOT/training/tools/run_vertikv_stage.sh
EVAL=$ROOT/training/tools/run_vertikv_downstream.sh
SHARED=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_fp16/vertikv_ours
LOG=$SHARED/logs/training_pipeline.log
mkdir -p "$SHARED/logs"
exec > >(tee -a "$LOG") 2>&1

run_model() {
  local model=$1
  local full_steps
  case "$model" in
    130m) full_steps=5120 ;;
    300m) full_steps=11520 ;;
    *) return 2 ;;
  esac
  local rows=(
    "k39-1gpu smoke10"
    "k39-8gpu smoke10"
    "k39-k42-2gpu smoke10"
    "k39-k42-16gpu smoke10"
    "k39-k42-16gpu smoke100"
    "all-32gpu smoke10"
    "all-32gpu smoke100"
    "all-32gpu full"
  )
  for row in "${rows[@]}"; do
    read -r scope stage <<<"$row"
    printf 'PIPELINE_STAGE model=%s scope=%s stage=%s started=%s\n' \
      "$model" "$scope" "$stage" "$(date -u +%FT%TZ)"
    bash "$STAGE" "$model" "$scope" "$stage" vanilla
  done
  local checkpoint=$SHARED/$model/full/step-$full_steps
  local output=$SHARED/eval_full/$model
  printf 'PIPELINE_EVAL model=%s checkpoint=%s started=%s\n' \
    "$model" "$checkpoint" "$(date -u +%FT%TZ)"
  bash "$EVAL" "$model" "$checkpoint" "$output"
}

printf 'pipeline_started_at_utc=%s\n' "$(date -u +%FT%TZ)"
run_model 130m
run_model 300m
printf 'pipeline_completed_at_utc=%s\n' "$(date -u +%FT%TZ)"
touch "$SHARED/PIPELINE_COMPLETE"
