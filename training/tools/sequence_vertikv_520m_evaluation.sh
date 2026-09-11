#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail
ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
METHOD=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/vertikv_ours
CHECKPOINT=$METHOD/520m/full/step-10240
ANALYSIS=$ROOT/training/analysis/downstream_crosscheck/vertikv_520m_incremental
export PYTHONPATH=$ROOT
export PYTHONUNBUFFERED=1
mkdir -p "$ANALYSIS/logs" "$ANALYSIS/results"

retry_stage() {
  local label=$1
  shift
  until "$@"; do
    printf 'evaluation_retry stage=%s at_utc=%s\n' "$label" "$(date -u +%FT%TZ)"
    sleep 60
  done
  printf 'evaluation_completed stage=%s at_utc=%s\n' "$label" "$(date -u +%FT%TZ)"
}

printf 'evaluation_sequence_started_at_utc=%s\n' "$(date -u +%FT%TZ)"
retry_stage paper_families bash "$ROOT/training/tools/run_vertikv_downstream.sh" \
  520m "$CHECKPOINT" "$METHOD/eval_paper/520m_step10240"
retry_stage marin_core bash "$ROOT/training/tools/run_vertikv_marin_core.sh" \
  520m "$CHECKPOINT" "$METHOD/eval_marin_core/520m_step10240"
retry_stage paloma_c4_en "$PYTHON" "$ROOT/training/tools/eval_vertikv_paloma_c4_en.py" \
  --model 520m --checkpoint "$CHECKPOINT" \
  --output "$ANALYSIS/results/vertikv_520m_paloma_c4_en.json" \
  --data-provenance "$ROOT/training/analysis/downstream_crosscheck/vertikv_300m_incremental/results/paloma_c4_en_data.json" \
  --log-dir "$ANALYSIS/logs/paloma_c4_en" --eval-batch-size 1
retry_stage figures_and_audit "$PYTHON" "$ROOT/training/tools/finalize_vertikv_520m_evaluation.py"
printf 'evaluation_sequence_completed_at_utc=%s\n' "$(date -u +%FT%TZ)"
