#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
METHOD_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_bf16/vertikv_ours
CHECKPOINT=$METHOD_ROOT/300m/full/step-11520
TRAIN_GUARDIAN_LOG=$ROOT/training/logs/vertikv300m_bf16_guardian.log
PAPER_OUTPUT=$METHOD_ROOT/eval_paper/300m_step11520
CORE_OUTPUT=$METHOD_ROOT/eval_marin_core/300m_step11520
ANALYSIS=$ROOT/training/analysis/downstream_crosscheck/vertikv_300m_incremental
PALOMA_RESULT=$ANALYSIS/results/vertikv_300m_paloma_c4_en.json
PALOMA_LOG=$ANALYSIS/logs/paloma_c4_en_full.log

wait_for_training() {
  while ! "$PYTHON" - "$CHECKPOINT/metadata.json" <<'PY' 2>/dev/null
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
record = json.loads(path.read_text())
if record.get("step") != 11520 or record.get("is_temporary") is not False:
    raise SystemExit(1)
PY
  do
    sleep 30
  done
  printf 'training_checkpoint_ready checkpoint=%s at_utc=%s\n' \
    "$CHECKPOINT" "$(date -u +%FT%TZ)"
}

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
wait_for_training
retry_stage paper_families bash "$ROOT/training/tools/run_vertikv_downstream.sh" \
  300m "$CHECKPOINT" "$PAPER_OUTPUT"
retry_stage marin_core bash "$ROOT/training/tools/run_vertikv_marin_core.sh" \
  300m "$CHECKPOINT" "$CORE_OUTPUT"
mkdir -p "$ANALYSIS/logs" "$ANALYSIS/results"
retry_stage paloma_c4_en bash -lc \
  "CUDA_VISIBLE_DEVICES=0 '$PYTHON' '$ROOT/training/tools/eval_vertikv_paloma_c4_en.py' \
    --model 300m --checkpoint '$CHECKPOINT' --output '$PALOMA_RESULT' \
    --data-provenance '$ANALYSIS/results/paloma_c4_en_data.json' \
    --log-dir '$ANALYSIS/logs/paloma_c4_en' --eval-batch-size 1 \
    >> '$PALOMA_LOG' 2>&1"
retry_stage figures bash "$ANALYSIS/rebuild.sh"
retry_stage completion_audit "$PYTHON" \
  "$ROOT/training/tools/finalize_vertikv_300m_experiment.py"
printf 'evaluation_sequence_completed_at_utc=%s\n' "$(date -u +%FT%TZ)"
