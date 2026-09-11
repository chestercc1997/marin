#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

MODEL=${1:?usage: run_vertikv_downstream.sh MODEL CHECKPOINT OUTPUT [LIMIT]}
CHECKPOINT=${2:?usage: run_vertikv_downstream.sh MODEL CHECKPOINT OUTPUT [LIMIT]}
OUTPUT=${3:?usage: run_vertikv_downstream.sh MODEL CHECKPOINT OUTPUT [LIMIT]}
LIMIT=${4:-}
ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
DRIVER=$ROOT/training/tools/run_vertikv_downstream_ray.py
mkdir -p "$OUTPUT"
LOG=$OUTPUT/driver.log
export PYTHONPATH=$ROOT
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE DATASETS_OFFLINE || true

ARGS=("$PYTHON" "$DRIVER" --model "$MODEL" --checkpoint "$CHECKPOINT" --output "$OUTPUT")
if [[ -n $LIMIT ]]; then
  ARGS+=(--limit "$LIMIT")
fi
{
  printf 'started_at_utc=%s\n' "$(date -u +%FT%TZ)"
  printf 'command='; printf '%q ' "${ARGS[@]}"; printf '\n'
} | tee -a "$LOG"
set +e
"${ARGS[@]}" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
if [[ $STATUS -eq 0 ]]; then
  set +e
  "$PYTHON" "$ROOT/training/tools/aggregate_vertikv_downstream.py" "$OUTPUT" 2>&1 | tee -a "$LOG"
  STATUS=${PIPESTATUS[0]}
  set -e
fi
printf 'finished_at_utc=%s exit_status=%s\n' "$(date -u +%FT%TZ)" "$STATUS" | tee -a "$LOG"
exit "$STATUS"
