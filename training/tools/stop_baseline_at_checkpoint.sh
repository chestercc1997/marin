#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

TARGET_STEP=${1:?usage: stop_baseline_at_checkpoint.sh TARGET_STEP}
case "$TARGET_STEP" in
  ''|*[!0-9]*) printf 'target step must be a positive integer\n' >&2; exit 2 ;;
esac
if (( TARGET_STEP <= 0 )); then
  printf 'target step must be a positive integer\n' >&2
  exit 2
fi

ROOT=${MARIN_ROOT}
CHECKPOINT_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_fp16/130m/full
TRAIN_LOG=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_fp16/130m/logs/130m_all-32gpu_full.log
LOG=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_fp16/130m/logs/stop_at_${TARGET_STEP}.log
CONTROL=$ROOT/training/tools/vertikv_k39_tmux_via_ray.py
PYTHON="$MARIN_ENV/bin/python"

START_COUNT=$(grep -c '^started_at_utc=' "$TRAIN_LOG" || true)
printf 'watch_started_at_utc=%s target_step=%s training_start_count=%s\n' \
  "$(date -u +%FT%TZ)" "$TARGET_STEP" "$START_COUNT" >> "$LOG"
while true; do
  COMMITTED=
  for metadata in "$CHECKPOINT_ROOT"/step-*/metadata.json; do
    if [[ -f "$metadata" ]] && "$PYTHON" -c \
      'import json,sys; m=json.load(open(sys.argv[1])); raise SystemExit(0 if m.get("step",-1)>=int(sys.argv[2]) and m.get("is_temporary") is False else 1)' \
      "$metadata" "$TARGET_STEP"; then
      COMMITTED=$metadata
      break
    fi
  done
  if [[ -n "$COMMITTED" ]]; then
    printf 'checkpoint_committed_at_utc=%s metadata=%s\n' "$(date -u +%FT%TZ)" "$COMMITTED" >> "$LOG"
    break
  fi
  FINISH_COUNT=$(grep -c '^finished_at_utc=' "$TRAIN_LOG" || true)
  if (( FINISH_COUNT >= START_COUNT )); then
    printf 'training_exited_before_target_at_utc=%s finish_count=%s\n' \
      "$(date -u +%FT%TZ)" "$FINISH_COUNT" >> "$LOG"
    exit 3
  fi
  sleep 30
done

set +e
"$PYTHON" "$CONTROL" stop \
  --session baseline130m32 \
  --model baseline \
  --scope all-32gpu \
  --stage full \
  --backend vanilla >> "$LOG" 2>&1
STATUS=$?
set -e
printf 'stop_finished_at_utc=%s exit_status=%s\n' "$(date -u +%FT%TZ)" "$STATUS" >> "$LOG"
exit "$STATUS"
