#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

SCOPE=${1:?usage: run_baseline_stage.sh SCOPE STAGE [ATTENTION_BACKEND]}
STAGE=${2:?usage: run_baseline_stage.sh SCOPE STAGE [ATTENTION_BACKEND]}
BACKEND=${3:-vanilla}

case "$SCOPE" in k39-1gpu|k39-8gpu|k39-k42-2gpu|k39-k42-16gpu|all-32gpu) ;;
  *) printf 'invalid scope: %s\n' "$SCOPE" >&2; exit 2 ;;
esac
case "$STAGE" in smoke10|smoke100|full) ;; *) printf 'invalid stage: %s\n' "$STAGE" >&2; exit 2 ;; esac
case "$BACKEND" in vanilla|jax_flash|auto) ;; *) printf 'invalid backend: %s\n' "$BACKEND" >&2; exit 2 ;; esac

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
LAUNCHER=$ROOT/training/tools/run_official_1x_v100_ray32.py
LOG_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_fp16/130m/logs
mkdir -p "$LOG_ROOT"
LOG=$LOG_ROOT/130m_${SCOPE}_${STAGE}.log

export PYTHONPATH=$ROOT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASETS_OFFLINE=1

ARGS=(
  "$PYTHON" "$LAUNCHER"
  --scope "$SCOPE"
  --stage "$STAGE"
  --precision fp16
  --attention-backend "$BACKEND"
  --ray-address auto
  --execute
)
if [[ $STAGE == full ]]; then
  ARGS+=(--confirm-full-run)
fi

{
  printf 'started_at_utc=%s\n' "$(date -u +%FT%TZ)"
  printf 'host=%s scope=%s stage=%s backend=%s\n' "$(hostname)" "$SCOPE" "$STAGE" "$BACKEND"
  printf 'command='; printf '%q ' "${ARGS[@]}"; printf '\n'
} | tee -a "$LOG"

set +e
"${ARGS[@]}" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
printf 'finished_at_utc=%s exit_status=%s\n' "$(date -u +%FT%TZ)" "$STATUS" | tee -a "$LOG"
exit "$STATUS"
