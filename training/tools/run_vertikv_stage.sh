#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
MARIN_K39_IP=${MARIN_K39_IP:-$(python3 "$MARIN_ROOT/training/tools/cluster_value.py" zju-k39)}
export MARIN_K39_IP
set -euo pipefail

MODEL=${1:?usage: run_vertikv_stage.sh MODEL SCOPE STAGE [ATTENTION_BACKEND]}
SCOPE=${2:?usage: run_vertikv_stage.sh MODEL SCOPE STAGE [ATTENTION_BACKEND]}
STAGE=${3:?usage: run_vertikv_stage.sh MODEL SCOPE STAGE [ATTENTION_BACKEND]}
BACKEND=${4:-vanilla}

case "$MODEL" in 130m|300m) ;; *) printf 'invalid model: %s\n' "$MODEL" >&2; exit 2 ;; esac
case "$SCOPE" in k39-1gpu|k39-8gpu|k39-k42-2gpu|k39-k42-16gpu|all-32gpu) ;;
  *) printf 'invalid scope: %s\n' "$SCOPE" >&2; exit 2 ;;
esac
case "$STAGE" in smoke10|smoke100|full) ;; *) printf 'invalid stage: %s\n' "$STAGE" >&2; exit 2 ;; esac
case "$BACKEND" in vanilla|jax_flash|auto) ;; *) printf 'invalid backend: %s\n' "$BACKEND" >&2; exit 2 ;; esac

ROOT=${MARIN_ROOT}
PYTHON="$MARIN_ENV/bin/python"
LAUNCHER=$ROOT/training/tools/run_vertikv_ours_v100_ray32.py
LOG_ROOT=${MARIN_CHECKPOINT_ROOT}/official_1x_v100_fp16/vertikv_ours/logs
mkdir -p "$LOG_ROOT"
LOG=$LOG_ROOT/${MODEL}_${SCOPE}_${STAGE}.log

if [[ $(ip -4 -o addr show dev eth0 | awk '{print $4}' | cut -d/ -f1) != ${MARIN_K39_IP} ]]; then
  printf 'this stage driver must run on K39 (${MARIN_K39_IP})\n' >&2
  exit 2
fi

export PYTHONPATH=$ROOT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASETS_OFFLINE=1

ARGS=(
  "$PYTHON" "$LAUNCHER"
  --model "$MODEL"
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
if [[ $SCOPE == all-32gpu ]]; then
  ARGS+=(--direct-32gpu)
fi

{
  printf 'started_at_utc=%s\n' "$(date -u +%FT%TZ)"
  printf 'host=%s ip=${MARIN_K39_IP} model=%s scope=%s stage=%s backend=%s\n' \
    "$(hostname)" "$MODEL" "$SCOPE" "$STAGE" "$BACKEND"
  printf 'command='; printf '%q ' "${ARGS[@]}"; printf '\n'
} | tee -a "$LOG"

set +e
"${ARGS[@]}" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
printf 'finished_at_utc=%s exit_status=%s\n' "$(date -u +%FT%TZ)" "$STATUS" | tee -a "$LOG"
exit "$STATUS"
