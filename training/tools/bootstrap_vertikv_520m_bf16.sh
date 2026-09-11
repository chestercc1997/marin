#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
BASELINE_ROOT=${MARIN_CHECKPOINT_ROOT}/baselines/OptimizerStudy/adamw_520m_1
MODEL=$BASELINE_ROOT/model.safetensors
PARTIAL=$BASELINE_ROOT/model.safetensors.partial
EXPECTED_SIZE=3198456520
EXPECTED_SHA256=b21fcafb8f3925d9fc4f511f44aa22344ee2224bf3d55d7630cd4dd4a2668b0b
URL='https://huggingface.co/OptimizerStudy/adamw_520m_1/resolve/65e935eb6521740a7b718f4df2200b754cbe5943/model.safetensors?download=true'

valid_model() {
  [[ -s $MODEL ]] || return 1
  [[ $(stat -c %s "$MODEL") -eq $EXPECTED_SIZE ]] || return 1
  printf '%s  %s\n' "$EXPECTED_SHA256" "$MODEL" | sha256sum --check --status
}

mkdir -p "$BASELINE_ROOT"
printf 'bootstrap_started_at_utc=%s\n' "$(date -u +%FT%TZ)"
if [[ -e $MODEL ]] && ! valid_model; then
  quarantine=$BASELINE_ROOT/model.safetensors.invalid.$(date -u +%Y%m%dT%H%M%SZ)
  mv "$MODEL" "$quarantine"
  printf 'invalid_complete_download_quarantined=%s\n' "$quarantine"
fi

while ! valid_model; do
  if [[ -e $PARTIAL && $(stat -c %s "$PARTIAL") -gt $EXPECTED_SIZE ]]; then
    quarantine=$BASELINE_ROOT/model.safetensors.partial.invalid.$(date -u +%Y%m%dT%H%M%SZ)
    mv "$PARTIAL" "$quarantine"
    printf 'oversized_partial_download_quarantined=%s\n' "$quarantine"
  fi
  printf 'baseline_download_attempt_at_utc=%s resume_bytes=%s\n' \
    "$(date -u +%FT%TZ)" "$(stat -c %s "$PARTIAL" 2>/dev/null || printf 0)"
  if ! curl -sS -L --fail --retry 20 --retry-all-errors --retry-delay 5 \
    --continue-at - --output "$PARTIAL" "$URL"; then
    printf 'baseline_download_retry_at_utc=%s delay_seconds=60\n' "$(date -u +%FT%TZ)"
    sleep 60
    continue
  fi
  if [[ $(stat -c %s "$PARTIAL") -ne $EXPECTED_SIZE ]]; then
    printf 'baseline_download_incomplete_at_utc=%s bytes=%s expected=%s\n' \
      "$(date -u +%FT%TZ)" "$(stat -c %s "$PARTIAL")" "$EXPECTED_SIZE"
    sleep 60
    continue
  fi
  if ! printf '%s  %s\n' "$EXPECTED_SHA256" "$PARTIAL" | sha256sum --check --status; then
    quarantine=$BASELINE_ROOT/model.safetensors.partial.badsha.$(date -u +%Y%m%dT%H%M%SZ)
    mv "$PARTIAL" "$quarantine"
    printf 'bad_sha_partial_download_quarantined=%s\n' "$quarantine"
    sleep 60
    continue
  fi
  mv "$PARTIAL" "$MODEL"
done

printf 'baseline_snapshot_ready_at_utc=%s path=%s sha256=%s\n' \
  "$(date -u +%FT%TZ)" "$MODEL" "$EXPECTED_SHA256"
exec bash "$ROOT/training/tools/sequence_vertikv_520m_bf16.sh"
