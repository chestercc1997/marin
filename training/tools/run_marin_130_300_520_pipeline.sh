#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=${MARIN_ROOT}
ENV="$ROOT/envs/marin-97cfef-cuda12"
PYTHON="$ENV/bin/python"
STATUS="$ROOT/provenance/training/MARIN_130_300_520_PIPELINE.status.tsv"
PIPELINE_LOG="$ROOT/provenance/training/MARIN_130_300_520_PIPELINE.log"
AUTH="$ROOT/training/authorizations/TRAIN_130_300_520_20260810.json"
SUBSET_VERIFY="$ROOT/provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
ENV_STATUS="$ROOT/provenance/env_status/marin-97cfef-cuda12.status.tsv"
ENV_ISOLATION="$ROOT/provenance/env/INSTALLED_ENVIRONMENT_ISOLATION.json"
TOKENIZATION_VERIFY="$ROOT/provenance/NATIVE_TOKENIZATION_VERIFICATION.json"

mkdir -p "$ROOT/provenance/training" "$ROOT/training/logs"
cd "$ROOT"

write_status() {
  local state=$1
  local stage=$2
  local detail=$3
  local temporary="${STATUS}.partial"
  {
    printf 'state\t%s\n' "$state"
    printf 'stage\t%s\n' "$stage"
    printf 'detail\t%s\n' "$detail"
    printf 'updated_at_utc\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'tmux_session\tmarin_official_130_300_520\n'
    printf 'gpu_ids\t0,1,2,3\n'
    printf 'model_evaluation\tDISABLED\n'
  } >"$temporary"
  mv "$temporary" "$STATUS"
}

on_error() {
  local exit_code=$?
  local failed_stage
  trap - ERR
  failed_stage=$(awk -F '\t' '$1=="stage" {print $2}' "$STATUS" 2>/dev/null || true)
  write_status ERROR "${failed_stage:-unknown}" \
    "Pipeline command failed with exit_code=${exit_code}; inspect stage logs"
  exit "$exit_code"
}

trap on_error ERR

json_ready() {
  local path=$1
  "$ROOT/envs/eval-data-download/bin/python" - "$path" <<'PY'
import json,sys
try:
    value=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if value.get("state")=="READY" else 1)
PY
}

authorization_ready() {
  "$ROOT/envs/eval-data-download/bin/python" - "$AUTH" <<'PY'
import json,sys
try:
    value=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
ok=(value.get("training_authorized") is True and value.get("model_evaluation_authorized") is False)
raise SystemExit(0 if ok else 1)
PY
}

environment_ready() {
  [[ -x "$PYTHON" ]] || return 1
  grep -qx $'state\tREADY' "$ENV_STATUS" 2>/dev/null || return 1
  "$ROOT/envs/eval-data-download/bin/python" - "$ENV_ISOLATION" <<'PY'
import json,sys
try:
    value=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if value.get("state")=="READY_INSTALLED_ENVIRONMENT_ISOLATED" else 1)
PY
}

subset_ready() {
  "$ROOT/envs/eval-data-download/bin/python" - "$SUBSET_VERIFY" <<'PY'
import json,sys
try:
    value=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
components=value.get("components", {})
ok=all(components.get(name,{}).get("state")=="READY" for name in ("dclm_baseline","starcoderdata","proofpile_2"))
raise SystemExit(0 if ok else 1)
PY
}

if ! authorization_ready; then
  write_status ERROR authorization "Training authorization contract missing or invalid"
  exit 2
fi

while ! environment_ready || ! subset_ready; do
  env_state=$(awk -F '\t' '$1=="state" {print $2}' "$ENV_STATUS" 2>/dev/null || true)
  star_state=$("$ROOT/envs/eval-data-download/bin/python" - "$SUBSET_VERIFY" <<'PY' 2>/dev/null || true
import json,sys
try: print(json.load(open(sys.argv[1])).get("components",{}).get("starcoderdata",{}).get("state","MISSING"))
except Exception: print("MISSING")
PY
)
  write_status WAITING prerequisites "environment=${env_state:-MISSING}; starcoderdata=$star_state"
  sleep 60
done

if json_ready "$TOKENIZATION_VERIFY"; then
  write_status READY tokenization "Reuse verified native Marin tokenization from completed prior stage"
else
  write_status RUNNING tokenization "Native Marin tokenization of locked official 1.2B subset"
  "$PYTHON" "$ROOT/training/tools/run_native_tokenization.py" \
    >>"$ROOT/training/logs/native_tokenization_1p2b_subset.log" 2>&1
fi
if ! json_ready "$TOKENIZATION_VERIFY"; then
  write_status ERROR tokenization "Tokenization verification did not become READY"
  exit 3
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export GIT_PYTHON_REFRESH=quiet

for model in 130m 300m 520m; do
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3 | awk '{sum+=$1} END {print sum+0}')
    if [[ "$used" -le 400 ]]; then
      break
    fi
    write_status WAITING "$model" "GPUs 0-3 busy: aggregate ${used} MiB"
    sleep 60
  done
  write_status RUNNING "$model-preflight" "Resolve native Marin executor graph without launching training"
  "$PYTHON" "$ROOT/training/tools/run_official_1x_gpu4_train.py" \
    --model-size "$model" --executor-dry-run \
    >>"$ROOT/training/logs/official_1x_adamw_subset_v1_${model}.log" 2>&1
  preflight="$ROOT/provenance/training/OFFICIAL_1X_GPU4_PREFLIGHT_${model}.json"
  if ! "$ROOT/envs/eval-data-download/bin/python" - "$preflight" "$model" <<'PY'
import json,sys
try:
    value=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
ok=(value.get("state")=="READY_EXECUTOR_DRY_RUN" and value.get("model_size")==sys.argv[2]
    and value.get("gpu_count")==4 and value.get("training_run") is False
    and value.get("per_device_parallelism")==1
    and value.get("model_evaluation_run") is False)
raise SystemExit(0 if ok else 1)
PY
  then
    write_status ERROR "$model-preflight" "Executor dry-run evidence missing or invalid"
    exit 4
  fi
  write_status RUNNING "$model" "Four-GPU native Marin optimizer-paper AdamW 1x training"
  "$PYTHON" "$ROOT/training/tools/run_official_1x_gpu4_train.py" --model-size "$model" \
    >>"$ROOT/training/logs/official_1x_adamw_subset_v1_${model}.log" 2>&1
  marker="$ROOT/training/runs/official_1x_adamw_subset_v1/$model/PIPELINE_STAGE_SUCCESS.json"
  if ! "$ROOT/envs/eval-data-download/bin/python" - "$marker" "$model" <<'PY'
import json,sys
try:
    value=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
ok=(value.get("state")=="EXECUTOR_RETURNED_SUCCESS" and value.get("model_size")==sys.argv[2]
    and value.get("gpu_count")==4 and value.get("model_evaluation_run") is False)
ok=(ok and value.get("per_device_parallelism")==1)
raise SystemExit(0 if ok else 1)
PY
  then
    write_status ERROR "$model" "Training process returned without success marker"
    exit 5
  fi
done

write_status COMPLETE complete "130M, 300M, and 520M training stages returned success; model evaluation not run"
