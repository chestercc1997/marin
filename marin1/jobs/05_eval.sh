#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${MARIN1_RUN_ROOT:?set persistent MARIN1_RUN_ROOT}"
: "${MARIN1_VARIANT:?set baseline or vertikv}"
: "${MARIN1_MODEL_SIZE:?set model size}"
: "${MARIN1_EVAL_ID:?set a unique evaluation ID (reuse only to resume identical evaluation)}"
: "${MARIN1_RUN_ID:?set the training run ID}"
[[ "$MARIN1_EVAL_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || exit 2
eval_env=${MARIN1_EVAL_ENV:-$MARIN1_RUN_ROOT/eval-env}
eval_python=${MARIN1_EVAL_PYTHON:-$eval_env/bin/python}
[[ -x "$eval_python" ]] || { echo 'Run MARIN1_STAGE=prepare-eval first' >&2; exit 2; }
case "$MARIN1_MODEL_SIZE" in
  130m) step=5120 ;; 300m) step=11520 ;; 520m) step=10240 ;; 1.2b) step=23040 ;; *) exit 2 ;;
esac
train_topology=${MARIN1_TRAIN_TOPOLOGY:-4n8g}
[[ "$train_topology" =~ ^[1-9][0-9]*n[1-9][0-9]*g$ ]] || exit 2
checkpoint=${MARIN1_EVAL_CHECKPOINT:-$MARIN1_RUN_ROOT/$MARIN1_RUN_ID/$train_topology/$MARIN1_VARIANT/full/$MARIN1_MODEL_SIZE/checkpoints/step-$step}
output="$MARIN1_RUN_ROOT/$MARIN1_RUN_ID/evaluations/$MARIN1_EVAL_ID/$MARIN1_VARIANT/$MARIN1_MODEL_SIZE"
export PYTHONPATH="$root"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export HF_HOME=${MARIN1_EVAL_CACHE:-$MARIN1_RUN_ROOT/eval-cache}
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE=${MARIN1_EVAL_HUB_CACHE:-$HF_HOME/hub}
export HF_HUB_OFFLINE=${MARIN1_EVAL_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${MARIN1_EVAL_OFFLINE:-1}
export HF_HUB_DISABLE_XET=1
mkdir -p "$HF_DATASETS_CACHE"
args=(--checkpoint "$checkpoint"
      --batch-size "${MARIN1_EVAL_BATCH_SIZE:-1}" --precision "${MARIN1_PRECISION:-bf16}")
if [[ -n "${MARIN1_EVAL_LIMIT:-}" ]]; then args+=(--limit "$MARIN1_EVAL_LIMIT"); fi
if [[ "${MARIN1_EVAL_ALLOW_PARTIAL:-0}" == 1 ]]; then args+=(--allow-partial); fi
if [[ "${MARIN1_STAGE:-eval}" == eval-queue ]]; then
  : "${MARIN1_EVAL_DATA_ROOT:?set the prepared offline evaluation bundle}"
  args+=(--nnodes "${MARIN1_EVAL_NNODES:-1}" --node-rank "${MARIN1_EVAL_NODE_RANK:-0}")
  if [[ -n "${MARIN1_EVAL_GPUS_PER_NODE:-}" ]]; then args+=(--gpus-per-node "$MARIN1_EVAL_GPUS_PER_NODE"); fi
  if [[ -n "${MARIN1_EVAL_QUEUE_PHASE:-}" ]]; then args+=(--queue-phase "$MARIN1_EVAL_QUEUE_PHASE"); fi
  exec "$eval_python" -m marin1.eval_queue "${args[@]}" --workers "${MARIN1_EVAL_GPU_COUNT:?set evaluation worker count}" --data-root "$MARIN1_EVAL_DATA_ROOT" --output "$output"
fi
args+=(--device "${MARIN1_EVAL_DEVICE:-cuda:0}")
if [[ "${MARIN1_STAGE:-eval}" == paloma ]]; then
  exec "$eval_python" -m marin1.eval_paloma "${args[@]}" --output "$output/paloma/report.json"
fi
: "${MARIN1_EVAL_DATA_ROOT:?set the prepared offline evaluation bundle}"
"$eval_python" -m marin1.evaluate "${args[@]}" --data-root "$MARIN1_EVAL_DATA_ROOT" --suite "${MARIN1_EVAL_SUITE:-all}" --output "$output"
if [[ "${MARIN1_STAGE:-eval}" == eval-all ]]; then
  if [[ -f "$output/paloma/report.json" ]]; then
    "$eval_python" - "$output" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); paloma=json.loads((root/'paloma/report.json').read_text())
reports=list(root.glob('*/EVALUATION_SUCCESS.json'))
assert reports and paloma['state']=='COMPLETE', 'existing Paloma result is not complete'
assert all(json.loads(p.read_text())['model']==paloma['model'] for p in reports), 'Paloma checkpoint differs'
PY
  else
    "$eval_python" -m marin1.eval_paloma "${args[@]}" --output "$output/paloma/report.json"
  fi
fi
