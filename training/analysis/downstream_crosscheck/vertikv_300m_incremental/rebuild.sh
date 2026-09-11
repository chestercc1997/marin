#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
SCORES=${MARIN_ROOT}/evaluation/results/vertikv_ours/eval_marin_core/300m_step11520/task_scores.csv
PALOMA_RESULT=$ROOT/results/vertikv_300m_paloma_c4_en.json
PALOMA_130_RESULT=$ROOT/../vertikv_130m_incremental/results/vertikv_130m_paloma_c4_en.json
SCORES_130=${MARIN_ROOT}/evaluation/results/vertikv_ours/eval_marin_core/130m_step5120/task_scores.csv

test -s "$SCORES"
test -s "$PALOMA_RESULT"
test -s "$SCORES_130"
test -s "$PALOMA_130_RESULT"
paloma_loss=$(
  "$PYTHON_BIN" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["paloma_c4_en_loss"])' \
    "$PALOMA_RESULT"
)
paloma_130_loss=$(
  "$PYTHON_BIN" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["paloma_c4_en_loss"])' \
    "$PALOMA_130_RESULT"
)

"$PYTHON_BIN" "$ROOT/build_four_figures.py" \
  --candidate-scores "$SCORES" \
  --candidate-label "VertiKV 300M" \
  --candidate-scale-millions 300 \
  --candidate-compute-pflop-days 0.2273859656651815 \
  --candidate-paloma-loss "$paloma_loss" \
  --additional-candidate-scores "$SCORES_130" \
  --additional-candidate-label "VertiKV 130M" \
  --additional-candidate-scale-millions 130 \
  --additional-candidate-compute-pflop-days 0.047766245069503784 \
  --additional-candidate-paloma-loss "$paloma_130_loss" \
  --baseline-tasks "$ROOT/data/baseline_task_values.csv" \
  --baseline-macros "$ROOT/data/baseline_macro_values.csv" \
  --baseline-loss "$ROOT/data/baseline_loss_scaling.json" \
  --output-dir "$ROOT/figures"

for stem in \
  01_official_task_scores_plus_candidate \
  02_score_minus_official_plus_candidate \
  03_loss_scaling_plus_candidate \
  04_downstream_crosscheck_plus_candidate; do
  test -s "$ROOT/figures/${stem}.png"
  test -s "$ROOT/figures/${stem}.pdf"
done
test -s "$ROOT/figures/candidate_incremental_values.csv"
test -s "$ROOT/figures/run_metadata.json"
