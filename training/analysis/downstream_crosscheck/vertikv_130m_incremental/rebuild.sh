#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
PALOMA_RESULT="$ROOT/results/vertikv_130m_paloma_c4_en.json"

args=(
  --candidate-label "VertiKV 130M"
  --candidate-scale-millions 130
  # Both runs use 2,684,354,560 tokens.  Preserve the source plot's 130M
  # coordinate and adjust only for VertiKV's 525,376 added parameters:
  # 0.04758 * (134,217,728 + 525,376) / 134,217,728.
  --candidate-compute-pflop-days 0.047766245069503784
  --output-dir "$ROOT/figures"
)

if [[ -s "$PALOMA_RESULT" ]]; then
  paloma_loss=$(
    "$PYTHON_BIN" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["paloma_c4_en_loss"])' \
      "$PALOMA_RESULT"
  )
  args+=(--candidate-paloma-loss "$paloma_loss")
fi

"$PYTHON_BIN" "$ROOT/build_four_figures.py" "${args[@]}"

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
