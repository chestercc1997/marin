#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
# Resume the exact pinned three-component dataset download after a gated-Hub
# failure. Default mode is read-only. Never pass a Hugging Face token as an
# argument; --execute reads it only from HF_TOKEN.

set -euo pipefail

mode=plan
terms_confirmed=false
for argument in "$@"; do
  case "$argument" in
    --plan)
      mode=plan
      ;;
    --execute)
      mode=execute
      ;;
    --confirm-starcoder-terms-accepted)
      terms_confirmed=true
      ;;
    *)
      printf 'usage: %s [--plan|--execute --confirm-starcoder-terms-accepted]\n' "$0" >&2
      exit 2
      ;;
  esac
done

root="$MARIN_ROOT"
downloader="$root/training/tools/download_pinned_hf_tree.py"
subset="$root/data/manifests/OFFICIAL_1P2B_1X_SUBSET.json"

printf 'mode=%s\n' "$mode"
printf 'root=%s\n' "$root"
printf 'sequence=dclm_baseline,starcoderdata,proofpile_2,strict_subset_verification,refresh_training_gate\n'
printf 'hf_token=%s\n' "$([ -n "${HF_TOKEN:-}" ] && printf PRESENT || printf MISSING)"
printf 'starcoder_terms_confirmation=%s\n' "$terms_confirmed"

if [ "$mode" = plan ]; then
  printf 'PLAN_READY: no downloads or files were changed\n'
  exit 0
fi
if [ "$terms_confirmed" != true ]; then
  printf 'ERROR: --execute requires --confirm-starcoder-terms-accepted\n' >&2
  exit 2
fi
if [ -z "${HF_TOKEN:-}" ]; then
  printf 'ERROR: HF_TOKEN is missing; enter it only in the interactive shell environment\n' >&2
  exit 2
fi
if command -v tmux >/dev/null 2>&1 && tmux list-panes -t marin_data_download -F '#{pane_dead}' 2>/dev/null \
  | grep -qx '0'; then
  printf 'ERROR: marin_data_download tmux pane is still active; refusing concurrent download\n' >&2
  exit 3
fi
if ! command -v flock >/dev/null 2>&1; then
  printf 'ERROR: flock is required to prevent concurrent official-data downloads\n' >&2
  exit 3
fi
mkdir -p "$root/tmp"
download_lock="$root/tmp/official_data_download.lock"
exec 9>"$download_lock"
if ! flock -n 9; then
  printf 'ERROR: another official-data download holds %s\n' "$download_lock" >&2
  exit 3
fi

mkdir -p \
  "$root/data/raw" \
  "$root/provenance/downloads" \
  "$root/tmp/invalid_training_downloads/dclm_baseline" \
  "$root/tmp/invalid_training_downloads/starcoderdata" \
  "$root/tmp/invalid_training_downloads/proofpile_2"

python3 "$downloader" \
  --repo-id mlfoundations/dclm-baseline-1.0 \
  --revision a3b142c \
  --local-dir "$root/data/raw/dclm_baseline_official_a3b142c" \
  --manifest "$root/provenance/downloads/CURRENT_dclm_baseline.json" \
  --paths-subset-contract "$subset" \
  --subset-component dclm_baseline \
  --tree-cache "$root/data/manifests/dclm_baseline_official_a3b142c_tree.json" \
  --invalid-quarantine-dir "$root/tmp/invalid_training_downloads/dclm_baseline" \
  --max-workers 4 \
  --skip-existing-sha256

python3 "$downloader" \
  --repo-id bigcode/starcoderdata \
  --revision 9fc30b5 \
  --local-dir "$root/data/raw/starcoderdata_9fc30b5" \
  --manifest "$root/provenance/downloads/CURRENT_starcoderdata.json" \
  --paths-subset-contract "$subset" \
  --subset-component starcoderdata \
  --tree-cache "$root/data/manifests/starcoderdata_9fc30b5_tree.json" \
  --invalid-quarantine-dir "$root/tmp/invalid_training_downloads/starcoderdata" \
  --max-workers 4 \
  --skip-existing-sha256

python3 "$downloader" \
  --repo-id EleutherAI/proof-pile-2 \
  --revision 901a927 \
  --local-dir "$root/data/raw/proof_pile_2_901a927" \
  --manifest "$root/provenance/downloads/CURRENT_proofpile_2.json" \
  --paths-subset-contract "$subset" \
  --subset-component proofpile_2 \
  --invalid-quarantine-dir "$root/tmp/invalid_training_downloads/proofpile_2" \
  --max-workers 4 \
  --skip-existing-sha256

python3 "$root/training/tools/verify_official_1p2b_subset.py" \
  --root "$root" \
  --contract "$subset" \
  --output "$root/provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"

set +e
python3 "$root/training/tools/refresh_training_data_gate.py" \
  --root "$root" \
  --gate "$root/data/manifests/TRAINING_DATA_GATE_20260810.json"
gate_status=$?
set -e
if [ "$gate_status" -ne 0 ] && [ "$gate_status" -ne 2 ]; then
  printf 'ERROR: training-data gate refresh failed with status %s\n' "$gate_status" >&2
  exit "$gate_status"
fi

printf 'READY: all three pinned raw components passed; refreshed training gate may remain blocked until tokenization\n'
