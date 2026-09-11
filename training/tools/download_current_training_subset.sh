#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

root=${MARIN_ROOT}
python="$root/envs/marin-97cfef-cuda12/bin/python"
downloader="$root/training/tools/download_pinned_hf_tree.py"
contract="$root/data/manifests/OFFICIAL_1P2B_1X_SUBSET.json"
quarantine="$root/tmp/invalid_training_downloads"
mkdir -p "$root/data/raw" "$root/provenance/downloads" "$quarantine"

download_component() {
  local component=$1
  local repo=$2
  local revision=$3
  local target=$4
  local tree=$5
  local tree_args=()
  if [[ -n "$tree" ]]; then
    tree_args=(--tree-cache "$root/data/manifests/$tree")
  fi
  "$python" "$downloader" \
    --repo-id "$repo" \
    --revision "$revision" \
    --local-dir "$root/data/raw/$target" \
    --manifest "$root/provenance/downloads/CURRENT_${component}.json" \
    --paths-subset-contract "$contract" \
    --subset-component "$component" \
    "${tree_args[@]}" \
    --invalid-quarantine-dir "$quarantine/$component" \
    --max-workers "${DOWNLOAD_WORKERS:-4}" \
    --skip-existing-sha256
}

download_component dclm_baseline mlfoundations/dclm-baseline-1.0 a3b142c \
  dclm_baseline_official_a3b142c dclm_baseline_official_a3b142c_tree.json
download_component starcoderdata bigcode/starcoderdata 9fc30b5 \
  starcoderdata_9fc30b5 starcoderdata_9fc30b5_tree.json
download_component proofpile_2 EleutherAI/proof-pile-2 901a927 \
  proof_pile_2_901a927 ""

"$python" "$root/training/tools/verify_official_1p2b_subset.py" \
  --root "$root" \
  --contract "$contract" \
  --output "$root/provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json"
