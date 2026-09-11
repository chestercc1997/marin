#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

root="$MARIN_ROOT"
exec "$root/envs/eval-data-download/bin/python" \
  "$root/evaluation/tools/download_exact_hf_snapshot.py" \
  --cache "$root/data/evaluation/hf_cache" \
  --repo-id Idavidrein/gpqa \
  --requested-revision 90b8e5b \
  --expected-commit 90b8e5be2b1d3d2dbfe016cdab47981150600c4a \
  --required-glob gpqa_diamond.csv \
  --required-glob gpqa_experts.csv \
  --required-glob gpqa_extended.csv \
  --manifest "$root/provenance/evaluation/GPQA_OFFICIAL_DOWNLOAD.json"
