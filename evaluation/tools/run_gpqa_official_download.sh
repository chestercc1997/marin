#!/usr/bin/env bash
set -euo pipefail

root=.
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
