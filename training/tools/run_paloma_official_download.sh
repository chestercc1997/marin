#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

root=${MARIN_ROOT}
python_bin="$root/envs/eval-data-download/bin/python"
target="$root/data/raw/paloma_65cd6fc"
manifest="$root/data/manifests/paloma_65cd6fc.json"
log="$root/provenance/downloads/paloma_65cd6fc.log"
pid_file="$root/provenance/downloads/paloma_65cd6fc.pid"
status_file="$root/provenance/downloads/paloma_65cd6fc.status.tsv"
snapshot_manifest="$root/provenance/evaluation/PALOMA_OFFICIAL_DOWNLOAD.json"

mkdir -p "$target" "$(dirname "$manifest")" "$(dirname "$log")"

if [[ -z "${HF_TOKEN:-}" ]]; then
  {
    printf 'state\tBLOCKED_OFFICIAL_ACCESS\n'
    printf 'checked_at\t%s\n' "$(date -u +%FT%TZ)"
    printf 'repo_id\tallenai/paloma\n'
    printf 'revision\t65cd6fc59dba021b21db414fa5e8d7765ffbe5e6\n'
    printf 'reason\tHF_TOKEN with accepted allenai/paloma access is absent\n'
  } > "$status_file"
  exit 24
fi

if [[ -s "$pid_file" ]]; then
  old_pid=$(tr -cd '0-9' < "$pid_file")
  if [[ -n "$old_pid" ]] && [[ "$old_pid" != "$$" ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "Paloma downloader already active at PID $old_pid" >&2
    exit 23
  fi
fi

printf '%s\n' "$$" > "$pid_file"
started_at=$(date -u +%FT%TZ)
{
  printf 'state\tRUNNING_OFFICIAL_AUTHENTICATED\n'
  printf 'started_at\t%s\n' "$started_at"
  printf 'repo_id\tallenai/paloma\n'
  printf 'revision\t65cd6fc59dba021b21db414fa5e8d7765ffbe5e6\n'
  printf 'storage_policy\texact HF cache snapshot plus zero-copy raw view\n'
} > "$status_file"

set +e
"$python_bin" "$root/evaluation/tools/download_exact_hf_snapshot.py" \
  --cache "$root/data/evaluation/hf_cache" \
  --repo-id allenai/paloma \
  --requested-revision 65cd6fc \
  --expected-commit 65cd6fc59dba021b21db414fa5e8d7765ffbe5e6 \
  --required-glob '4chan_meta_sep/val/val*.jsonl.gz' \
  --required-glob 'c4_100_domains/val/val*.jsonl.gz' \
  --required-glob 'c4_en/val/val*.jsonl.gz' \
  --required-glob 'dolma-v1_5/val/val*.jsonl.gz' \
  --required-glob 'dolma_100_programing_languages/val/val*.jsonl.gz' \
  --required-glob 'dolma_100_subreddits/val/val*.jsonl.gz' \
  --required-glob 'falcon-refinedweb/val/val*.jsonl.gz' \
  --required-glob 'gab/val/val*.jsonl.gz' \
  --required-glob 'm2d2_s2orc_unsplit/val/val*.jsonl.gz' \
  --required-glob 'm2d2_wikipedia_unsplit/val/val*.jsonl.gz' \
  --required-glob 'manosphere_meta_sep/val/val*.jsonl.gz' \
  --required-glob 'mc4/val/val*.jsonl.gz' \
  --required-glob 'ptb/val/val*.jsonl.gz' \
  --required-glob 'redpajama/val/val*.jsonl.gz' \
  --required-glob 'twitterAAE_HELM_fixed/val/val*.jsonl.gz' \
  --required-glob 'wikitext_103/val/val*.jsonl.gz' \
  --manifest "$snapshot_manifest" >> "$log" 2>&1
rc=$?
if [[ "$rc" -eq 0 ]]; then
  "$python_bin" "$root/training/tools/materialize_exact_hf_snapshot_view.py" \
    --cache "$root/data/evaluation/hf_cache" \
    --repo-id allenai/paloma \
    --requested-revision 65cd6fc \
    --expected-commit 65cd6fc59dba021b21db414fa5e8d7765ffbe5e6 \
    --required-glob '4chan_meta_sep/val/val*.jsonl.gz' \
    --required-glob 'c4_100_domains/val/val*.jsonl.gz' \
    --required-glob 'c4_en/val/val*.jsonl.gz' \
    --required-glob 'dolma-v1_5/val/val*.jsonl.gz' \
    --required-glob 'dolma_100_programing_languages/val/val*.jsonl.gz' \
    --required-glob 'dolma_100_subreddits/val/val*.jsonl.gz' \
    --required-glob 'falcon-refinedweb/val/val*.jsonl.gz' \
    --required-glob 'gab/val/val*.jsonl.gz' \
    --required-glob 'm2d2_s2orc_unsplit/val/val*.jsonl.gz' \
    --required-glob 'm2d2_wikipedia_unsplit/val/val*.jsonl.gz' \
    --required-glob 'manosphere_meta_sep/val/val*.jsonl.gz' \
    --required-glob 'mc4/val/val*.jsonl.gz' \
    --required-glob 'ptb/val/val*.jsonl.gz' \
    --required-glob 'redpajama/val/val*.jsonl.gz' \
    --required-glob 'twitterAAE_HELM_fixed/val/val*.jsonl.gz' \
    --required-glob 'wikitext_103/val/val*.jsonl.gz' \
    --target "$target" \
    --manifest "$manifest" >> "$log" 2>&1
  rc=$?
fi
set -e

finished_at=$(date -u +%FT%TZ)
if [[ "$rc" -eq 0 ]]; then state=READY; else state=ERROR; fi
{
  printf 'state\t%s\n' "$state"
  printf 'started_at\t%s\n' "$started_at"
  printf 'finished_at\t%s\n' "$finished_at"
  printf 'exit_code\t%s\n' "$rc"
  printf 'repo_id\tallenai/paloma\n'
  printf 'revision\t65cd6fc59dba021b21db414fa5e8d7765ffbe5e6\n'
  printf 'manifest\t%s\n' "$manifest"
  printf 'log\t%s\n' "$log"
} > "$status_file"
exit "$rc"
