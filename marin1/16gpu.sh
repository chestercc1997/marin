#!/usr/bin/env bash
set -euo pipefail
marin_code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$marin_code_root"
sha256sum --quiet -c MANIFEST.sha256
export PYTHONPATH="$marin_code_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then
    exec "${MARIN1_BASE_PYTHON:-python3}" -m marin1.baseline1x "$@"
  fi
done
marin_launch_log=$("${MARIN1_BASE_PYTHON:-python3}" -m marin1.baseline1x "$@" --log-path)
"${MARIN1_BASE_PYTHON:-python3}" -m marin1.baseline1x "$@" 2>&1 | tee -a "$marin_launch_log"
