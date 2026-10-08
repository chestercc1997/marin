#!/usr/bin/env bash
set -euo pipefail
marin_code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$marin_code_root"
sha256sum -c MANIFEST.sha256
export PYTHONPATH="$marin_code_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "${MARIN1_TRAIN_PYTHON:-python3}" -m marin1.launch "$@"
