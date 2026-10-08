#!/usr/bin/env bash
set -euo pipefail
marin_code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$marin_code_root"
export PYTHONPATH="$marin_code_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MARIN1_STAGE=${MARIN1_STAGE:-preflight}
case "$MARIN1_STAGE" in
  full|after-train)
    exec "${MARIN1_TRAIN_PYTHON:-python3}" -m marin1.pipeline ;;
  preflight|smoke10|smoke100)
    exec "${MARIN1_TRAIN_PYTHON:-python3}" "$marin_code_root/paper_tools/paper_run.py" --code-root "$marin_code_root" ;;
  prepare-eval)
    exec bash "$marin_code_root/jobs/04_prepare_eval.sh" ;;
  eval|paloma|eval-all|eval-queue)
    exec bash "$marin_code_root/jobs/05_eval.sh" ;;
  *) echo "Unknown MARIN1_STAGE" >&2; exit 2 ;;
esac
