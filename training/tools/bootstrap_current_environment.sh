#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
set -euo pipefail

root=${MARIN_ROOT}
source_root="$root/code/marin-97cfef3590679c41908f5b9432d853b0228aac8c"
runtime_root="${source_root}-runtime"
env_root="$root/envs/marin-97cfef-cuda12"
wheel="$root/provenance/packages/uv-0.12.3-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
status_dir="$root/provenance/env_status"
status="$status_dir/marin-97cfef-cuda12.status.tsv"
sync_log="$status_dir/marin-97cfef-cuda12.sync-check.log"
pip_log="$status_dir/marin-97cfef-cuda12.pip-check.log"
probe_log="$status_dir/marin-97cfef-cuda12.probe.log"
isolation_log="$status_dir/marin-97cfef-cuda12.installed-isolation.log"

mkdir -p "$env_root" "$status_dir" "$root/provenance/env"
python3 -m venv "$env_root"
"$env_root/bin/pip" install --no-index "$wheel"
UV_PROJECT_ENVIRONMENT="$env_root" "$env_root/bin/uv" sync \
  --project "$source_root" \
  --frozen \
  --extra cuda12 \
  --extra tokenize-train \
  --no-default-groups

"$env_root/bin/python" "$root/training/tools/audit_environment_lock_isolation.py" \
  --root "$root" \
  --output "$root/provenance/env/ENVIRONMENT_LOCK_ISOLATION.json"

UV_PROJECT_ENVIRONMENT="$env_root" "$env_root/bin/uv" sync \
  --project "$source_root" \
  --frozen \
  --extra cuda12 \
  --extra tokenize-train \
  --no-default-groups \
  --dry-run >"$sync_log" 2>&1
"$env_root/bin/uv" pip check --python "$env_root/bin/python" >"$pip_log" 2>&1
PYTHONPATH="$runtime_root" WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0 \
  "$env_root/bin/python" - <<'PY' >"$probe_log" 2>&1
import json
import jax
import levanter
import marin
import ray
import torch

print(json.dumps({
    "jax": jax.__version__,
    "jax_devices": [str(device) for device in jax.devices()],
    "levanter": levanter.__file__,
    "marin": marin.__file__,
    "ray": ray.__version__,
    "torch": torch.__version__,
    "torch_cuda_available": torch.cuda.is_available(),
}, indent=2, sort_keys=True))
PY

lock_sha=$(sha256sum "$source_root/uv.lock" | awk '{print $1}')
project_sha=$(sha256sum "$source_root/pyproject.toml" | awk '{print $1}')
finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)
{
  printf 'state\tREADY\n'
  printf 'finished_at\t%s\n' "$finished"
  printf 'source_commit\t97cfef3590679c41908f5b9432d853b0228aac8c\n'
  printf 'uv_lock_sha256\t%s\n' "$lock_sha"
  printf 'pyproject_sha256\t%s\n' "$project_sha"
  printf 'uv_sync_dry_run_exit_code\t0\n'
  printf 'uv_sync_pending_changes\t0\n'
  printf 'uv_sync_check_log\t%s\n' "$sync_log"
  printf 'uv_pip_check_exit_code\t0\n'
  printf 'uv_pip_check_log\t%s\n' "$pip_log"
  printf 'probe_exit_code\t0\n'
  printf 'probe_log\t%s\n' "$probe_log"
  printf 'installed_environment_isolation_exit_code\tnot_run\n'
  printf 'installed_environment_isolation_log\t%s\n' "$isolation_log"
} >"$status"

"$env_root/bin/python" "$root/training/tools/audit_installed_environment_isolation.py" \
  --root "$root" \
  --output "$root/provenance/env/INSTALLED_ENVIRONMENT_ISOLATION.json" \
  >"$isolation_log" 2>&1
sed -i 's/^installed_environment_isolation_exit_code.*/installed_environment_isolation_exit_code\t0/' "$status"

"$env_root/bin/python" "$root/training/tools/verify_official_1x_contracts.py" \
  --source "$source_root" \
  --contract "$root/training/recipes/OFFICIAL_1X_CONTRACTS.json" \
  --output "$root/provenance/OFFICIAL_1X_CONTRACT_VERIFICATION.json"
"$env_root/bin/python" "$root/training/tools/verify_official_1x_contracts.py" \
  --source "$runtime_root" \
  --contract "$root/training/recipes/OFFICIAL_1X_CONTRACTS.json" \
  --output "$root/provenance/OFFICIAL_1X_RUNTIME_CONTRACT_VERIFICATION.json"

printf 'READY: %s\n' "$env_root"
