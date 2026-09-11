#!/usr/bin/env bash

# Resolve defaults from this script, independent of the caller working directory.
MARIN_ROOT=${MARIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
source "$MARIN_ROOT/training/tools/workspace_paths.sh"
# Build the frozen Marin CUDA 12 environment on one V100 node.
# Default mode is read-only. Pass --execute only after the node's NVIDIA driver
# audit is READY. The script never installs or changes the host driver.

set -euo pipefail

mode=plan
node_alias=
expected_driver_version=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --plan)
      mode=plan
      ;;
    --execute)
      mode=execute
      ;;
    --node-alias)
      shift
      if [ "$#" -eq 0 ]; then
        printf 'ERROR: --node-alias requires a value\n' >&2
        exit 2
      fi
      node_alias=$1
      ;;
    --expected-driver-version)
      shift
      if [ "$#" -eq 0 ]; then
        printf 'ERROR: --expected-driver-version requires a value\n' >&2
        exit 2
      fi
      expected_driver_version=$1
      ;;
    *)
      printf 'usage: %s [--plan|--execute] --node-alias zju-kXX --expected-driver-version x.y.z\n' "$0" >&2
      exit 2
      ;;
  esac
  shift
done
case "$node_alias" in
  ''|zju-k39|zju-k42|zju-k51|zju-k53)
    ;;
  *)
    printf 'ERROR: unsupported --node-alias %s\n' "$node_alias" >&2
    exit 2
    ;;
esac
if [ "$mode" = execute ] && [ -z "$node_alias" ]; then
  printf 'ERROR: --execute requires an explicit --node-alias\n' >&2
  exit 2
fi
if [[ ! "$expected_driver_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  printf 'ERROR: --expected-driver-version must be an exact x.y.z version\n' >&2
  exit 2
fi

root="$MARIN_ROOT"
source_root="$root/code/marin-97cfef3590679c41908f5b9432d853b0228aac8c"
runtime_root="${source_root}-runtime"
env_root="$root/envs/marin-v100-jax052"
wheel="$root/provenance/packages/uv-0.12.3-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
lm_eval_commit=0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c
lm_eval_seed="$root/provenance/packages/lm-eval-${lm_eval_commit}.git"
uv_root="$root/tools/uv-0.12.3"
uv_bin="$uv_root/uv"
python_root="$root/tools/uv-python"
uv_cache="$root/.cache/uv-v100"
status_dir="$root/provenance/env_status/v100"
runtime_manifest="$root/training/manifests/V100_RUNTIME_TREE_MANIFEST.json"
runtime_verifier="$root/training/tools/verify_v100_runtime_tree.py"
host=$(hostname)
status="$status_dir/${node_alias:-UNRESOLVED_NODE_ALIAS}.json"
expected_lock=9b1bdb880eac658540d8b09f0a5c9ba29992ad5afbe67446ed90d6406f0d088c
expected_project=aa113c1940e36ab4a6db56c96bf51dbc8ac68352ada908086dd815ebc19786d2
expected_uv_wheel=1482d1462b1aecd18ee33627363fe1c63d6a194f12d40d37efc446d9e0d800a1
expected_runtime_manifest=8c58c51e79dff5e9cad6acd6a1e9f70874c06922f1f12b82c7f2b343539874cc
expected_runtime_tree=1b31c4351f06864cc43686d54afbf1986131a542fc6063be33ccef22c5126626

printf 'mode=%s\nnode_alias=%s\nhostname=%s\nexpected_driver_version=%s\nroot=%s\nenvironment=%s\nsource=%s\nruntime=%s\n' \
  "$mode" "${node_alias:-UNRESOLVED}" "$host" "$expected_driver_version" \
  "$root" "$env_root" "$source_root" "$runtime_root"

for required in \
  "$source_root/uv.lock" \
  "$source_root/pyproject.toml" \
  "$runtime_root" \
  "$runtime_manifest" \
  "$runtime_verifier" \
  "$wheel"; do
  if [ ! -e "$required" ]; then
    printf 'MISSING: %s\n' "$required" >&2
    exit 1
  fi
done

actual_lock=$(sha256sum "$source_root/uv.lock" | awk '{print $1}')
actual_project=$(sha256sum "$source_root/pyproject.toml" | awk '{print $1}')
actual_uv_wheel=$(sha256sum "$wheel" | awk '{print $1}')
actual_runtime_manifest=$(sha256sum "$runtime_manifest" | awk '{print $1}')
[ "$actual_lock" = "$expected_lock" ] || { printf 'uv.lock hash mismatch\n' >&2; exit 1; }
[ "$actual_project" = "$expected_project" ] || { printf 'pyproject.toml hash mismatch\n' >&2; exit 1; }
[ "$actual_uv_wheel" = "$expected_uv_wheel" ] || { printf 'uv wheel hash mismatch\n' >&2; exit 1; }
[ "$actual_runtime_manifest" = "$expected_runtime_manifest" ] || {
  printf 'runtime tree manifest hash mismatch\n' >&2
  exit 1
}

if ! command -v python3 >/dev/null 2>&1; then
  printf 'MISSING: bootstrap python3\n' >&2
  exit 1
fi
python3 "$runtime_verifier" \
  --root "$runtime_root" \
  --manifest "$runtime_manifest" \
  --verify >/dev/null
if [ -d "$lm_eval_seed" ]; then
  git -C "$lm_eval_seed" cat-file -e "${lm_eval_commit}^{commit}" || {
    printf 'ERROR: local lm-eval seed does not contain commit %s\n' "$lm_eval_commit" >&2
    exit 1
  }
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf 'MISSING: nvidia-smi\n' >&2
  exit 1
fi
if lsmod | grep -q '^nouveau '; then
  printf 'ERROR: Nouveau is loaded; proprietary NVIDIA driver gate is not READY\n' >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv,noheader
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$gpu_count" -ge 4 ] || { printf 'only %s GPUs are visible\n' "$gpu_count" >&2; exit 1; }
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -Fv 'Tesla V100' >/dev/null; then
  printf 'ERROR: at least one visible GPU is not a Tesla V100\n' >&2
  exit 1
fi
driver_major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | cut -d. -f1)
[ "$driver_major" -ge 550 ] || { printf 'NVIDIA driver major=%s, expected >=550\n' "$driver_major" >&2; exit 1; }
actual_driver_versions=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk '{$1=$1; print}' | sort -u)
if [ "$(printf '%s\n' "$actual_driver_versions" | wc -l)" -ne 1 ] || \
   [ "$actual_driver_versions" != "$expected_driver_version" ]; then
  printf 'ERROR: NVIDIA runtime versions=%s, expected exact %s\n' \
    "$actual_driver_versions" "$expected_driver_version" >&2
  exit 1
fi

if [ "$mode" = plan ]; then
  printf 'managed_python=3.12.13\nmanaged_python_root=%s\nuv_binary=%s\n' "$python_root" "$uv_bin"
  printf 'PLAN_READY: no files were changed\n'
  exit 0
fi

mkdir -p "$uv_root" "$python_root" "$uv_cache" "$status_dir"
if [ ! -x "$uv_bin" ]; then
  python3 - "$wheel" "$uv_bin" <<'PY'
import os
import shutil
import sys
import zipfile

wheel, destination = sys.argv[1:]
with zipfile.ZipFile(wheel) as archive:
    with archive.open("uv-0.12.3.data/scripts/uv") as source, open(destination + ".partial", "xb") as output:
        shutil.copyfileobj(source, output)
os.chmod(destination + ".partial", 0o755)
os.replace(destination + ".partial", destination)
PY
fi
uv_version=$("$uv_bin" --version | awk '{print $1 " " $2}')
[ "$uv_version" = 'uv 0.12.3' ] || {
  printf 'ERROR: uv version=%s, expected uv 0.12.3\n' "$uv_version" >&2
  exit 1
}
printf '%s\n' "$uv_version"

UV_CACHE_DIR="$uv_cache" "$uv_bin" python install 3.12.13 \
  --install-dir "$python_root" \
  --no-bin

# The lock pins the upstream Git URL and exact commit. Seed that URL from a
# verified local bare repository so every node resolves the same commit without
# repeatedly depending on a large GitHub fetch. These settings apply only to
# this bootstrap process; no global or repository Git configuration is changed.
if [ -d "$lm_eval_seed" ]; then
  export GIT_CONFIG_COUNT=2
  export GIT_CONFIG_KEY_0=protocol.file.allow
  export GIT_CONFIG_VALUE_0=always
  export GIT_CONFIG_KEY_1="url.file://${lm_eval_seed}.insteadOf"
  export GIT_CONFIG_VALUE_1=https://github.com/stanford-crfm/lm-evaluation-harness.git
fi

if [ ! -e "$env_root" ]; then
  UV_CACHE_DIR="$uv_cache" UV_PYTHON_INSTALL_DIR="$python_root" \
    "$uv_bin" venv "$env_root" --python 3.12.13 --managed-python --no-python-downloads
elif [ ! -x "$env_root/bin/python" ] || \
     [ "$("$env_root/bin/python" -c 'import platform; print(platform.python_version())' 2>/dev/null || true)" != 3.12.13 ]; then
  printf 'ERROR: refusing to overwrite incompatible existing environment: %s\n' "$env_root" >&2
  exit 1
else
  printf 'RESUME: compatible existing environment %s\n' "$env_root"
fi

UV_CACHE_DIR="$uv_cache" UV_PYTHON_INSTALL_DIR="$python_root" \
UV_PROJECT_ENVIRONMENT="$env_root" "$uv_bin" sync \
  --project "$source_root" \
  --frozen \
  --extra cuda12 \
  --extra tokenize-train \
  --no-default-groups
UV_CACHE_DIR="$uv_cache" UV_PYTHON_INSTALL_DIR="$python_root" \
UV_PROJECT_ENVIRONMENT="$env_root" "$uv_bin" sync \
  --project "$source_root" \
  --frozen \
  --extra cuda12 \
  --extra tokenize-train \
  --no-default-groups \
  --dry-run
UV_CACHE_DIR="$uv_cache" "$uv_bin" pip check --python "$env_root/bin/python"

PYTHONPATH="$runtime_root" CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda WANDB_MODE=disabled \
  "$env_root/bin/python" - \
    "$status" "$expected_lock" "$expected_project" "$node_alias" \
    "$expected_runtime_manifest" "$expected_runtime_tree" "$expected_driver_version" <<'PY'
import importlib.metadata
import json
import os
import platform
import socket
import sys
from pathlib import Path

import jax

status_path = Path(sys.argv[1])
expected = {
    "jax": "0.5.2",
    "jaxlib": "0.5.1",
    "jax-cuda12-pjrt": "0.5.1",
    "jax-cuda12-plugin": "0.5.1",
    "nvidia-cudnn-cu12": "9.5.1.17",
    "nvidia-nccl-cu12": "2.26.2",
    "ray": "2.45.0",
    "levanter": "1.2.dev1437",
    "haliax": "1.4.dev378",
}
actual = {name: importlib.metadata.version(name) for name in expected}
failures = [f"{name}={actual[name]}, expected {version}" for name, version in expected.items() if actual[name] != version]
devices = jax.devices()
if len(devices) != 1 or devices[0].platform != "gpu":
    failures.append(f"single-GPU JAX probe returned {devices!r}")
record = {
    "state": "READY" if not failures else "ERROR",
    "alias": sys.argv[4],
    "hostname": socket.gethostname(),
    "python": platform.python_version(),
    "packages": actual,
    "jax_devices": [str(device) for device in devices],
    "uv_lock_sha256": sys.argv[2],
    "pyproject_sha256": sys.argv[3],
    "runtime_tree_manifest_sha256": sys.argv[5],
    "runtime_tree_sha256": sys.argv[6],
    "nvidia_driver_version": sys.argv[7],
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "failures": failures,
}
temporary = status_path.with_suffix(".json.partial")
temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
os.replace(temporary, status_path)
print(json.dumps(record, indent=2, sort_keys=True))
if failures:
    raise SystemExit(1)
PY

printf 'READY: %s\n' "$env_root"
