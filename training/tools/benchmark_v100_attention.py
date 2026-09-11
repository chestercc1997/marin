#!/usr/bin/env python3
"""Benchmark Levanter's V100-compatible JAX Flash attention against vanilla.

Default invocation prints the benchmark contract only. ``--execute`` requires
one Ray-unmanaged visible V100 and runs forward/backward at the official 130M
shape (sequence 4096, 8 heads, head dimension 64).
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path


ROOT = Path(os.environ.get("MARIN_ROOT", str(repo_path(''))))
SOURCE = ROOT / "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime"
DEFAULT_OUTPUT = ROOT / "provenance/v100/V100_ATTENTION_BENCHMARK.json"
NODE_ALIASES = ("zju-k39", "zju-k42", "zju-k51", "zju-k53")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--blocks", type=int, nargs="+", choices=(256, 512, 1024), default=(256, 512, 1024))
    parser.add_argument("--node-alias", choices=NODE_ALIASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 3:
        parser.error("--warmup must be >=1 and --iterations must be >=3")
    if args.execute and args.node_alias is None:
        parser.error("--execute requires an explicit --node-alias")
    if args.execute and args.node_alias != "zju-k39" and args.output == DEFAULT_OUTPUT:
        parser.error("non-coordinator probes require an explicit --output so they cannot replace the zju-k39 acceptance record")
    return args


def _gpu_record() -> dict[str, str]:
    visible = [value for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value]
    if len(visible) != 1:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to exactly one V100 before --execute")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            visible[0],
            "--query-gpu=name,uuid,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    values = [value.strip() for value in completed.stdout.strip().split(",")]
    if len(values) != 5 or "Tesla V100" not in values[0] or values[4] != "7.0":
        raise RuntimeError(f"expected one compute-capability 7.0 Tesla V100, got {completed.stdout.strip()!r}")
    return dict(zip(("name", "uuid", "driver", "memory_mib", "compute_capability"), values, strict=True))


def main() -> int:
    args = _args()
    contract = {
        "state": "PLAN_READY" if not args.execute else "RUNNING",
        "shape": {"batch": args.batch, "sequence": 4096, "heads": 8, "head_dimension": 64},
        "dtype": "float16",
        "operation": "causal attention forward+backward",
        "training_mode": True,
        "timing_synchronization": "loss_and_all_qkv_gradients_block_until_ready",
        "backends": ["vanilla", *[f"jax_flash_{block}" for block in args.blocks]],
        "warmup": args.warmup,
        "iterations": args.iterations,
        "output": str(args.output.resolve()),
    }
    if not args.execute:
        print(json.dumps(contract, indent=2, sort_keys=True))
        return 0

    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["WANDB_MODE"] = "disabled"
    import sys

    sys.path.insert(0, str(SOURCE))
    import haliax as hax
    import jax
    import jax.numpy as jnp
    from levanter.layers.attention import AttentionBackend, AttentionMask, dot_product_attention

    gpu = _gpu_record()
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError(f"expected exactly one JAX GPU, got {jax.devices()!r}")

    Batch = hax.Axis("batch", args.batch)
    QPos = hax.Axis("position", 4096)
    KPos = hax.Axis("key_position", 4096)
    Heads = hax.Axis("heads", 8)
    HeadSize = hax.Axis("head_size", 64)
    key_q, key_k, key_v = jax.random.split(jax.random.PRNGKey(0), 3)
    shape = (args.batch, 4096, 8, 64)
    q = hax.named(jax.random.normal(key_q, shape, dtype=jnp.float16), (Batch, QPos, Heads, HeadSize))
    k = hax.named(jax.random.normal(key_k, shape, dtype=jnp.float16), (Batch, KPos, Heads, HeadSize))
    v = hax.named(jax.random.normal(key_v, shape, dtype=jnp.float16), (Batch, KPos, Heads, HeadSize))
    mask = AttentionMask.causal()

    def build(backend, block_size):
        def loss_fn(q_value, k_value, v_value):
            output = dot_product_attention(
                QPos,
                KPos,
                HeadSize,
                q_value,
                k_value,
                v_value,
                mask=mask,
                # Match the proposed p=f32,c=f16 130M model path. The scalar
                # comparison loss below is still accumulated in FP32.
                attention_dtype=jnp.float16,
                attn_backend=backend,
                flash_block_size=block_size,
                inference=False,
            )
            return jnp.mean(jnp.square(output.array.astype(jnp.float32)))

        return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2)))

    definitions = [("vanilla", AttentionBackend.VANILLA, None)] + [
        (f"jax_flash_{block}", AttentionBackend.JAX_FLASH, block) for block in args.blocks
    ]
    results = {}
    reference_loss = None

    def wait_for_forward_and_backward(value, gradients):
        value.block_until_ready()
        for gradient in gradients:
            gradient.array.block_until_ready()

    for name, backend, block in definitions:
        function = build(backend, block)
        for _ in range(args.warmup):
            value, gradients = function(q, k, v)
            wait_for_forward_and_backward(value, gradients)
        timings = []
        for _ in range(args.iterations):
            started = time.perf_counter()
            value, gradients = function(q, k, v)
            wait_for_forward_and_backward(value, gradients)
            timings.append(time.perf_counter() - started)
        loss = float(value)
        finite = bool(jnp.isfinite(value)) and all(bool(jnp.all(jnp.isfinite(gradient.array))) for gradient in gradients)
        if reference_loss is None:
            reference_loss = loss
        results[name] = {
            "loss": loss,
            "loss_abs_difference_from_vanilla": abs(loss - reference_loss),
            "finite_loss_and_gradients": finite,
            "median_seconds": statistics.median(timings),
            "minimum_seconds": min(timings),
            "iterations_seconds": timings,
        }

    valid_flash = {
        name: value
        for name, value in results.items()
        if name.startswith("jax_flash_")
        and value["finite_loss_and_gradients"]
        and value["loss_abs_difference_from_vanilla"] <= max(1e-4, abs(reference_loss) * 5e-3)
    }
    acceptable = {}
    if results["vanilla"]["finite_loss_and_gradients"]:
        acceptable["vanilla"] = results["vanilla"]
    acceptable.update(valid_flash)
    state = "READY" if acceptable else "ERROR_NO_ACCEPTABLE_ATTENTION_BACKEND"
    selected = min(acceptable, key=lambda name: acceptable[name]["median_seconds"]) if acceptable else None
    source_commit = (SOURCE / "PINNED_COMMIT").read_text().strip()
    runtime_manifest = ROOT / "training/manifests/V100_RUNTIME_TREE_MANIFEST.json"
    output = {
        **contract,
        "schema_version": 1,
        "state": state,
        "alias": args.node_alias,
        "host": platform.node(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jax_devices": [str(device) for device in jax.devices()],
        "gpu": gpu,
        "results": results,
        "acceptable_backends": sorted(acceptable),
        "flash_supported": bool(valid_flash),
        "selected_backend": selected,
        "source_commit": source_commit,
        "runtime_tree_manifest_sha256": _sha256_file(runtime_manifest),
    }
    _atomic_json(args.output, output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if state == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
