#!/usr/bin/env python3
"""Convert completed Marin/Levanter Zarr caches to raw uint32 files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


COMPONENT_PREFIXES = {
    "dclm_baseline": "dclm_baseline-",
    "starcoderdata": "starcoderdata-",
    "proofpile_2": "proofpile_2-",
}


@dataclass(frozen=True)
class SourceInfo:
    name: str
    source: Path
    data: object
    row_count: int
    token_count: int
    source_dtype: str


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def open_tensorstore(path: Path):
    try:
        import tensorstore as ts
    except ImportError as error:
        raise RuntimeError("install the conversion extra: pip install -e '.[convert]'") from error
    return ts.open(
        {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(path)}}
    ).result()


def find_component(source_root: Path, prefix: str) -> Path:
    matches = sorted(path for path in source_root.glob(prefix + "*") if path.is_dir())
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {prefix}* directory under {source_root}, got {matches}")
    return matches[0]


def inspect_component(name: str, source: Path, *, vocab_size: int) -> SourceInfo:
    input_ids = source / "train/input_ids"
    ledger_path = source / "train/shard_ledger.json"
    if not ledger_path.is_file():
        raise RuntimeError(f"missing completed shard ledger: {ledger_path}")
    ledger = json.loads(ledger_path.read_text())
    if ledger.get("is_finished") is not True:
        raise RuntimeError(f"token cache is not finished: {ledger_path}")
    tokenizer = ledger.get("metadata", {}).get("preprocessor_metadata", {})
    expected_tokenizer = {
        "vocab_size": vocab_size,
        "append_bos": False,
        "append_eos": True,
    }
    actual_tokenizer = {key: tokenizer.get(key) for key in expected_tokenizer}
    if actual_tokenizer != expected_tokenizer:
        raise RuntimeError(
            f"tokenizer contract mismatch for {source.name}: "
            f"expected={expected_tokenizer} actual={actual_tokenizer}"
        )
    offsets = open_tensorstore(input_ids / "offsets")
    data = open_tensorstore(input_ids / "data")
    row_count = int(offsets[0].read().result())
    if row_count != int(ledger["total_num_rows"]):
        raise RuntimeError(
            f"row count mismatch for {source.name}: store={row_count} ledger={ledger['total_num_rows']}"
        )
    token_count = int(offsets[row_count].read().result())
    if row_count < 1 or token_count < 1:
        raise RuntimeError(f"empty token cache: {source}")
    return SourceInfo(
        name=name,
        source=source,
        data=data,
        row_count=row_count,
        token_count=token_count,
        source_dtype=data.dtype.name,
    )


def completion_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".complete.json")


def completed_output(info: SourceInfo, output: Path, *, vocab_size: int) -> dict | None:
    marker = completion_path(output)
    if not output.exists() and not marker.exists():
        return None
    if not output.is_file() or not marker.is_file():
        raise RuntimeError(f"incomplete prior conversion; remove it or use --overwrite: {output}")
    payload = json.loads(marker.read_text())
    expected = {
        "schema_version": 1,
        "source_component": info.source.name,
        "source_rows": info.row_count,
        "source_dtype": info.source_dtype,
        "dtype": "uint32",
        "vocab_size": vocab_size,
        "token_count": info.token_count,
        "byte_count": info.token_count * np.dtype(np.uint32).itemsize,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"completed output contract mismatch; use --overwrite: {marker}")
    if output.stat().st_size != expected["byte_count"]:
        raise RuntimeError(f"completed output has the wrong size: {output}")
    for key in ("min_token_id", "max_token_id", "sha256"):
        if key not in payload:
            raise RuntimeError(f"completed output marker is missing {key}: {marker}")
    return payload


def convert_component(
    info: SourceInfo,
    output: Path,
    *,
    block_tokens: int,
    overwrite: bool,
    vocab_size: int,
) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    marker = completion_path(output)
    partial = output.with_suffix(output.suffix + ".partial")
    if overwrite:
        for path in (output, marker, partial):
            if path.exists():
                path.unlink()
    else:
        completed = completed_output(info, output, vocab_size=vocab_size)
        if completed is not None:
            return completed
    if partial.exists():
        partial.unlink()
    digest = hashlib.sha256()
    minimum: int | None = None
    maximum: int | None = None
    with partial.open("wb") as stream:
        for start in range(0, info.token_count, block_tokens):
            stop = min(start + block_tokens, info.token_count)
            values = np.asarray(info.data[start:stop].read().result())
            if values.size:
                block_min = int(values.min())
                block_max = int(values.max())
                if block_min < 0 or block_max >= vocab_size:
                    raise RuntimeError(
                        f"token ID outside [0, {vocab_size}) in {info.source.name} at {start}:{stop}"
                    )
                minimum = block_min if minimum is None else min(minimum, block_min)
                maximum = block_max if maximum is None else max(maximum, block_max)
            encoded = values.astype("<u4", copy=False).tobytes()
            stream.write(encoded)
            digest.update(encoded)
            print(f"{info.source.name}: {stop}/{info.token_count} tokens", flush=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, output)
    payload = {
        "schema_version": 1,
        "source_component": info.source.name,
        "source_rows": info.row_count,
        "source_dtype": info.source_dtype,
        "dtype": "uint32",
        "vocab_size": vocab_size,
        "token_count": info.token_count,
        "byte_count": output.stat().st_size,
        "min_token_id": minimum,
        "max_token_id": maximum,
        "sha256": digest.hexdigest(),
    }
    atomic_json(marker, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--block-tokens", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--vocab-size", type=int, default=128256)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.block_tokens < 1:
        raise ValueError("block token count must be positive")
    if args.vocab_size < 1:
        raise ValueError("vocabulary size must be positive")
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    sources = [
        inspect_component(name, find_component(source_root, prefix), vocab_size=args.vocab_size)
        for name, prefix in COMPONENT_PREFIXES.items()
    ]
    plan = {
        "state": "READY_TO_CONVERT",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "vocab_size": args.vocab_size,
        "total_tokens": sum(info.token_count for info in sources),
        "required_output_bytes": sum(info.token_count * 4 for info in sources),
        "components": {
            info.name: {
                "source_component": info.source.name,
                "source_rows": info.row_count,
                "source_dtype": info.source_dtype,
                "token_count": info.token_count,
                "output_bytes": info.token_count * 4,
            }
            for info in sources
        },
    }
    print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
    if args.plan_only:
        return 0

    manifest = {
        "schema_version": 1,
        "dtype": "uint32",
        "source_format": "levanter_jagged_array_zarr3",
        "vocab_size": args.vocab_size,
        "components": {},
    }
    for info in sources:
        relative = Path(info.name) / "tokens.bin"
        result = convert_component(
            info,
            output_root / relative,
            block_tokens=args.block_tokens,
            overwrite=args.overwrite,
            vocab_size=args.vocab_size,
        )
        manifest["components"][info.name] = [
            {
                "path": relative.as_posix(),
                "token_count": result["token_count"],
                "byte_count": result["byte_count"],
                "min_token_id": result["min_token_id"],
                "max_token_id": result["max_token_id"],
                "sha256": result["sha256"],
                "source_component": result["source_component"],
                "source_rows": result["source_rows"],
            }
        ]
    manifest_path = output_root / "data_manifest.json"
    atomic_json(manifest_path, manifest)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
