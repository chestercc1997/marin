#!/usr/bin/env python3
"""Freeze a deterministic, source-stratified 14.2B-token Dolma17 sample."""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


SEQ_LEN = 4096
TOKEN_BYTES = 2
CHUNK_BYTES = SEQ_LEN * TOKEN_BYTES
DEFAULT_TOKENS = 14_200_000_000
DEFAULT_SEED = 6198
MAX_700M_TOKENS = 8166 * 416 * SEQ_LEN


def digest_int(text: str) -> tuple[int, str]:
    digest = hashlib.sha256(text.encode()).hexdigest()
    return int(digest, 16), digest


def allocate_chunks(source_tokens: dict[str, int], target_chunks: int) -> dict[str, int]:
    total = sum(source_tokens.values())
    exact = {source: Fraction(target_chunks * tokens, total) for source, tokens in source_tokens.items()}
    result = {source: value.numerator // value.denominator for source, value in exact.items()}
    missing = target_chunks - sum(result.values())
    order = sorted(
        source_tokens,
        key=lambda source: (exact[source] - result[source], -list(source_tokens).index(source)),
        reverse=True,
    )
    for source in order[:missing]:
        result[source] += 1
    assert sum(result.values()) == target_chunks
    return result


def overlaps(existing: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(start < old_end and old_start < end for old_start, old_end in existing)


def select_windows(
    source: str,
    rows: list[dict[str, str]],
    target_chunks: int,
    seed: int,
    max_windows: int,
) -> list[dict[str, object]]:
    rows = sorted(rows, key=lambda row: row["relative_path"])
    file_chunks = [int(row["bytes"]) // CHUNK_BYTES for row in rows]
    cumulative: list[int] = []
    running = 0
    for count in file_chunks:
        running += count
        cumulative.append(running)
    if target_chunks > running:
        raise ValueError(f"source {source} needs {target_chunks} chunks but has {running}")

    window_count = min(max_windows, len(rows), target_chunks)
    base, extra = divmod(target_chunks, window_count)
    lengths = [base + (index < extra) for index in range(window_count)]
    selected_by_file: dict[int, list[tuple[int, int]]] = defaultdict(list)
    windows: list[dict[str, object]] = []

    for window_index, length in enumerate(lengths):
        chosen = None
        for attempt in range(100_000):
            value, selection_hash = digest_int(f"{seed}:{source}:{window_index}:{attempt}")
            global_chunk = value % running
            file_index = bisect.bisect_right(cumulative, global_chunk)
            available = file_chunks[file_index]
            if available < length:
                continue
            start_value, _ = digest_int(f"{selection_hash}:start")
            start_chunk = start_value % (available - length + 1)
            end_chunk = start_chunk + length
            if overlaps(selected_by_file[file_index], start_chunk, end_chunk):
                continue
            chosen = (file_index, start_chunk, end_chunk, selection_hash)
            break
        if chosen is None:
            raise RuntimeError(f"could not place window {window_index} for {source}")

        file_index, start_chunk, end_chunk, selection_hash = chosen
        selected_by_file[file_index].append((start_chunk, end_chunk))
        row = rows[file_index]
        sample_relative = f"{source}/window-{window_index:02d}-{selection_hash[:12]}.npy"
        windows.append(
            {
                "sample_relative_path": sample_relative,
                "source": source,
                "chunks": end_chunk - start_chunk,
                "tokens": (end_chunk - start_chunk) * SEQ_LEN,
                "bytes": (end_chunk - start_chunk) * CHUNK_BYTES,
                "source_relative_path": row["relative_path"],
                "source_file_bytes": row["bytes"],
                "source_etag": row["etag"],
                "url": row["url"],
                "range_start": start_chunk * CHUNK_BYTES,
                "range_end": end_chunk * CHUNK_BYTES - 1,
                "selection_hash": selection_hash,
            }
        )
    return windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-windows-per-source", type=int, default=16)
    args = parser.parse_args()

    full = args.full_manifest_root.resolve()
    sample_root = args.sample_root.resolve()
    manifest = sample_root / ".abc_sample_manifest"
    manifest.mkdir(parents=True, exist_ok=True)

    with (full / "unique_files.csv").open() as source:
        unique_rows = list(csv.DictReader(source))
    with (full / "source_summary.csv").open() as source:
        source_rows = list(csv.DictReader(source))

    source_order = [row["source"] for row in source_rows]
    source_tokens = {row["source"]: int(row["logical_tokens"]) for row in source_rows}
    rows_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in unique_rows:
        rows_by_source[row["source"]].append(row)

    target_chunks = math.ceil(args.target_tokens / SEQ_LEN)
    chunks_by_source = allocate_chunks(source_tokens, target_chunks)
    windows: list[dict[str, object]] = []
    for source in source_order:
        windows.extend(
            select_windows(
                source,
                rows_by_source[source],
                chunks_by_source[source],
                args.seed,
                args.max_windows_per_source,
            )
        )

    fields = list(windows[0])
    with (manifest / "ranges.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(windows)

    logical_paths = [str(row["sample_relative_path"]) for row in windows]
    logical_text = "\n".join(logical_paths) + "\n"
    (manifest / "logical_paths.txt").write_text(logical_text)

    actual_total_chunks = sum(int(row["chunks"]) for row in windows)
    actual_total_tokens = actual_total_chunks * SEQ_LEN
    actual_total_bytes = actual_total_chunks * CHUNK_BYTES
    with (manifest / "source_summary.csv").open("w", newline="") as output:
        fields = [
            "source",
            "windows",
            "chunks",
            "tokens",
            "bytes",
            "official_weight",
            "sample_weight",
            "difference_ppm",
        ]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for source in source_order:
            source_windows = [row for row in windows if row["source"] == source]
            chunks = sum(int(row["chunks"]) for row in source_windows)
            official = source_tokens[source] / sum(source_tokens.values())
            sampled = chunks / actual_total_chunks
            writer.writerow(
                {
                    "source": source,
                    "windows": len(source_windows),
                    "chunks": chunks,
                    "tokens": chunks * SEQ_LEN,
                    "bytes": chunks * CHUNK_BYTES,
                    "official_weight": f"{official:.12f}",
                    "sample_weight": f"{sampled:.12f}",
                    "difference_ppm": f"{(sampled - official) * 1_000_000:.3f}",
                }
            )

    metadata = {
        "algorithm": "source-weighted largest-remainder chunk allocation; sha256(seed,source,window,attempt) deterministic non-overlapping chunk-aligned windows",
        "seed": args.seed,
        "sequence_length": SEQ_LEN,
        "token_dtype": "uint16",
        "chunk_bytes": CHUNK_BYTES,
        "requested_tokens": args.target_tokens,
        "actual_chunks": actual_total_chunks,
        "actual_tokens": actual_total_tokens,
        "actual_bytes": actual_total_bytes,
        "max_700m_training_tokens": MAX_700M_TOKENS,
        "headroom_tokens": actual_total_tokens - MAX_700M_TOKENS,
        "headroom_fraction": (actual_total_tokens / MAX_700M_TOKENS) - 1,
        "source_count": len(source_order),
        "window_count": len(windows),
        "full_unique_files_sha256": hashlib.sha256((full / "unique_files.csv").read_bytes()).hexdigest(),
        "full_source_summary_sha256": hashlib.sha256((full / "source_summary.csv").read_bytes()).hexdigest(),
        "logical_paths_sha256": hashlib.sha256(logical_text.encode()).hexdigest(),
    }
    (manifest / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
