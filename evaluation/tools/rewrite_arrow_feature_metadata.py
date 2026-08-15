#!/usr/bin/env python3
"""Rewrite HF Arrow feature metadata without changing record-batch data."""

import argparse
import json
from pathlib import Path

import pyarrow as pa


def replace_list_with_sequence(value):
    if isinstance(value, dict):
        return {
            key: ("Sequence" if key == "_type" and item == "List" else replace_list_with_sequence(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [replace_list_with_sequence(item) for item in value]
    return value


def rewrite_arrow(source: Path, destination: Path) -> None:
    with pa.memory_map(str(source), "r") as mapped:
        reader = pa.ipc.open_stream(mapped)
        schema = reader.schema
        metadata = dict(schema.metadata or {})
        if b"huggingface" not in metadata:
            raise ValueError(f"missing Hugging Face schema metadata: {source}")
        original = json.loads(metadata[b"huggingface"])
        updated = replace_list_with_sequence(original)
        if updated == original:
            raise ValueError(f"no List feature metadata found: {source}")
        metadata[b"huggingface"] = json.dumps(updated, separators=(",", ":")).encode()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with pa.OSFile(str(destination), "wb") as sink:
            with pa.ipc.new_stream(sink, schema.with_metadata(metadata)) as writer:
                for batch in reader:
                    writer.write_batch(batch)


def rewrite_json(source: Path, destination: Path) -> None:
    original = json.loads(source.read_text())
    updated = replace_list_with_sequence(original)
    if updated == original:
        raise ValueError(f"no List feature metadata found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(updated, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.name == "dataset_info.json":
        rewrite_json(args.source, args.destination)
    else:
        rewrite_arrow(args.source, args.destination)


if __name__ == "__main__":
    main()
