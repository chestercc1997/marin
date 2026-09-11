#!/usr/bin/env python3
"""Verify and tokenize the exact Marin Paloma C4-en validation snapshot."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from marin_paths import repo_path, checkpoint_path, supplementary_path

import hashlib
import json
import os
import sys
from pathlib import Path


MARIN_ROOT = repo_path('')
HERE = Path(__file__).resolve().parent
RUNTIME = MARIN_ROOT / "code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime"
RAW = MARIN_ROOT / "data/raw/paloma_c4_en_65cd6fc/c4_en/val"
TOKENIZER = MARIN_ROOT / "data/tokenizer/llama3_1_8b"
OUTPUT = MARIN_ROOT / "data/tokenized/paloma_65cd6fc/c4_en"
PROVENANCE = HERE / "results/paloma_c4_en_data.json"
COMMIT = "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6"
EXPECTED = {
    "val-00000000.jsonl.gz": "5eb4272f8f69dbeefd940d67a345f3f6f2223960d18850ce5c53bb2732997be2",
    "val-00000001.jsonl.gz": "0e6ffad695c8ec8b3d5aa2db9cd6e930d1c869bb5f6bb3a59cf0f349b37f46a1",
    "val-00000002.jsonl.gz": "ca36a42debc2725abf40749aaa6235aa6adea0b3e077b0c3b621513a52c66b68",
    "val-00000003.jsonl.gz": "38ced7267f317cf99d7476256570da58f18969aa725d94e7ba8db88bbee21c2e",
    "val-00000004.jsonl.gz": "20ca8c2853a8627acf2a19f8260b110c368cb44f9b0b8061f77b772f77a66b66",
    "val-00000005.jsonl.gz": "cc6697b8cd6b22db1436911d027fd63fbd9fd3bb17daf7a9c58b7cbc6dbcaa0e",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    actual = {path.name: sha256(path) for path in sorted(RAW.glob("val*.jsonl.gz"))}
    if actual != EXPECTED:
        raise RuntimeError(f"Paloma C4-en snapshot hash mismatch: {actual}")
    if not (TOKENIZER / "tokenizer.json").is_file():
        raise RuntimeError(f"tokenizer is missing: {TOKENIZER}")

    os.environ.update(
        {
            "MARIN_PREFIX": str(MARIN_ROOT),
            "PYTHONPATH": str(RUNTIME),
            "WANDB_MODE": "offline",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    sys.path.insert(0, str(RUNTIME))
    import ray
    import transformers
    from levanter.data.text import preprocessor_for_format
    from levanter.store.cache import CacheOptions
    from marin.processing.tokenize.tokenize import (
        TokenizeConfig,
        _expand_directories,
        _levanter_build_cache,
    )

    # Use an isolated local Ray runtime. The four training nodes have separate
    # local disks, so scheduling cache temp files across the training cluster
    # would make the writer unable to see them.
    ray.init(
        address="local",
        include_dashboard=False,
        num_cpus=8,
        _temp_dir="/tmp/ray-paloma-c4-en",
    )
    config = TokenizeConfig(
        train_paths=[],
        validation_paths=[str(RAW / "val*.jsonl.gz")],
        cache_path=str(OUTPUT),
        tokenizer=str(TOKENIZER),
    )
    source_config = _expand_directories(
        config.as_lm_dataset_source_config(config.cache_path),
        config.allow_test_in_train,
    )
    validation_source = source_config.get_shard_source("validation")
    if validation_source is None:
        raise RuntimeError("Paloma C4-en validation source did not resolve")
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.tokenizer)
    batch_tokenizer = preprocessor_for_format(config.format, tokenizer)
    _levanter_build_cache(
        validation_source,
        batch_tokenizer,
        str(OUTPUT / "validation"),
        CacheOptions(num_shard_groups=6),
    )
    ray.shutdown()

    files = sorted(path for path in OUTPUT.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"tokenization produced no files: {OUTPUT}")
    record = {
        "state": "READY",
        "dataset": "allenai/paloma",
        "resolved_commit": COMMIT,
        "subset": "c4_en/val",
        "raw_files": EXPECTED,
        "raw_bytes": sum(path.stat().st_size for path in RAW.glob("val*.jsonl.gz")),
        "tokenizer": str(TOKENIZER),
        "tokenized_output": str(OUTPUT),
        "tokenized_files": len(files),
        "tokenized_bytes": sum(path.stat().st_size for path in files),
    }
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
