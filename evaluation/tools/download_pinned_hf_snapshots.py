#!/usr/bin/env python3
"""Download only Marin-pinned evaluation datasets into an isolated HF cache.

The script first resolves each exact revision with ``local_files_only=True``.
Only a missing or incomplete snapshot is allowed to contact Hugging Face.  It
does not import a model or execute any evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download


# Pinned by current Marin main at commit 70dd8f2 in
# experiments/datasets/eval.py (version 2026.06.28).
COMMUNITY_PINS = (
    ("cais/mmlu", "c30699e"),
    ("google/boolq", "35b264d"),
    ("Rowan/hellaswag", "50441ce"),
    ("ybisk/piqa", "142c512"),
    ("allenai/winogrande", "ebf71e3"),
    ("allenai/ai2_arc", "210d026"),
    ("allenai/openbookqa", "388097e"),
    ("openai/openai_humaneval", "7dce605"),
    ("google-research-datasets/mbpp", "4bb6404"),
    ("TIGER-Lab/MMLU-Pro", "3373e0b"),
    ("openai/gsm8k", "e53f048"),
    ("EleutherAI/hendrycks_math", "21a5633"),
    ("truthfulqa/truthful_qa", "741b827"),
    ("SaylorTwift/bbh", "b5306be"),
    ("Idavidrein/gpqa", "90b8e5b"),
    ("wis-k/instruction-following-eval", "5a5661c"),
    ("WillHeld/MuSRDecontam", "39b4f56"),
    ("marcov/winograd_wsc_wsc273_promptsource", "63befd8"),
    ("tau/commonsense_qa", "94630fe"),
    ("EleutherAI/lambada_openai", "879e19a"),
    ("baber/piqa", "142f6d7"),
)

# Pinned by the optimizer-paper Marin snapshot 97cfef3 in experiments/paloma.py.
PAPER_PINS = (("allenai/paloma", "65cd6fc"),)


def directory_stats(path: Path) -> dict[str, int]:
    files = 0
    total = 0
    for item in path.rglob("*"):
        # Hugging Face snapshots are intentionally symlink farms into blobs.
        # ``is_file`` follows a valid link, while a broken link stays false.
        if item.is_file():
            files += 1
            total += item.stat().st_size
    return {"file_count": files, "regular_file_bytes": total}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    cache = Path(args.cache).resolve()
    manifest_path = Path(args.manifest).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    # The LPAI Hugging Face proxy does not implement Xet read-token endpoints.
    # Plain resolve/blob downloads preserve the same revision and file hashes.
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    entries: list[dict[str, object]] = []
    for suite, pins in (("community_70dd8f2", COMMUNITY_PINS), ("optimizer_paper_97cfef3", PAPER_PINS)):
        for repo_id, revision in pins:
            started = time.time()
            entry: dict[str, object] = {
                "suite": suite,
                "repo_id": repo_id,
                "requested_revision": revision,
                "state": "ERROR",
            }
            try:
                local_path = None
                try:
                    local_path = snapshot_download(
                        repo_id=repo_id,
                        revision=revision,
                        repo_type="dataset",
                        cache_dir=str(cache / "hub"),
                        local_files_only=True,
                    )
                except Exception as local_error:
                    entry["local_miss"] = f"{type(local_error).__name__}: {local_error}"
                # Always query the exact remote revision once. This does not
                # redownload valid cached blobs, but it detects a subtly
                # incomplete snapshot (for example a lone cached README).
                path = snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    repo_type="dataset",
                    cache_dir=str(cache / "hub"),
                    local_files_only=False,
                )
                entry["resolution"] = (
                    "verified_online_reused_local"
                    if local_path is not None
                    else "resolved_online_missing_or_incomplete"
                )
                resolved = Path(path).resolve()
                stats = directory_stats(resolved)
                if stats["file_count"] == 0:
                    raise RuntimeError("resolved snapshot contains no regular files")
                entry.update(
                    state="READY",
                    resolved_snapshot=str(resolved),
                    resolved_commit=resolved.name,
                    **stats,
                )
            except Exception as error:  # keep downloading independent datasets
                entry["error"] = f"{type(error).__name__}: {error}"
            entry["elapsed_seconds"] = round(time.time() - started, 3)
            entries.append(entry)
            temporary = manifest_path.with_suffix(manifest_path.suffix + ".partial")
            temporary.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
            temporary.replace(manifest_path)
            print(json.dumps(entry, sort_keys=True), flush=True)

    ready = sum(entry["state"] == "READY" for entry in entries)
    print(f"READY={ready}/{len(entries)} MANIFEST={manifest_path}", flush=True)
    return 0 if ready == len(entries) else 2


if __name__ == "__main__":
    raise SystemExit(main())
