#!/usr/bin/env python3
"""Recover a stopped training run from incomplete checkpoint directories.

This helper only moves ``step-N`` directories that cannot be valid resume
points.  A valid, finalized checkpoint is never modified.  The move stays on
the checkpoint filesystem and is recorded in an append-only audit log so
recovery is reversible.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import tempfile
import uuid
from pathlib import Path


STEP_RE = re.compile(r"step-(\d+)$")


def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def _fsync_probe(checkpoint_root: Path) -> None:
    """Fail before recovery/relaunch when the checkpoint filesystem is unhealthy."""

    checkpoint_root.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix=".marin-checkpoint-fsync-", dir=checkpoint_root)
    path = Path(raw_path)
    try:
        os.write(fd, b"marin checkpoint recovery fsync probe\n")
        os.fsync(fd)
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def _invalid_checkpoint_reason(path: Path, expected_step: int) -> str | None:
    metadata_path = path / "metadata.json"
    if not metadata_path.is_file():
        return "missing metadata.json after the training process exited"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return f"unreadable metadata.json: {type(error).__name__}: {error}"
    if not isinstance(metadata, dict):
        return "metadata.json is not a JSON object"
    if metadata.get("step") != expected_step:
        return (
            "metadata.json step does not match its directory: "
            f"expected {expected_step}, got {metadata.get('step')!r}"
        )
    timestamp = metadata.get("timestamp")
    if not isinstance(timestamp, str):
        return "metadata.json has no string timestamp"
    try:
        dt.datetime.fromisoformat(timestamp)
    except ValueError:
        return f"metadata.json has an invalid timestamp: {timestamp!r}"
    # Levanter writes metadata.json only from the async manager's completion
    # callback, after every TensorStore shard has committed.  In that schema,
    # ``is_temporary`` is a retention-policy flag (time-based checkpoints are
    # replaced by the next checkpoint); it does not mean that the directory is
    # partially written.  A temporary checkpoint is therefore a valid resume
    # point and must survive process recovery.
    if not isinstance(metadata.get("is_temporary"), bool):
        return (
            "metadata.json has no boolean is_temporary retention flag: "
            f"{metadata.get('is_temporary')!r}"
        )
    return None


def recover(checkpoint_root: Path, quarantine_root: Path) -> list[dict[str, object]]:
    checkpoint_root = checkpoint_root.resolve()
    quarantine_root = quarantine_root.resolve()
    if quarantine_root == checkpoint_root or checkpoint_root in quarantine_root.parents:
        raise RuntimeError("quarantine root must be outside the live checkpoint directory")

    _fsync_probe(checkpoint_root)
    incomplete: list[tuple[int, Path, str]] = []
    for path in checkpoint_root.glob("step-*"):
        match = STEP_RE.fullmatch(path.name)
        if match is None:
            raise RuntimeError(f"unexpected checkpoint path name: {path}")
        if path.is_symlink() or not path.is_dir():
            raise RuntimeError(f"checkpoint path is not a real directory: {path}")
        step = int(match.group(1))
        reason = _invalid_checkpoint_reason(path, step)
        if reason is not None:
            incomplete.append((step, path, reason))

    if not incomplete:
        print(
            json.dumps(
                {
                    "event": "checkpoint_recovery_noop",
                    "checkpoint_root": str(checkpoint_root),
                    "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                sort_keys=True,
            )
        )
        return []

    quarantine_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for step, source, reason in sorted(incomplete):
        destination = quarantine_root / f"{source.name}.{_utc_stamp()}.{uuid.uuid4().hex[:8]}"
        os.replace(source, destination)
        record: dict[str, object] = {
            "event": "incomplete_checkpoint_quarantined",
            "step": step,
            "source": str(source),
            "destination": str(destination),
            "reason": reason,
            "at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        records.append(record)
        print(json.dumps(record, sort_keys=True))

    audit = quarantine_root / "RECOVERY_AUDIT.jsonl"
    with audit.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--quarantine-root", type=Path)
    args = parser.parse_args()
    checkpoint_root = args.checkpoint_root.resolve()
    quarantine_root = (
        args.quarantine_root.resolve()
        if args.quarantine_root is not None
        else checkpoint_root.parent / "incomplete-checkpoints" / checkpoint_root.name
    )
    recover(checkpoint_root, quarantine_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
