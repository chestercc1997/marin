"""Measured training-loop efficiency, separated from checkpoint I/O."""
from __future__ import annotations

import statistics


def summarize(records, *, world_size, startup_seconds, loop_seconds, warmup_steps=5):
    steady = records[warmup_steps:]
    train_seconds = sum(row["train_seconds"] for row in records)
    checkpoint_seconds = sum(row["checkpoint_seconds"] for row in records)
    tokens = sum(row["tokens"] for row in records)
    steady_seconds = sum(row["train_seconds"] for row in steady)
    steady_tokens = sum(row["tokens"] for row in steady)
    return {
        "measured_steps": len(records), "measured_tokens": tokens,
        "world_size": world_size, "startup_seconds": startup_seconds,
        "training_loop_seconds": loop_seconds, "train_seconds": train_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "loop_tokens_per_second": tokens / loop_seconds if loop_seconds else None,
        "loop_gpu_hours": loop_seconds * world_size / 3600,
        "invocation_gpu_hours": (startup_seconds + loop_seconds) * world_size / 3600,
        "excluded_warmup_steps": min(warmup_steps, len(records)),
        "steady_steps": len(steady),
        "steady_step_seconds_median": statistics.median(row["train_seconds"] for row in steady) if steady else None,
        "steady_tokens_per_second": steady_tokens / steady_seconds if steady_seconds else None,
        "steady_tokens_per_second_per_gpu": steady_tokens / steady_seconds / world_size if steady_seconds else None,
        "scope": "this invocation only; resumed invocations are stored separately; queue time excluded",
    }
