#!/usr/bin/env python3
"""Aggregate exact Marin CORE_TASKS results without mixing shot protocols."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path


TASKS = {
    "marin_agieval_lsat_ar_3shot": "agieval_lsat_ar",
    "marin_arc_easy_10shot": "arc_easy",
    "marin_arc_challenge_10shot": "arc_challenge",
    "marin_boolq_10shot": "boolq",
    "marin_commonsense_qa_10shot": "commonsense_qa",
    "marin_copa_0shot": "copa",
    "marin_hellaswag_0shot": "hellaswag_0shot",
    "marin_hellaswag_10shot": "hellaswag_10shot",
    "marin_lambada_openai_0shot": "lambada_openai",
    "marin_openbookqa_0shot": "openbookqa",
    "marin_piqa_10shot": "piqa",
    "marin_wsc273_0shot": "wsc273",
    "marin_winogrande_0shot": "winogrande",
}
METRICS = ("acc_norm,none", "acc,none", "acc_norm", "acc")


def score(report: dict, result_key: str) -> tuple[str, float]:
    results = report.get("results", {})
    candidates = [(name, values) for name, values in results.items() if name == result_key]
    for metric in METRICS:
        for _, values in candidates:
            value = values.get(metric)
            if isinstance(value, (int, float)) and math.isfinite(value):
                return metric, float(value)
    raise RuntimeError(f"no supported score for {result_key}; result keys={list(results)}")


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} OUTPUT_ROOT")
    root = Path(sys.argv[1])
    rows = []
    for task, result_key in TASKS.items():
        path = root / task / "results.json"
        if not path.is_file() or not (root / task / "COMPLETE").is_file():
            raise RuntimeError(f"incomplete Marin CORE_TASK: {task}")
        metric, value = score(json.loads(path.read_text()), result_key)
        rows.append({"task": task, "result_key": result_key, "metric": metric, "score": value, "results": str(path)})
    summary = {
        "schema_version": 1,
        "state": "COMPLETE",
        "protocol": "Marin optimizer-sweep CORE_TASKS exact task and shot configuration",
        "task_count": len(rows),
        "task_macro_accuracy": sum(row["score"] for row in rows) / len(rows),
        "tasks": rows,
    }
    temporary = root / "summary.json.partial"
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, root / "summary.json")
    with (root / "task_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("task", "result_key", "metric", "score", "results"))
        writer.writeheader()
        writer.writerows(rows)
    (root / "COMPLETE").write_text("complete\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
