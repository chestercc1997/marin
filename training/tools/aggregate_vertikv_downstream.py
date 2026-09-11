#!/usr/bin/env python3
"""Aggregate the ten family-level lm-eval outputs into JSON and CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


FAMILIES = (
    "piqa", "hellaswag", "winogrande", "openbookqa", "sciq",
    "arc_easy", "commonsense_qa", "social_iqa", "mmlu", "arithmetic",
)
METRIC_PRIORITY = ("acc_norm,none", "acc,none", "acc_per_char", "primary_score")


def pick_score(report: dict, family: str) -> tuple[str, float]:
    results = report.get("results", {})
    candidates = []
    if family in results:
        candidates.append((family, results[family]))
    candidates.extend(
        (name, metrics) for name, metrics in results.items()
        if name != family and (name.startswith(family + "_") or name.startswith(family + ":"))
    )
    for metric in METRIC_PRIORITY:
        direct = [(name, values[metric]) for name, values in candidates if isinstance(values.get(metric), (int, float))]
        if direct:
            exact = next((value for name, value in direct if name == family), None)
            score = float(exact if exact is not None else sum(value for _, value in direct) / len(direct))
            return metric, score
    raise RuntimeError(f"no supported accuracy metric for {family}: {[name for name, _ in candidates]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = []
    for family in FAMILIES:
        path = args.root / family / "results.json"
        if not path.is_file() or not (args.root / family / "COMPLETE").is_file():
            raise RuntimeError(f"incomplete downstream family: {family}")
        metric, score = pick_score(json.loads(path.read_text()), family)
        if not math.isfinite(score):
            raise RuntimeError(f"non-finite score for {family}")
        rows.append({"family": family, "metric": metric, "score": score, "results": str(path)})
    summary = {
        "schema_version": 1,
        "state": "COMPLETE",
        "families": rows,
        "family_macro_accuracy": sum(row["score"] for row in rows) / len(rows),
        "family_count": len(rows),
    }
    temporary = args.root / "summary.json.partial"
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.root / "summary.json")
    with (args.root / "family_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("family", "metric", "score", "results"))
        writer.writeheader()
        writer.writerows(rows)
    (args.root / "COMPLETE").write_text("complete\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
