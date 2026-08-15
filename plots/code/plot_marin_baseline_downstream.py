#!/usr/bin/env python3
"""Draw final-checkpoint Marin baseline results for the measured 10 tasks."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[3]
SOURCE = (
    REPO
    / "marin/plots/scaling_results/130m_520m_6nd/marin_downstream_task_scores.csv"
)
OUT = REPO / "marin/plots/downstream_results/baseline_10task"
SIZE_ORDER = ("130M", "300M", "520M")
TASK_ORDER = (
    "lambada_openai",
    "openbookqa",
    "winogrande",
    "piqa",
    "boolq",
    "wsc273",
    "hellaswag",
    "arc_challenge",
    "arc_easy",
    "copa",
)


def load_rows() -> list[dict[str, object]]:
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    for row in rows:
        row["score"] = float(row["score"])
    expected = {(size, task) for size in SIZE_ORDER for task in TASK_ORDER}
    actual = {(str(row["size"]), str(row["task"])) for row in rows}
    if actual != expected or len(rows) != len(expected):
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Expected complete 3 × 10 matrix; missing={missing}, extra={extra}")
    return rows


def write_tables(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    task_path = OUT / "baseline_task_scores.csv"
    with task_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: list[dict[str, object]] = []
    for size in SIZE_ORDER:
        scores = [float(row["score"]) for row in rows if row["size"] == size]
        summary.append(
            {
                "size": size,
                "measured_tasks": len(scores),
                "macro_score": float(np.mean(scores)),
                "macro_score_percent": 100.0 * float(np.mean(scores)),
            }
        )
    summary_path = OUT / "baseline_macro_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def draw_scaling(summary: list[dict[str, object]]) -> None:
    x = np.arange(len(SIZE_ORDER))
    y = np.asarray([row["macro_score_percent"] for row in summary], dtype=float)

    fig, ax = plt.subplots(figsize=(5.35, 3.75))
    ax.plot(
        x,
        y,
        color="#555555",
        linestyle="--",
        marker="o",
        markersize=6,
        linewidth=1.9,
        label="Marin baseline",
    )
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.2f}%", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, SIZE_ORDER)
    ax.set_xlabel("Model scale")
    ax.set_ylabel("10-task macro score (%)")
    ax.set_title("Marin Final-Checkpoint Downstream Scaling")
    ax.set_ylim(max(0.0, y.min() - 4.0), min(100.0, y.max() + 4.0))
    ax.grid(axis="y", alpha=0.25, linewidth=0.65)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"marin_baseline_downstream_scaling.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_heatmap(rows: list[dict[str, object]]) -> None:
    lookup = {(str(row["task"]), str(row["size"])): float(row["score"]) for row in rows}
    matrix = np.asarray(
        [[100.0 * lookup[(task, size)] for size in SIZE_ORDER] for task in TASK_ORDER]
    )

    fig, ax = plt.subplots(figsize=(5.55, 5.45))
    image = ax.imshow(matrix, cmap="Purples", aspect="auto", vmin=20.0, vmax=75.0)
    ax.set_xticks(np.arange(len(SIZE_ORDER)), SIZE_ORDER)
    ax.set_yticks(np.arange(len(TASK_ORDER)), [task.replace("_", " ") for task in TASK_ORDER])
    ax.set_xlabel("Model scale")
    ax.set_title("Marin Baseline: Measured Task Scores (%)")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            color = "white" if value >= 52.0 else "#222222"
            ax.text(column_index, row_index, f"{value:.1f}", ha="center", va="center", fontsize=8.2, color=color)
    colorbar = fig.colorbar(image, ax=ax, pad=0.025, fraction=0.055)
    colorbar.set_label("Score (%)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"marin_baseline_task_score_heatmap.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_readme() -> None:
    text = """# Marin baseline downstream results

This package contains the complete measured `3 model sizes × 10 tasks = 30`
final-checkpoint result matrix for the Marin 130M, 300M, and 520M baselines.
No cell is imputed.

The macro score equally averages the 10 task scores. For tasks exposing
length-normalized accuracy, `acc_norm` is used; otherwise `acc` is used. All
included metrics are higher-is-better accuracy-style scores.

This is a visual analogue of `drawing_plots_new/origin_24_downstream`, but it is
explicitly a 10-task package and must not be described as Native24.

Outputs:

- `marin_baseline_downstream_scaling.{png,pdf}`: equal-weight 10-task macro.
- `marin_baseline_task_score_heatmap.{png,pdf}`: all 30 measured task scores.
- `baseline_task_scores.csv`: long-form measured task results.
- `baseline_macro_summary.csv`: one macro row per model size.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    rows = load_rows()
    summary = write_tables(rows)
    draw_scaling(summary)
    draw_heatmap(rows)
    write_readme()
    for row in summary:
        print(f"{row['size']}: {row['macro_score_percent']:.6f}%")


if __name__ == "__main__":
    main()
