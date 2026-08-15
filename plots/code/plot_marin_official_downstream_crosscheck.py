#!/usr/bin/env python3
"""Plot published Marin AdamW 1x downstream results against local measurements."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "marin/plots/downstream_results/official_crosscheck_10task"
OFFICIAL = OUT / "official_task_scores.csv"
OURS = REPO / "marin/plots/downstream_results/baseline_10task/baseline_task_scores.csv"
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


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate(rows: list[dict[str, str]], label: str) -> None:
    expected = {(size, task) for size in SIZE_ORDER for task in TASK_ORDER}
    actual = {(row["size"], row["task"]) for row in rows}
    if len(rows) != 30 or actual != expected:
        raise ValueError(
            f"{label} must contain the complete 3 x 10 matrix; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )


def write_crosscheck(
    official: list[dict[str, str]], ours: list[dict[str, str]]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    official_lookup = {(row["size"], row["task"]): row for row in official}
    ours_lookup = {(row["size"], row["task"]): row for row in ours}
    crosscheck: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []

    for size in SIZE_ORDER:
        official_values = []
        our_values = []
        for task in TASK_ORDER:
            official_row = official_lookup[(size, task)]
            our_row = ours_lookup[(size, task)]
            if official_row["metric"] != our_row["metric"]:
                raise ValueError(f"Metric mismatch for {size}/{task}")
            official_score = float(official_row["score"])
            our_score = float(our_row["score"])
            official_values.append(official_score)
            our_values.append(our_score)
            crosscheck.append(
                {
                    "size": size,
                    "task": task,
                    "metric": official_row["metric"],
                    "ours_score": our_score,
                    "official_score": official_score,
                    "ours_minus_official": our_score - official_score,
                    "delta_percentage_points": 100.0 * (our_score - official_score),
                    "official_paper_table": official_row["paper_table"],
                    "official_data_size": official_row["data_size"],
                }
            )
        official_macro = float(np.mean(official_values))
        our_macro = float(np.mean(our_values))
        summary.append(
            {
                "size": size,
                "measured_tasks": len(TASK_ORDER),
                "ours_macro_score_percent": 100.0 * our_macro,
                "official_macro_score_percent": 100.0 * official_macro,
                "ours_minus_official_percentage_points": 100.0
                * (our_macro - official_macro),
            }
        )

    for filename, rows in (
        ("official_vs_ours_task_scores.csv", crosscheck),
        ("official_vs_ours_macro_summary.csv", summary),
    ):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return crosscheck, summary


def save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_official_scaling(summary: list[dict[str, object]]) -> None:
    x = np.arange(len(SIZE_ORDER))
    y = np.asarray([row["official_macro_score_percent"] for row in summary])
    fig, ax = plt.subplots(figsize=(5.35, 3.75))
    ax.plot(
        x,
        y,
        color="#555555",
        linestyle="--",
        marker="o",
        markerfacecolor="white",
        markersize=6,
        linewidth=1.9,
        label="Official Marin AdamW 1x",
    )
    for xi, yi in zip(x, y):
        ax.annotate(
            f"{yi:.2f}%",
            (xi, yi),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_xticks(x, SIZE_ORDER)
    ax.set_xlabel("Model scale")
    ax.set_ylabel("10-task macro score (%)")
    ax.set_title("Official Marin AdamW 1x Downstream Scaling")
    ax.set_ylim(y.min() - 4.0, y.max() + 4.0)
    ax.grid(axis="y", alpha=0.25, linewidth=0.65)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "marin_official_downstream_scaling")


def draw_overlay(summary: list[dict[str, object]]) -> None:
    x = np.arange(len(SIZE_ORDER))
    official = np.asarray([row["official_macro_score_percent"] for row in summary])
    ours = np.asarray([row["ours_macro_score_percent"] for row in summary])
    fig, ax = plt.subplots(figsize=(5.65, 3.95))
    ax.plot(
        x,
        official,
        color="#555555",
        linestyle="--",
        marker="o",
        markerfacecolor="white",
        markersize=6,
        linewidth=1.9,
        label="Official Marin AdamW 1x",
    )
    ax.plot(
        x,
        ours,
        color="#276FBF",
        linestyle="-",
        marker="o",
        markersize=6,
        linewidth=2.0,
        label="Our reproduction",
    )
    for xi, official_y, our_y in zip(x, official, ours):
        ax.annotate(
            f"{official_y:.2f}%",
            (xi, official_y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color="#444444",
        )
        ax.annotate(
            f"{our_y:.2f}%",
            (xi, our_y),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color="#276FBF",
        )
    ax.set_xticks(x, SIZE_ORDER)
    ax.set_xlabel("Model scale")
    ax.set_ylabel("10-task macro score (%)")
    ax.set_title("Marin Downstream Cross-check: Official vs Ours")
    ax.set_ylim(min(official.min(), ours.min()) - 4.0, max(official.max(), ours.max()) + 4.0)
    ax.grid(axis="y", alpha=0.25, linewidth=0.65)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    save(fig, "marin_official_vs_ours_downstream_scaling")


def draw_heatmaps(crosscheck: list[dict[str, object]]) -> None:
    lookup = {(row["task"], row["size"]): row for row in crosscheck}
    official = np.asarray(
        [
            [100.0 * float(lookup[(task, size)]["official_score"]) for size in SIZE_ORDER]
            for task in TASK_ORDER
        ]
    )
    delta = np.asarray(
        [
            [float(lookup[(task, size)]["delta_percentage_points"]) for size in SIZE_ORDER]
            for task in TASK_ORDER
        ]
    )

    fig, ax = plt.subplots(figsize=(5.55, 5.45))
    image = ax.imshow(official, cmap="Purples", aspect="auto", vmin=20.0, vmax=75.0)
    ax.set_xticks(np.arange(len(SIZE_ORDER)), SIZE_ORDER)
    ax.set_yticks(
        np.arange(len(TASK_ORDER)), [task.replace("_", " ") for task in TASK_ORDER]
    )
    ax.set_xlabel("Model scale")
    ax.set_title("Official Marin AdamW 1x Task Scores (%)")
    for row_index in range(official.shape[0]):
        for column_index in range(official.shape[1]):
            value = official[row_index, column_index]
            color = "white" if value >= 52.0 else "#222222"
            ax.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color=color,
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.025, fraction=0.055)
    colorbar.set_label("Score (%)")
    save(fig, "marin_official_task_score_heatmap")

    limit = max(1.0, float(np.ceil(np.abs(delta).max())))
    fig, ax = plt.subplots(figsize=(5.75, 5.45))
    image = ax.imshow(delta, cmap="RdBu", aspect="auto", vmin=-limit, vmax=limit)
    ax.set_xticks(np.arange(len(SIZE_ORDER)), SIZE_ORDER)
    ax.set_yticks(
        np.arange(len(TASK_ORDER)), [task.replace("_", " ") for task in TASK_ORDER]
    )
    ax.set_xlabel("Model scale")
    ax.set_title("Our Score Minus Official Marin (percentage points)")
    for row_index in range(delta.shape[0]):
        for column_index in range(delta.shape[1]):
            value = delta[row_index, column_index]
            color = "white" if abs(value) >= 0.62 * limit else "#222222"
            ax.text(
                column_index,
                row_index,
                f"{value:+.1f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color=color,
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.025, fraction=0.055)
    colorbar.set_label("Ours - official (pp)")
    save(fig, "marin_official_vs_ours_task_delta_heatmap")


def write_readme(summary: list[dict[str, object]]) -> None:
    lines = [
        "# Marin official downstream cross-check",
        "",
        "This package compares our final-checkpoint results with the published AdamW",
        "1x downstream values in Appendix B.4 of arXiv `2509.02046v2`.",
        "Official sources are Tables 30, 31, and 32, using their first columns",
        "(2B, 6B, and 10B respectively). The paper publishes these values rounded",
        "to three decimal places; no missing cell is imputed.",
        "",
        "The task protocol is the same 10-row paper suite used by our measurement.",
        "The macro score is the unweighted mean over the ten accuracy-style metrics.",
        "C4-en validation loss is intentionally excluded from this downstream macro.",
        "",
        "## Macro cross-check",
        "",
        "| Size | Ours | Official | Ours - official |",
        "|---|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['size']} | {row['ours_macro_score_percent']:.2f}% | "
            f"{row['official_macro_score_percent']:.2f}% | "
            f"{row['ours_minus_official_percentage_points']:+.2f} pp |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `marin_official_downstream_scaling.{png,pdf}`: official-only analogue",
            "  of the measured scaling plot.",
            "- `marin_official_task_score_heatmap.{png,pdf}`: official 3 x 10 matrix.",
            "- `marin_official_vs_ours_downstream_scaling.{png,pdf}`: macro overlay.",
            "- `marin_official_vs_ours_task_delta_heatmap.{png,pdf}`: cell-level delta.",
            "- `official_task_scores.csv`: values transcribed from paper Tables 30-32.",
            "- `official_vs_ours_task_scores.csv`: task-level cross-check.",
            "- `official_vs_ours_macro_summary.csv`: macro cross-check.",
            "",
            "Official paper: <https://arxiv.org/abs/2509.02046>",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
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
    official = read_rows(OFFICIAL)
    ours = read_rows(OURS)
    validate(official, "official")
    validate(ours, "ours")
    crosscheck, summary = write_crosscheck(official, ours)
    draw_official_scaling(summary)
    draw_overlay(summary)
    draw_heatmaps(crosscheck)
    write_readme(summary)
    for row in summary:
        print(
            f"{row['size']}: ours={row['ours_macro_score_percent']:.6f}% "
            f"official={row['official_macro_score_percent']:.6f}% "
            f"delta={row['ours_minus_official_percentage_points']:+.6f}pp"
        )


if __name__ == "__main__":
    main()
