#!/usr/bin/env python3
"""Build Marin 130M--520M scaling plots from the sanitized local results."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[3]
MARIN = REPO / "marin"
OUT = MARIN / "plots/scaling_results/130m_520m_6nd"
SIZES = ("130m", "300m", "520m")
FINAL_LOGS = {
    "130m": MARIN / "training/logs/official_1x_adamw_subset_v1_130m.log",
    "300m": MARIN / "training/logs/official_1x_adamw_subset_v1_300m_4gpu_resume.log",
    "520m": MARIN / "training/logs/official_1x_adamw_subset_v1_520m_4gpu_resume.log",
}
FINAL_EVALS = {
    size: MARIN / f"evaluation/results/final_checkpoint_paloma_c4_en_v1/{size}.json"
    for size in SIZES
}


def relative(path: Path) -> str:
    return str(path.relative_to(REPO))


def final_train_loss(path: Path) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"wandb:\s+train/loss\s+([0-9]+(?:\.[0-9]+)?)\s*$", text, re.MULTILINE)
    if not matches:
        raise ValueError(f"No final W&B train/loss summary in {path}")
    return float(matches[-1])


def downstream_scores(size: str) -> list[dict[str, object]]:
    root = MARIN / "evaluation/results/official_optimizer_paper" / size
    rows: list[dict[str, object]] = []
    for path in sorted(root.glob("*/*/results_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))["results"]
        task, metrics = next(iter(result.items()))
        metric = "acc_norm,none" if "acc_norm,none" in metrics else "acc,none"
        rows.append(
            {
                "size": size.upper(),
                "task": task,
                "metric": metric.removesuffix(",none"),
                "score": float(metrics[metric]),
                "source": relative(path),
            }
        )
    if len(rows) != 10:
        raise ValueError(f"Expected 10 downstream results for {size}, found {len(rows)}")
    return rows


def power_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    amplitude, exponent = math.exp(float(intercept)), -float(slope)
    predicted = amplitude * x ** (-exponent)
    residual = float(np.sum((np.log(y) - np.log(predicted)) ** 2))
    total = float(np.sum((np.log(y) - np.mean(np.log(y))) ** 2))
    r_squared = 1.0 if total == 0 else 1.0 - residual / total
    return amplitude, exponent, r_squared


def build_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    points: list[dict[str, object]] = []
    tasks: list[dict[str, object]] = []
    for size in SIZES:
        recipe = MARIN / f"training/recipes/official_1x_gpu4/{size}_gpu4.json"
        config = json.loads(recipe.read_text(encoding="utf-8"))
        task_rows = downstream_scores(size)
        tasks.extend(task_rows)
        evaluation = json.loads(FINAL_EVALS[size].read_text(encoding="utf-8"))
        parameters = int(config["model"]["core_parameters"])
        tokens = int(config["budget"]["target_tokens"])
        flops = 6 * parameters * tokens
        points.append(
            {
                "size": size.upper(),
                "parameters": parameters,
                "target_tokens": tokens,
                "compute_6nd_flops": flops,
                "compute_6nd_pflop_days": flops / 8.64e19,
                "final_train_loss": final_train_loss(FINAL_LOGS[size]),
                "paloma_c4_en_valid_loss": float(evaluation["eval/paloma/c4_en/loss"]),
                "downstream_mean_accuracy": sum(float(row["score"]) for row in task_rows) / len(task_rows),
                "recipe_source": relative(recipe),
                "loss_source": relative(FINAL_LOGS[size]),
                "validation_source": relative(FINAL_EVALS[size]),
            }
        )
    return points, tasks


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(points: list[dict[str, object]]) -> None:
    x = np.asarray([row["compute_6nd_pflop_days"] for row in points], dtype=float)
    train = np.asarray([row["final_train_loss"] for row in points], dtype=float)
    accuracy = np.asarray([row["downstream_mean_accuracy"] for row in points], dtype=float)
    train_a, train_alpha, train_r2 = power_fit(x, train)
    error_a, error_alpha, error_r2 = power_fit(x, 1.0 - accuracy)
    curve_x = np.geomspace(x.min() * 0.85, x.max() * 1.15, 240)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.35))
    color, point_color = "#6a3d9a", "#b8b1a4"

    panels = (
        (axes[0], train, train_a * curve_x ** (-train_alpha), "Final training loss", "(a) Training scaling", f"$L={train_a:.3f}C^{{-{train_alpha:.3f}}}$  ($R^2={train_r2:.3f}$)"),
        (axes[1], accuracy, 1.0 - error_a * curve_x ** (-error_alpha), "Mean downstream accuracy", "(b) Downstream scaling", f"$1-A={error_a:.3f}C^{{-{error_alpha:.3f}}}$  ($R^2={error_r2:.3f}$)"),
    )
    for ax, measured, fitted, ylabel, title, label in panels:
        ax.plot(curve_x, fitted, color=color, linewidth=1.8, label=label)
        ax.scatter(x, measured, marker="x", s=54, linewidth=1.8, color=point_color, zorder=4, label="Measured")
        for xi, yi, row in zip(x, measured, points):
            ax.annotate(str(row["size"]), (xi, yi), xytext=(5, 7), textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel(r"Training compute $C_{\mathrm{6ND}}$ (PFLOP-days)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.23, linewidth=0.6)
        ax.legend(frameon=False, fontsize=7.5, loc="best")

    fig.suptitle("Marin AdamW 1× Scaling (130M–520M)", y=1.02, fontsize=11)
    fig.text(0.5, -0.01, "Crosses: measured local results · Solid lines: log-space power-law fits", ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"marin_scaling_130m_520m_6nd.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_validation(points: list[dict[str, object]]) -> None:
    x = np.asarray([row["compute_6nd_pflop_days"] for row in points], dtype=float)
    loss = np.asarray([row["paloma_c4_en_valid_loss"] for row in points], dtype=float)
    amplitude, exponent, r_squared = power_fit(x, loss)
    curve_x = np.geomspace(x.min() * 0.85, x.max() * 1.15, 240)

    fig, ax = plt.subplots(figsize=(4.7, 3.55))
    ax.plot(
        curve_x,
        amplitude * curve_x ** (-exponent),
        color="#6a3d9a",
        linewidth=1.8,
        label=f"$L={amplitude:.3f}C^{{-{exponent:.3f}}}$  ($R^2={r_squared:.3f}$)",
    )
    ax.scatter(x, loss, marker="x", s=58, linewidth=1.9, color="#b8b1a4", zorder=4, label="Measured")
    for xi, yi, row in zip(x, loss, points):
        ax.annotate(str(row["size"]), (xi, yi), xytext=(6, 7), textcoords="offset points", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel(r"Training compute $C_{\mathrm{6ND}}$ (PFLOP-days)")
    ax.set_ylabel("Paloma c4_en validation loss")
    ax.set_title("Marin Final-Checkpoint Validation Scaling")
    ax.grid(True, alpha=0.23, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7.8)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"marin_validation_scaling_130m_520m_6nd.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    points, tasks = build_rows()
    write_csv(OUT / "marin_scaling_points_6nd.csv", points)
    write_csv(OUT / "marin_downstream_task_scores.csv", tasks)
    draw(points)
    draw_validation(points)


if __name__ == "__main__":
    main()
