#!/usr/bin/env python3
"""Cross-check the local Marin AdamW 1x curve against official Marin results."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[3]
MARIN = REPO / "marin"
PINNED_COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
PINNED_ROOT = MARIN / f"code/marin-{PINNED_COMMIT}"
OURS_CSV = MARIN / "plots/scaling_results/130m_520m_cfull/marin_scaling_points_cfull.csv"
OUT = MARIN / "plots/scaling_results/130m_520m_cfull_crosscheck"
SIZE_ORDER = ("130M", "300M", "520M")
OFFICIAL_RESULTS = {
    size: PINNED_ROOT
    / f"experiments/optimizer_sweep/Analysis/Results/adamw/{size.lower()}/1/result.json"
    for size in SIZE_ORDER
}
HOLDOUT_RESULT = (
    PINNED_ROOT
    / "experiments/optimizer_sweep/Analysis/Results/adamw/1.2b/1/result.json"
)
HOLDOUT_CORE_PARAMETERS = 1_207_959_552
HOLDOUT_D_MODEL = 1536
HOLDOUT_LAYERS = 32
SEQUENCE_LENGTH = 4096
PFLOP_DAY = 8.64e19


def power_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    amplitude = math.exp(float(intercept))
    exponent = -float(slope)
    prediction = amplitude * x ** (-exponent)
    residual = float(np.sum((np.log(y) - np.log(prediction)) ** 2))
    total = float(np.sum((np.log(y) - np.mean(np.log(y))) ** 2))
    return amplitude, exponent, 1.0 - residual / total


def load_rows() -> list[dict[str, object]]:
    with OURS_CSV.open(newline="", encoding="utf-8") as handle:
        local = {row["size"]: row for row in csv.DictReader(handle)}

    rows: list[dict[str, object]] = []
    for size in SIZE_ORDER:
        official_path = OFFICIAL_RESULTS[size]
        official = json.loads(official_path.read_text(encoding="utf-8"))
        our_loss = float(local[size]["paloma_c4_en_valid_loss"])
        official_loss = float(official["baseline"]["loss"])
        rows.append(
            {
                "size": size,
                "compute_cfull_pflop_days": float(local[size]["compute_cfull_pflop_days"]),
                "our_paloma_c4_en_loss": our_loss,
                "official_marin_c4_en_baseline_loss": official_loss,
                "our_minus_official_loss": our_loss - official_loss,
                "relative_difference_percent": 100.0 * (our_loss - official_loss) / official_loss,
                "official_wandb_run_id": official["baseline"]["wandb_id"],
                "official_result_source": str(official_path.relative_to(REPO)),
            }
        )
    return rows


def write_csv(rows: list[dict[str, object]]) -> None:
    with (OUT / "marin_official_adamw_1x_crosscheck.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    official_rows = [
        {
            "size": row["size"],
            "compute_cfull_pflop_days": row["compute_cfull_pflop_days"],
            "official_marin_c4_en_baseline_loss": row[
                "official_marin_c4_en_baseline_loss"
            ],
            "official_wandb_run_id": row["official_wandb_run_id"],
            "official_result_source": row["official_result_source"],
        }
        for row in rows
    ]
    with (OUT / "marin_official_scaling_points_cfull_130m_520m.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(official_rows[0]))
        writer.writeheader()
        writer.writerows(official_rows)


def load_holdout(local_fit: tuple[float, float, float]) -> dict[str, object]:
    official = json.loads(HOLDOUT_RESULT.read_text(encoding="utf-8"))
    non_embedding_parameters = (
        HOLDOUT_CORE_PARAMETERS
        + 2 * HOLDOUT_LAYERS * HOLDOUT_D_MODEL
        + HOLDOUT_D_MODEL
    )
    tokens = 20 * HOLDOUT_CORE_PARAMETERS
    compute = (
        6 * non_embedding_parameters * tokens
        + 12 * HOLDOUT_LAYERS * HOLDOUT_D_MODEL * SEQUENCE_LENGTH * tokens
    ) / PFLOP_DAY
    official_loss = float(official["baseline"]["loss"])
    predicted_loss = local_fit[0] * compute ** (-local_fit[1])
    return {
        "size": "1.2B",
        "role": "official_out_of_range_holdout",
        "non_embedding_parameters": non_embedding_parameters,
        "target_tokens": tokens,
        "compute_cfull_pflop_days": compute,
        "our_three_point_curve_prediction": predicted_loss,
        "official_marin_c4_en_baseline_loss": official_loss,
        "prediction_minus_official_loss": predicted_loss - official_loss,
        "relative_prediction_error_percent": 100.0 * (predicted_loss - official_loss) / official_loss,
        "official_wandb_run_id": official["baseline"]["wandb_id"],
        "official_result_source": str(HOLDOUT_RESULT.relative_to(REPO)),
    }


def write_holdout_csv(holdout: dict[str, object]) -> None:
    with (OUT / "marin_official_1p2b_holdout.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(holdout))
        writer.writeheader()
        writer.writerow(holdout)


def draw(
    rows: list[dict[str, object]],
) -> tuple[tuple[float, float, float], tuple[float, float, float], dict[str, object]]:
    x = np.asarray([row["compute_cfull_pflop_days"] for row in rows], dtype=float)
    ours = np.asarray([row["our_paloma_c4_en_loss"] for row in rows], dtype=float)
    official = np.asarray(
        [row["official_marin_c4_en_baseline_loss"] for row in rows], dtype=float
    )
    local_fit = power_fit(x, ours)
    official_fit = power_fit(x, official)
    holdout = load_holdout(local_fit)
    holdout_x = float(holdout["compute_cfull_pflop_days"])
    holdout_loss = float(holdout["official_marin_c4_en_baseline_loss"])
    curve_x = np.geomspace(x.min() * 0.82, holdout_x * 1.12, 360)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.55), gridspec_kw={"width_ratios": [1.45, 1]})

    axes[0].plot(
        curve_x,
        local_fit[0] * curve_x ** (-local_fit[1]),
        color="#6A3D9A",
        linewidth=2.0,
        label=rf"Our reconstruction: ${local_fit[0]:.3f}\,C^{{-{local_fit[1]:.3f}}}$",
    )
    axes[0].plot(
        curve_x,
        official_fit[0] * curve_x ** (-official_fit[1]),
        color="#555555",
        linestyle="--",
        linewidth=1.9,
        label=rf"Marin official: ${official_fit[0]:.3f}\,C^{{-{official_fit[1]:.3f}}}$",
    )
    axes[0].scatter(x, ours, marker="x", s=58, linewidth=1.9, color="#6A3D9A", zorder=4)
    axes[0].scatter(
        x, official, marker="o", s=42, facecolor="white", edgecolor="#555555", linewidth=1.5, zorder=3
    )
    axes[0].scatter(
        [holdout_x],
        [holdout_loss],
        marker="*",
        s=90,
        color="#D97706",
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
        label="Marin official 1.2B holdout",
    )
    for xi, yi, size in zip(x, ours, SIZE_ORDER):
        axes[0].annotate(size, (xi, yi), xytext=(5, 7), textcoords="offset points", fontsize=8.5)
    axes[0].annotate(
        "1.2B holdout",
        (holdout_x, holdout_loss),
        xytext=(-4, 10),
        textcoords="offset points",
        ha="right",
        fontsize=8.3,
        color="#A85D05",
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Training compute $C_{\mathrm{full}}$ (PFLOP-days)")
    axes[0].set_ylabel("Paloma C4-en validation loss")
    axes[0].set_title("Same-recipe scaling curves + official holdout")
    axes[0].grid(True, alpha=0.23, linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=7.8)

    delta = ours - official
    bar_x = np.arange(len(SIZE_ORDER))
    axes[1].bar(bar_x, delta, color="#8C6BB1", width=0.58)
    axes[1].axhline(0.0, color="#555555", linewidth=1.0)
    for xi, value in zip(bar_x, delta):
        axes[1].text(
            xi,
            value - 0.00022,
            f"{value:+.4f}",
            ha="center",
            va="top",
            fontsize=8.5,
        )
    axes[1].set_xticks(bar_x, SIZE_ORDER)
    axes[1].set_xlabel("Model scale")
    axes[1].set_ylabel("Our loss − official loss")
    axes[1].set_title("Final-checkpoint difference")
    axes[1].set_ylim(min(-0.0102, float(delta.min()) - 0.001), 0.00035)
    axes[1].grid(axis="y", alpha=0.23, linewidth=0.6)

    fig.suptitle("Marin AdamW 1× Baseline Cross-check", fontsize=11.5, y=1.02)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"marin_official_adamw_1x_crosscheck.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return local_fit, official_fit, holdout


def draw_official_only(rows: list[dict[str, object]]) -> tuple[float, float, float]:
    x = np.asarray([row["compute_cfull_pflop_days"] for row in rows], dtype=float)
    loss = np.asarray(
        [row["official_marin_c4_en_baseline_loss"] for row in rows], dtype=float
    )
    amplitude, exponent, r_squared = power_fit(x, loss)
    curve_x = np.geomspace(x.min() * 0.82, x.max() * 1.18, 300)

    fig, ax = plt.subplots(figsize=(5.25, 3.85))
    ax.plot(
        curve_x,
        amplitude * curve_x ** (-exponent),
        color="#555555",
        linewidth=2.1,
        label=rf"Marin official: ${amplitude:.3f}\,\times\,C^{{-{exponent:.3f}}}$",
    )
    ax.scatter(
        x,
        loss,
        marker="o",
        s=58,
        facecolor="white",
        edgecolor="#555555",
        linewidth=1.8,
        zorder=4,
        label="Official final-checkpoint validation",
    )
    for xi, yi, size in zip(x, loss, SIZE_ORDER):
        ax.annotate(size, (xi, yi), xytext=(6, 7), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel(r"Training compute $C_{\mathrm{full}}$ (PFLOP-days)")
    ax.set_ylabel("Paloma C4-en validation loss")
    ax.set_title("Marin Official AdamW 1× Validation Scaling")
    ax.grid(True, alpha=0.24, linewidth=0.65)
    ax.legend(frameon=False, fontsize=8.5)
    ax.text(
        0.02,
        0.04,
        rf"log-space $R^2={r_squared:.3f}$",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(
            OUT / f"marin_official_validation_scaling_cfull_130m_520m.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    return amplitude, exponent, r_squared


def write_readme(
    rows: list[dict[str, object]],
    local_fit: tuple[float, float, float],
    official_fit: tuple[float, float, float],
    holdout: dict[str, object],
) -> None:
    max_relative_difference = max(abs(float(row["relative_difference_percent"])) for row in rows)
    text = f"""# Marin AdamW 1x official cross-check

This package compares the local final-checkpoint Paloma `c4_en` losses with the
public Marin optimizer-sweep `baseline.loss` values at pinned commit
`{PINNED_COMMIT}`. The comparison uses the same 130M/300M/520M AdamW 1x recipe
family and the same `C_full` values as the local scaling plot.

- Local fit: `{local_fit[0]:.6f} * C^(-{local_fit[1]:.6f})`, log-space R2 `{local_fit[2]:.6f}`.
- Marin official fit: `{official_fit[0]:.6f} * C^(-{official_fit[1]:.6f})`, log-space R2 `{official_fit[2]:.6f}`.
- Maximum absolute per-scale relative loss difference: `{max_relative_difference:.4f}%`.
- Official 1.2B holdout: measured `{float(holdout['official_marin_c4_en_baseline_loss']):.6f}` vs.
  local three-point-curve prediction `{float(holdout['our_three_point_curve_prediction']):.6f}`
  (`{float(holdout['relative_prediction_error_percent']):+.4f}%`).

The official `baseline.loss` field is used instead of `min_loss`, because
`min_loss` may select a hyperparameter ablation rather than the matching
baseline run.

Standalone official outputs:

- `marin_official_validation_scaling_cfull_130m_520m.{{png,pdf}}`
- `marin_official_scaling_points_cfull_130m_520m.csv`
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    write_csv(rows)
    local_fit, official_fit, holdout = draw(rows)
    standalone_official_fit = draw_official_only(rows)
    write_holdout_csv(holdout)
    write_readme(rows, local_fit, official_fit, holdout)
    print(f"local={local_fit}")
    print(f"official={official_fit}")
    print(f"official_standalone={standalone_official_fit}")


if __name__ == "__main__":
    main()
