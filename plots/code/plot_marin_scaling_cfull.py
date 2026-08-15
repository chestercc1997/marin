#!/usr/bin/env python3
"""Plot Marin validation scaling with the compute definition used in Fig. 3.

The paper's full forward/backward compute estimate is

    C_full = 6 * N_ne * D + 12 * n_layers * d_model * L * D

where N_ne excludes token embeddings and the language-model head.
"""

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
OUT = MARIN / "plots/scaling_results/130m_520m_cfull"
PFLOP_DAY = 8.64e19
SEQUENCE_LENGTH = 4096

# Exact non-embedding tensor counts from the final Hugging Face checkpoints.
# Architecture dimensions are fixed by the three completed Marin recipes.
MODELS = {
    "130m": {"non_embedding_parameters": 134_251_008, "n_layers": 32, "d_model": 512},
    "300m": {"non_embedding_parameters": 302_039_808, "n_layers": 32, "d_model": 768},
    "520m": {"non_embedding_parameters": 536_937_472, "n_layers": 32, "d_model": 1024},
}


def relative(path: Path) -> str:
    return str(path.relative_to(REPO))


def power_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    amplitude = math.exp(float(intercept))
    exponent = -float(slope)
    prediction = amplitude * x ** (-exponent)
    residual = float(np.sum((np.log(y) - np.log(prediction)) ** 2))
    total = float(np.sum((np.log(y) - np.mean(np.log(y))) ** 2))
    r_squared = 1.0 if total == 0 else 1.0 - residual / total
    return amplitude, exponent, r_squared


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for size, architecture in MODELS.items():
        recipe = MARIN / f"training/recipes/official_1x_gpu4/{size}_gpu4.json"
        evaluation = MARIN / f"evaluation/results/final_checkpoint_paloma_c4_en_v1/{size}.json"
        recipe_data = json.loads(recipe.read_text(encoding="utf-8"))
        evaluation_data = json.loads(evaluation.read_text(encoding="utf-8"))

        tokens = int(recipe_data["budget"]["target_tokens"])
        non_embedding_parameters = int(architecture["non_embedding_parameters"])
        matmul_flops = 6 * non_embedding_parameters * tokens
        attention_flops = (
            12
            * int(architecture["n_layers"])
            * int(architecture["d_model"])
            * SEQUENCE_LENGTH
            * tokens
        )
        full_flops = matmul_flops + attention_flops
        rows.append(
            {
                "size": size.upper(),
                "non_embedding_parameters": non_embedding_parameters,
                "n_layers": architecture["n_layers"],
                "d_model": architecture["d_model"],
                "sequence_length": SEQUENCE_LENGTH,
                "target_tokens": tokens,
                "matmul_flops": matmul_flops,
                "attention_flops": attention_flops,
                "compute_cfull_flops": full_flops,
                "compute_cfull_pflop_days": full_flops / PFLOP_DAY,
                "attention_compute_fraction": attention_flops / full_flops,
                "paloma_c4_en_valid_loss": float(
                    evaluation_data["eval/paloma/c4_en/loss"]
                ),
                "recipe_source": relative(recipe),
                "validation_source": relative(evaluation),
            }
        )
    return rows


def write_csv(rows: list[dict[str, object]]) -> None:
    path = OUT / "marin_scaling_points_cfull.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(rows: list[dict[str, object]]) -> tuple[float, float, float]:
    x = np.asarray([row["compute_cfull_pflop_days"] for row in rows], dtype=float)
    loss = np.asarray([row["paloma_c4_en_valid_loss"] for row in rows], dtype=float)
    amplitude, exponent, r_squared = power_fit(x, loss)
    curve_x = np.geomspace(x.min() * 0.82, x.max() * 1.18, 300)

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
    fig, ax = plt.subplots(figsize=(5.25, 3.85))
    ax.plot(
        curve_x,
        amplitude * curve_x ** (-exponent),
        color="#6A3D9A",
        linewidth=2.1,
        label=rf"Marin baseline: ${amplitude:.3f}\,\times\,C^{{-{exponent:.3f}}}$",
    )
    ax.scatter(
        x,
        loss,
        marker="x",
        s=70,
        linewidth=2.1,
        color="#8F8779",
        zorder=4,
        label="Final-checkpoint validation",
    )
    for xi, yi, row in zip(x, loss, rows):
        ax.annotate(
            str(row["size"]),
            (xi, yi),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xscale("log")
    ax.set_xlabel(r"Training compute $C_{\mathrm{full}}$ (PFLOP-days)")
    ax.set_ylabel("Paloma C4-en validation loss")
    ax.set_title("Marin Baseline Validation Scaling")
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
            OUT / f"marin_validation_scaling_cfull_130m_520m.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    return amplitude, exponent, r_squared


def write_readme(amplitude: float, exponent: float, r_squared: float) -> None:
    text = f"""# Marin validation scaling with full compute

This directory uses the compute definition from Figure 3 / Appendix D of
*Dynamic Short Convolutions Improve Transformers*:

`C_full = 6 * N_ne * D + 12 * n_layers * d_model * L * D`

with `L = 4096` and `1 PFLOP-day = 8.64e19 FLOPs`. `N_ne` is the exact
non-embedding parameter count from each final checkpoint.

The three-point log-space fit is:

`L(C_full) = {amplitude:.6f} * C_full^(-{exponent:.6f})`, `R^2 = {r_squared:.6f}`.

Paper-style rounded label: `{amplitude:.3f} × C^(-{exponent:.3f})`.

All losses are newly measured Paloma `c4_en` losses at the final checkpoints.
The coefficient should only be compared directly when validation data,
tokenization, and model/data conventions are also matched.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    write_csv(rows)
    amplitude, exponent, r_squared = draw(rows)
    write_readme(amplitude, exponent, r_squared)
    print(
        f"L(C_full) = {amplitude:.9f} * C^(-{exponent:.9f}); "
        f"R^2 = {r_squared:.9f}"
    )


if __name__ == "__main__":
    main()
