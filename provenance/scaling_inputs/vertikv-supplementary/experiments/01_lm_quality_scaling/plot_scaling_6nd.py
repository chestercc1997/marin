#!/usr/bin/env python3
"""Plot combined 2×3 pairwise scaling figures from scaling_points_6nd.csv.

By default, run this script from the repository root:

    python3 drawing_plots_new/code/plot_scaling_6nd.py

It reads:
    drawing_plots_new/scaling_results/150m_700m_6nd/scaling_points_6nd.csv

and writes two combined figures:
    pairwise_scaling_eval.{pdf,png}
    pairwise_scaling_train.{pdf,png}

The x-axis uses relative 6ND training compute,
C_6ND / C_Base(L_target), on a linear scale. Therefore the fitted power laws
appear as curves, the Baseline reaches the shared target at x=1, and each
method reaches it at x=1/advantage.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SIZES = ("150M", "300M", "500M", "700M")
SIZE_VALUE = {size: int(size.removesuffix("M")) for size in SIZES}
VARIANTS = ("baseline", "gate_a", "gate_b", "gate_c", "gate_d", "gate_e", "gate_f")
PAIR_VARIANTS = VARIANTS[1:]

LABELS = {
    "baseline": "Baseline",
    "gate_a": "Static-Head",
    "gate_b": "Static-Elem",
    "gate_c": "Dyn-Head",
    "gate_d": "Dyn-Elem",
    "gate_e": "Dyn-Elem-AR",
    "gate_f": "VertiKV (ours)",
}

PANEL_LETTERS = {
    "gate_a": "a",
    "gate_b": "b",
    "gate_c": "c",
    "gate_d": "d",
    "gate_e": "e",
    "gate_f": "f",
}

COLORS = {
    "baseline": "#b8b1a4",
    "gate_a": "#d95f02",
    "gate_b": "#1f78b4",
    "gate_c": "#1b9e77",
    "gate_d": "#f4a259",
    "gate_e": "#d16ba5",
    "gate_f": "#6a3d9a",
}

METRICS = {
    "eval": {
        "column": "final_validation_macro_ce",
        "ylabel": "Validation loss",
        "target": 2.92,
        "output": "pairwise_scaling_eval",
    },
    "train": {
        "column": "final_200_train_ce",
        "ylabel": "Training loss",
        "target": 2.81,
        "output": "pairwise_scaling_train",
    },
}

# Label offsets in display points. Labels are placed near the midpoint between
# the Baseline and method observations for the same scale.
SCALE_LABEL_OFFSETS = {
    "150M": (7, 8),
    "300M": (6, 8),
    "500M": (6, 8),
    "700M": (-4, -17),
}


@dataclass(frozen=True)
class Point:
    size: str
    variant: str
    train_loss: float
    eval_loss: float
    compute_6nd_pflop_days: float


@dataclass(frozen=True)
class Fit:
    amplitude: float
    exponent: float
    log_r_squared: float
    loss_rmse: float
    target_loss: float
    compute_at_target: float
    baseline_compute_at_target: float
    advantage_vs_baseline: float
    target_within_measured_compute: bool


def positive_float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{row.get('size')} {row.get('variant')}: invalid or missing {key}"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{row.get('size')} {row.get('variant')}: invalid {key}={row.get(key)!r}"
        )
    return value


def load_points(path: Path) -> list[Point]:
    if not path.exists():
        raise FileNotFoundError(f"scaling point file not found: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"empty scaling point file: {path}")

    required = {
        "size",
        "variant",
        "final_200_train_ce",
        "final_validation_macro_ce",
        "compute_6nd_pflop_days",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"missing columns in {path}: {sorted(missing)}")

    selected = [
        row
        for row in rows
        if row["size"] in SIZES and row["variant"] in VARIANTS
    ]
    by_key = {(row["size"], row["variant"]): row for row in selected}
    expected = {(size, variant) for size in SIZES for variant in VARIANTS}

    if set(by_key) != expected or len(selected) != len(expected):
        raise ValueError(
            "150M-700M matrix mismatch: "
            f"missing={sorted(expected - set(by_key))}, "
            f"duplicate_or_extra_rows={len(selected) - len(by_key)}"
        )

    points: list[Point] = []
    for size in SIZES:
        for variant in VARIANTS:
            row = by_key[(size, variant)]
            points.append(
                Point(
                    size=size,
                    variant=variant,
                    train_loss=positive_float(row, "final_200_train_ce"),
                    eval_loss=positive_float(row, "final_validation_macro_ce"),
                    compute_6nd_pflop_days=positive_float(
                        row, "compute_6nd_pflop_days"
                    ),
                )
            )
    return points


def loss_value(point: Point, metric: str) -> float:
    return point.eval_loss if metric == "eval" else point.train_loss


def fit_power_law(
    series: list[Point], metric: str
) -> tuple[float, float, float, float]:
    """Fit L(C)=a*C^{-alpha} by linear regression in log space."""
    x_raw = np.asarray(
        [point.compute_6nd_pflop_days for point in series], dtype=float
    )
    y_raw = np.asarray([loss_value(point, metric) for point in series], dtype=float)

    log_x = np.log(x_raw)
    log_y = np.log(y_raw)
    slope, intercept = np.polyfit(log_x, log_y, 1)

    exponent = float(-slope)
    amplitude = float(math.exp(intercept))
    if exponent <= 0:
        raise ValueError(f"{metric}: fitted non-positive exponent {exponent}")

    predicted = amplitude * x_raw ** (-exponent)
    log_residual = float(np.sum((log_y - np.log(predicted)) ** 2))
    log_total = float(np.sum((log_y - np.mean(log_y)) ** 2))
    log_r_squared = 1.0 if log_total == 0 else 1.0 - log_residual / log_total
    loss_rmse = float(np.sqrt(np.mean((y_raw - predicted) ** 2)))

    return amplitude, exponent, log_r_squared, loss_rmse


def compute_at_loss(target: float, amplitude: float, exponent: float) -> float:
    return float((amplitude / target) ** (1.0 / exponent))


def build_fits(points: list[Point], metric: str, target: float) -> dict[str, Fit]:
    raw: dict[str, tuple[list[Point], tuple[float, float, float, float], float]] = {}

    for variant in VARIANTS:
        series = sorted(
            [point for point in points if point.variant == variant],
            key=lambda point: SIZE_VALUE[point.size],
        )
        if len(series) != len(SIZES):
            raise ValueError(
                f"{metric} {variant}: expected {len(SIZES)} points, got {len(series)}"
            )

        fitted = fit_power_law(series, metric)
        method_target = compute_at_loss(target, fitted[0], fitted[1])
        raw[variant] = (series, fitted, method_target)

    baseline_target = raw["baseline"][2]
    baseline_series = raw["baseline"][0]
    baseline_range = (
        min(point.compute_6nd_pflop_days for point in baseline_series),
        max(point.compute_6nd_pflop_days for point in baseline_series),
    )

    fits: dict[str, Fit] = {}
    for variant, (series, values, method_target) in raw.items():
        amplitude, exponent, log_r_squared, loss_rmse = values
        method_range = (
            min(point.compute_6nd_pflop_days for point in series),
            max(point.compute_6nd_pflop_days for point in series),
        )
        fits[variant] = Fit(
            amplitude=amplitude,
            exponent=exponent,
            log_r_squared=log_r_squared,
            loss_rmse=loss_rmse,
            target_loss=target,
            compute_at_target=method_target,
            baseline_compute_at_target=baseline_target,
            advantage_vs_baseline=baseline_target / method_target,
            target_within_measured_compute=(
                baseline_range[0] <= baseline_target <= baseline_range[1]
                and method_range[0] <= method_target <= method_range[1]
            ),
        )
    return fits


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "legend.fontsize": 8.2,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.23,
            "grid.linewidth": 0.75,
        }
    )


def series_for(points: list[Point], variant: str) -> list[Point]:
    return sorted(
        [point for point in points if point.variant == variant],
        key=lambda point: SIZE_VALUE[point.size],
    )


def fit_label(label: str, fit: Fit) -> str:
    """Return the fitted power-law equation shown in the panel legend."""
    return rf"{label}: ${fit.amplitude:.3f}\times C^{{-{fit.exponent:.3f}}}$"


def label_scales(
    axis: plt.Axes,
    baseline_series: list[Point],
    method_series: list[Point],
    baseline_target_compute: float,
    metric: str,
) -> None:
    """Place 150M/300M/500M/700M labels in every panel without covering markers."""
    base_by_size = {point.size: point for point in baseline_series}
    method_by_size = {point.size: point for point in method_series}

    for size in SIZES:
        base = base_by_size[size]
        method = method_by_size[size]

        x_base = base.compute_6nd_pflop_days / baseline_target_compute
        x_method = method.compute_6nd_pflop_days / baseline_target_compute
        x_mid = 0.5 * (x_base + x_method)
        y_mid = 0.5 * (loss_value(base, metric) + loss_value(method, metric))

        dx, dy = SCALE_LABEL_OFFSETS[size]
        axis.annotate(
            size,
            xy=(x_mid, y_mid),
            xytext=(dx, dy),
            textcoords="offset points",
            color="#6f6f6f",
            fontsize=8.5,
            ha="left",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
            zorder=7,
        )


def draw_panel(
    axis: plt.Axes,
    points: list[Point],
    fits: dict[str, Fit],
    variant: str,
    metric: str,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
) -> None:
    baseline_series = series_for(points, "baseline")
    method_series = series_for(points, variant)

    baseline_fit = fits["baseline"]
    method_fit = fits[variant]

    # Normalize every compute value by the Baseline compute required to reach
    # the shared target loss. On this axis, Baseline is always at x=1.
    baseline_target_compute = baseline_fit.compute_at_target

    x_base_points = np.asarray(
        [
            point.compute_6nd_pflop_days / baseline_target_compute
            for point in baseline_series
        ],
        dtype=float,
    )
    x_method_points = np.asarray(
        [
            point.compute_6nd_pflop_days / baseline_target_compute
            for point in method_series
        ],
        dtype=float,
    )
    y_base_points = np.asarray(
        [loss_value(point, metric) for point in baseline_series], dtype=float
    )
    y_method_points = np.asarray(
        [loss_value(point, metric) for point in method_series], dtype=float
    )

    # The horizontal axis is linear in relative compute. Evaluate the fitted
    # laws in the original compute units after converting x_rel back to C.
    smallest_observed_x = float(min(x_base_points.min(), x_method_points.min()))
    x_grid_start = max(1.0e-4, 0.72 * smallest_observed_x)
    x_grid_relative = np.linspace(x_grid_start, x_limits[1], 500)
    x_grid_compute = x_grid_relative * baseline_target_compute

    base_curve = (
        baseline_fit.amplitude
        * x_grid_compute ** (-baseline_fit.exponent)
    )
    method_curve = (
        method_fit.amplitude
        * x_grid_compute ** (-method_fit.exponent)
    )

    method_color = COLORS[variant]

    # Shade the area between the two fitted scaling laws.
    axis.fill_between(
        x_grid_relative,
        base_curve,
        method_curve,
        color=method_color,
        alpha=0.10,
        linewidth=0,
        zorder=1,
    )

    # Preserve the simple two-solid-line presentation.
    axis.plot(
        x_grid_relative,
        base_curve,
        color=COLORS["baseline"],
        linestyle="-",
        linewidth=1.15,
        label=fit_label("Baseline", baseline_fit),
        zorder=2,
    )
    axis.plot(
        x_grid_relative,
        method_curve,
        color=method_color,
        linestyle="-",
        linewidth=1.45,
        label=fit_label(LABELS[variant], method_fit),
        zorder=3,
    )

    axis.scatter(
        x_base_points,
        y_base_points,
        marker="x",
        s=34,
        linewidths=1.15,
        color=COLORS["baseline"],
        zorder=5,
    )
    axis.scatter(
        x_method_points,
        y_method_points,
        marker="x",
        s=34,
        linewidths=1.15,
        color=method_color,
        zorder=6,
    )

    label_scales(
        axis,
        baseline_series,
        method_series,
        baseline_target_compute,
        metric,
    )

    target = method_fit.target_loss
    x_method_target = method_fit.compute_at_target / baseline_target_compute
    x_baseline_target = 1.0

    axis.axhline(
        target,
        color="#8e8e8e",
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        alpha=0.85,
        zorder=0,
    )
    axis.vlines(
        [x_method_target, x_baseline_target],
        ymin=y_limits[0],
        ymax=target,
        colors=[method_color, COLORS["baseline"]],
        linestyles=(0, (3, 3)),
        linewidth=1.0,
        alpha=0.85,
        zorder=1,
    )

    y_arrow = target + 0.004
    left, right = sorted((x_method_target, x_baseline_target))
    axis.annotate(
        "",
        xy=(right, y_arrow),
        xytext=(left, y_arrow),
        arrowprops={
            "arrowstyle": "<->",
            "color": "black",
            "linewidth": 1.2,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=8,
    )
    axis.plot(
        [left, left],
        [y_arrow - 0.013, y_arrow + 0.013],
        color="black",
        linewidth=1.2,
        zorder=8,
    )
    axis.plot(
        [right, right],
        [y_arrow - 0.013, y_arrow + 0.013],
        color="black",
        linewidth=1.2,
        zorder=8,
    )
    axis.annotate(
        f"{method_fit.advantage_vs_baseline:.2f}×",
        xy=(left, target),
        xytext=(-6, -8),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="black",
        zorder=9,
    )

    title = f"({PANEL_LETTERS[variant]}) {LABELS[variant]}"
    axis.set_title(
        title,
        loc="center",
        pad=8,
        fontweight="bold" if variant == "gate_f" else "normal",
    )

    legend = axis.legend(
        loc="upper right",
        frameon=True,
        handlelength=2.5,
        borderpad=0.4,
        fontsize=7.2,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_alpha(0.90)

    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_xscale("linear")
    axis.set_box_aspect(0.82)
    axis.set_axisbelow(True)


def plot_combined(
    points: list[Point],
    fits: dict[str, Fit],
    metric: str,
    ylabel: str,
    output_stem: Path,
) -> None:
    all_losses = np.asarray([loss_value(point, metric) for point in points], dtype=float)
    y_limits = (float(all_losses.min()) - 0.055, float(all_losses.max()) + 0.045)

    baseline_target_compute = fits["baseline"].compute_at_target
    all_x_relative = np.asarray(
        [
            point.compute_6nd_pflop_days / baseline_target_compute
            for point in points
        ],
        dtype=float,
    )
    all_target_x_relative = np.asarray(
        [fit.compute_at_target / baseline_target_compute for fit in fits.values()],
        dtype=float,
    )

    # Use a shared linear range for all six panels and round the upper bound to
    # a clean quarter step, matching the relative-compute presentation.
    x_max = float(max(all_x_relative.max(), all_target_x_relative.max(), 1.0))
    x_upper = max(1.25, math.ceil((x_max * 1.05) / 0.25) * 0.25)
    x_limits = (0.0, x_upper)
    x_ticks = np.arange(0.25, x_upper + 1.0e-9, 0.25)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(11.0, 7.4),
        sharex=True,
        sharey=True,
    )
    axes = axes.ravel()

    for axis, variant in zip(axes, PAIR_VARIANTS):
        draw_panel(
            axis=axis,
            points=points,
            fits=fits,
            variant=variant,
            metric=metric,
            x_limits=x_limits,
            y_limits=y_limits,
        )

    # Labels for the 2×3 layout.
    for index in (0, 3):
        axes[index].set_ylabel(ylabel)
    for index in (3, 4, 5):
        axes[index].set_xlabel(
            r"Relative training compute "
            r"$C_{6ND}/C_{\mathrm{Base}}(L_{\mathrm{target}})$"
        )

    # Make tick labels visible on every panel even with shared axes.
    for axis in axes:
        axis.set_xticks(x_ticks)
        axis.tick_params(labelbottom=True, labelleft=True)

    fig.subplots_adjust(
        left=0.065,
        right=0.995,
        bottom=0.115,
        top=0.935,
        wspace=0.19,
        hspace=0.34,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )
    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )
    plt.close(fig)


def write_fits(
    fit_sets: dict[str, dict[str, Fit]],
    output_dir: Path,
) -> None:
    fields = [
        "metric",
        "variant",
        "label",
        "n_points",
        "scales",
        "amplitude",
        "exponent",
        "log_r_squared",
        "loss_rmse",
        "target_loss",
        "compute_at_target_6nd_pflop_days",
        "baseline_compute_at_target_6nd_pflop_days",
        "advantage_vs_baseline",
        "target_within_measured_compute",
    ]

    output_path = output_dir / "scaling_fits_6nd.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for metric in ("train", "eval"):
            for variant in VARIANTS:
                fit = fit_sets[metric][variant]
                writer.writerow(
                    {
                        "metric": metric,
                        "variant": variant,
                        "label": LABELS[variant],
                        "n_points": len(SIZES),
                        "scales": ";".join(SIZES),
                        "amplitude": f"{fit.amplitude:.12g}",
                        "exponent": f"{fit.exponent:.12g}",
                        "log_r_squared": f"{fit.log_r_squared:.12g}",
                        "loss_rmse": f"{fit.loss_rmse:.12g}",
                        "target_loss": fit.target_loss,
                        "compute_at_target_6nd_pflop_days": (
                            f"{fit.compute_at_target:.12g}"
                        ),
                        "baseline_compute_at_target_6nd_pflop_days": (
                            f"{fit.baseline_compute_at_target:.12g}"
                        ),
                        "advantage_vs_baseline": (
                            f"{fit.advantage_vs_baseline:.12g}"
                        ),
                        "target_within_measured_compute": str(
                            fit.target_within_measured_compute
                        ).lower(),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--points",
        type=Path,
        default=Path(
            "drawing_plots_new/scaling_results/"
            "150m_700m_6nd/scaling_points_6nd.csv"
        ),
        help="Input scaling_points_6nd.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "drawing_plots_new/scaling_results/150m_700m_6nd"
        ),
        help="Directory for the two figures and regenerated fit summary.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    points = load_points(args.points)
    fit_sets = {
        metric: build_fits(points, metric, settings["target"])
        for metric, settings in METRICS.items()
    }

    for metric, settings in METRICS.items():
        plot_combined(
            points=points,
            fits=fit_sets[metric],
            metric=metric,
            ylabel=settings["ylabel"],
            output_stem=args.output_dir / settings["output"],
        )

    write_fits(fit_sets, args.output_dir)

    print(
        "SCALING_PLOTS_OK "
        f"points={len(points)} "
        f"eval={args.output_dir / 'pairwise_scaling_eval.pdf'} "
        f"train={args.output_dir / 'pairwise_scaling_train.pdf'}"
    )


if __name__ == "__main__":
    main()
