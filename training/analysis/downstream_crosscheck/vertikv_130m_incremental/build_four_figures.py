#!/usr/bin/env python3
"""Rebuild the four supplied Marin cross-check charts with one new candidate.

The baseline values were transcribed from the four supplied PNGs because their
historical source script is not present in this checkout. Candidate task scores
are always read from a CSV; Paloma loss is optional and is never inferred from
training loss.
"""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[4]))
from marin_paths import repo_path, checkpoint_path, supplementary_path

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory


ROOT = Path(__file__).resolve().parent
DEFAULT_BASELINE_TASKS = ROOT / "data/baseline_task_values.csv"
DEFAULT_BASELINE_MACROS = ROOT / "data/baseline_macro_values.csv"
DEFAULT_BASELINE_LOSS = ROOT / "data/baseline_loss_scaling.json"
DEFAULT_CANDIDATE_SCORES = Path(
    str(repo_path('evaluation/results/vertikv_ours/eval_marin_core/130m_step5120/task_scores.csv'))
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the four original Marin comparison views with one additional candidate."
    )
    parser.add_argument("--candidate-scores", type=Path, default=DEFAULT_CANDIDATE_SCORES)
    parser.add_argument("--candidate-label", default="VertiKV 130M")
    parser.add_argument("--candidate-scale-millions", type=int, default=130, choices=(130, 300, 520))
    parser.add_argument("--score-key-column", default="result_key")
    parser.add_argument("--score-column", default="score")
    parser.add_argument(
        "--score-unit",
        choices=("fraction", "percent"),
        default="fraction",
        help="Unit used by --score-column (lm-eval task_scores.csv uses fraction).",
    )
    parser.add_argument(
        "--candidate-compute-pflop-days",
        type=float,
        help="Optional x coordinate in plot 3; can be supplied without a Paloma loss.",
    )
    parser.add_argument(
        "--candidate-paloma-loss",
        type=float,
        help="Optional same-protocol Paloma C4-en validation loss for plot 3.",
    )
    parser.add_argument("--additional-candidate-scores", type=Path, action="append", default=[])
    parser.add_argument("--additional-candidate-label", action="append", default=[])
    parser.add_argument(
        "--additional-candidate-scale-millions",
        type=int,
        choices=(130, 300, 520),
        action="append",
        default=[],
    )
    parser.add_argument(
        "--additional-candidate-compute-pflop-days",
        type=float,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--additional-candidate-paloma-loss",
        type=float,
        action="append",
        default=[],
    )
    parser.add_argument("--baseline-tasks", type=Path, default=DEFAULT_BASELINE_TASKS)
    parser.add_argument("--baseline-macros", type=Path, default=DEFAULT_BASELINE_MACROS)
    parser.add_argument("--baseline-loss", type=Path, default=DEFAULT_BASELINE_LOSS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    return parser.parse_args()


def load_candidate(
    args: argparse.Namespace,
    baseline: pd.DataFrame,
    scores_path: Path,
) -> np.ndarray:
    source = pd.read_csv(scores_path)
    required = {args.score_key_column, args.score_column}
    missing_columns = required.difference(source.columns)
    if missing_columns:
        raise ValueError(f"candidate score CSV is missing columns: {sorted(missing_columns)}")
    if source[args.score_key_column].duplicated().any():
        duplicates = source.loc[source[args.score_key_column].duplicated(), args.score_key_column].tolist()
        raise ValueError(f"candidate score keys are not unique: {duplicates}")
    indexed = source.set_index(args.score_key_column)
    missing_tasks = [key for key in baseline.result_key if key not in indexed.index]
    if missing_tasks:
        raise ValueError(f"candidate score CSV is missing shared tasks: {missing_tasks}")
    scores = indexed.loc[baseline.result_key, args.score_column].astype(float).to_numpy()
    if args.score_unit == "fraction":
        scores *= 100.0
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 100)).any():
        raise ValueError("candidate task scores must be finite percentages in [0, 100]")
    return scores


def annotate_heatmap(ax: plt.Axes, values: np.ndarray, *, signed: bool = False) -> None:
    midpoint = (np.nanmin(values) + np.nanmax(values)) / 2
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if not np.isfinite(value):
                continue
            if signed and abs(value) < 0.05:
                label = "0.0"
            else:
                label = f"{value:+.1f}" if signed else f"{value:.1f}"
            white = (not signed and value > midpoint + 4) or (signed and abs(value) > 5.5)
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=16,
                color="white" if white else "#242424",
            )


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=100, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_official_scores(
    baseline: pd.DataFrame,
    candidates: list[dict],
    output_dir: Path,
) -> None:
    candidates_by_scale = {candidate["scale"]: candidate for candidate in candidates}
    columns = []
    labels = []
    for current_scale in (130, 300, 520):
        official = baseline[f"official_{current_scale}m"].to_numpy()
        reproduction = official + baseline[f"baseline_minus_official_{current_scale}m"].to_numpy()
        candidate = candidates_by_scale.get(current_scale)
        columns.extend(
            (
                official,
                reproduction,
                candidate["scores"] if candidate is not None else np.full(len(baseline), np.nan),
            )
        )
        labels.extend(
            (f"Official\n{current_scale}M", f"Baseline\n{current_scale}M", f"VertiKV\n{current_scale}M")
        )
    values = np.column_stack(columns)
    fig, ax = plt.subplots(figsize=(22.5, 12.7))
    cmap = plt.colormaps["Purples"].copy()
    cmap.set_bad("#F4F4F4")
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=20, vmax=75, aspect="auto")
    annotate_heatmap(ax, values)
    ax.set_title("Marin Task Scores: Official vs Baseline vs VertiKV (%)", fontsize=24, pad=18)
    ax.set_xticks(range(len(columns)), labels, fontsize=15)
    ax.set_yticks(range(len(baseline)), baseline.task, fontsize=20)
    ax.set_xlabel("Model / method", fontsize=20)
    for boundary in (2.5, 5.5):
        ax.axvline(boundary, color="white", linewidth=4)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02)
    colorbar.set_label("Score (%)", fontsize=19)
    colorbar.ax.tick_params(labelsize=18)
    ax.tick_params(length=7, width=1.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, output_dir, "01_official_task_scores_plus_candidate")


def figure_score_delta(
    baseline: pd.DataFrame,
    candidates: list[dict],
    output_dir: Path,
) -> None:
    candidates_by_scale = {candidate["scale"]: candidate for candidate in candidates}
    columns = []
    labels = []
    for current_scale in (130, 300, 520):
        official = baseline[f"official_{current_scale}m"].to_numpy()
        candidate = candidates_by_scale.get(current_scale)
        columns.extend(
            (
                np.zeros(len(baseline)),
                baseline[f"baseline_minus_official_{current_scale}m"].to_numpy(),
                (
                    candidate["scores"] - official
                    if candidate is not None
                    else np.full(len(baseline), np.nan)
                ),
            )
        )
        labels.extend(
            (f"Official\n{current_scale}M", f"Baseline\n{current_scale}M", f"VertiKV\n{current_scale}M")
        )
    values = np.column_stack(columns)
    fig, ax = plt.subplots(figsize=(22.5, 13.2))
    cmap = plt.colormaps["RdBu"].copy()
    cmap.set_bad("#F4F4F4")
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-9, vmax=9, aspect="auto")
    annotate_heatmap(ax, values, signed=True)
    ax.set_title("Score Minus Official Marin (percentage points)", fontsize=24, pad=18)
    ax.set_xticks(range(len(columns)), labels, fontsize=15)
    ax.set_yticks(range(len(baseline)), baseline.task, fontsize=20)
    ax.set_xlabel("Model / method", fontsize=20)
    for boundary in (2.5, 5.5):
        ax.axvline(boundary, color="white", linewidth=4)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02)
    colorbar.set_label("Run − official (pp)", fontsize=19)
    colorbar.ax.tick_params(labelsize=18)
    ax.tick_params(length=7, width=1.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, output_dir, "02_score_minus_official_plus_candidate")


def figure_loss_scaling(config: dict, candidates: list[dict], output_dir: Path) -> None:
    points = pd.DataFrame(config["reconstruction_points"])
    compute = np.geomspace(0.04, 3.0, 300)
    ours = config["reconstruction_fit"]
    official = config["official_fit"]
    holdout = config["official_holdout"]
    fig, (ax, dax) = plt.subplots(
        1, 2, figsize=(16.22, 5.94), gridspec_kw={"width_ratios": [1.2, 0.8]}
    )
    ax.plot(
        compute,
        ours["coefficient"] * compute ** ours["exponent"],
        color="#6F3FA5",
        linewidth=3,
        label=rf"Baseline reproduction: ${ours['coefficient']:.3f}\,C^{{{ours['exponent']:.3f}}}$",
    )
    ax.plot(
        compute,
        official["coefficient"] * compute ** official["exponent"],
        color="#555555",
        linestyle="--",
        linewidth=3,
        label=rf"Marin official: ${official['coefficient']:.3f}\,C^{{{official['exponent']:.3f}}}$",
    )
    ax.scatter(
        points.compute_pflop_days,
        points.paloma_c4_en_loss,
        marker="x",
        s=140,
        linewidth=3,
        color="#6F3FA5",
        zorder=4,
    )
    ax.scatter(
        [holdout["compute_pflop_days"]],
        [holdout["paloma_c4_en_loss"]],
        marker="*",
        s=180,
        color="#D76B00",
        edgecolor="white",
        linewidth=0.5,
        label=f"Marin official {holdout['scale_label']} holdout",
        zorder=4,
    )
    for point in points.itertuples():
        ax.annotate(
            f"{point.scale_millions}M",
            (point.compute_pflop_days, point.paloma_c4_en_loss),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=16,
        )
    ax.annotate(
        f"{holdout['scale_label']} holdout",
        (holdout["compute_pflop_days"], holdout["paloma_c4_en_loss"]),
        xytext=(-112, 18),
        textcoords="offset points",
        color="#B75A00",
        fontsize=15,
    )

    completed_candidates = sorted(
        (candidate for candidate in candidates if candidate["paloma"] is not None),
        key=lambda candidate: candidate["scale"],
    )
    if completed_candidates:
        ax.plot(
            [candidate["compute"] for candidate in completed_candidates],
            [candidate["paloma"] for candidate in completed_candidates],
            color="#C43C4B",
            marker="D",
            markersize=8,
            linewidth=2.5,
            label="VertiKV",
            zorder=5,
        )
    candidate_deltas: dict[int, float] = {}
    for candidate in candidates:
        compute_coordinate = candidate["compute"]
        paloma_loss = candidate["paloma"]
        if paloma_loss is not None:
            same_scale = points.loc[points.scale_millions == candidate["scale"]]
            if len(same_scale) != 1:
                raise ValueError("baseline loss config must contain exactly one same-scale point")
            official_same_scale_loss = float(
                same_scale.paloma_c4_en_loss.iloc[0]
                - same_scale.minus_official_loss.iloc[0]
            )
            ax.annotate(
                f"{candidate['label']}\n{paloma_loss:.4f}",
                (compute_coordinate, paloma_loss),
                xytext=(12, -12),
                textcoords="offset points",
                color="#A5303E",
                fontsize=11,
                va="top",
            )
            candidate_deltas[candidate["scale"]] = paloma_loss - official_same_scale_loss
        elif compute_coordinate is not None:
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            ax.scatter(
                [compute_coordinate],
                [-0.065],
                transform=trans,
                marker="D",
                s=85,
                color="#C43C4B",
                clip_on=False,
                zorder=5,
            )
            ax.annotate(
                f"{candidate['label']}\nPaloma C4-en not run",
                xy=(compute_coordinate, -0.065),
                xycoords=trans,
                xytext=(35, -2),
                textcoords="offset points",
                color="#A5303E",
                fontsize=11,
                va="center",
            )

    ax.set_xscale("log")
    ax.set_title("Same-recipe scaling curves + official holdout", fontsize=18)
    ax.set_xlabel(r"Training compute $C_{\mathrm{full}}$ (PFLOP-days)", fontsize=16)
    ax.set_ylabel("Paloma C4-en validation loss", fontsize=17)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=12, loc="upper right")

    scales = points.scale_millions.astype(int).to_numpy()
    x = np.arange(len(scales))
    width = 0.24
    official_deltas = np.zeros(len(scales))
    baseline_deltas = points.minus_official_loss.to_numpy()
    vertikv_deltas = np.array([candidate_deltas.get(int(scale), np.nan) for scale in scales])
    dax.bar(x - width, official_deltas, width, color="#777777", label="Official")
    dax.bar(x, baseline_deltas, width, color="#8E6BB3", label="Baseline")
    dax.bar(x + width, vertikv_deltas, width, color="#C43C4B", label="VertiKV")
    dax.axhline(0, color="#555555", linewidth=1.5)
    for positions, values in (
        (x - width, official_deltas),
        (x, baseline_deltas),
        (x + width, vertikv_deltas),
    ):
        for position, value in zip(positions, values):
            if np.isfinite(value):
                dax.text(
                    position,
                    value - 0.0005 if value < 0 else value + 0.00035,
                    f"{value:.4f}",
                    ha="center",
                    va="top" if value < 0 else "bottom",
                    fontsize=10,
                )
    missing_paloma = [candidate["label"] for candidate in candidates if candidate["paloma"] is None]
    if missing_paloma:
        dax.text(
            0.02,
            0.04,
            f"{', '.join(missing_paloma)}: no same-metric\nfinal-loss difference yet",
            transform=dax.transAxes,
            color="#9F2F3C",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF2F3", "edgecolor": "#D9828C"},
        )
    dax.set_title("Final-checkpoint difference", fontsize=18)
    dax.set_ylabel("Run loss − official loss", fontsize=17)
    dax.set_xlabel("Model scale", fontsize=16)
    dax.set_xticks(x, [f"{scale}M" for scale in scales])
    dax.set_ylim(float(np.nanmin(np.r_[baseline_deltas, vertikv_deltas])) - 0.006, 0.004)
    dax.legend(frameon=False, fontsize=11, loc="lower right")
    dax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, output_dir, "03_loss_scaling_plus_candidate")


def figure_macro(
    macros: pd.DataFrame,
    candidates: list[dict],
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(13.28, 9.14))
    ax.plot(
        macros.scale_millions,
        macros.official_macro_percent,
        "o--",
        color="#555555",
        markerfacecolor="white",
        markersize=10,
        linewidth=3,
        label="Official Marin AdamW 1x",
    )
    ax.plot(
        macros.scale_millions,
        macros.baseline_macro_percent,
        "o-",
        color="#2874C6",
        markersize=10,
        linewidth=3,
        label="Baseline reproduction",
    )
    completed_candidates = sorted(candidates, key=lambda candidate: candidate["scale"])
    candidate_macros = [float(np.mean(candidate["scores"])) for candidate in completed_candidates]
    ax.plot(
        [candidate["scale"] for candidate in completed_candidates],
        candidate_macros,
        "D-",
        color="#C43C4B",
        markersize=10,
        linewidth=3,
        label="VertiKV",
        zorder=5,
    )
    for candidate, candidate_macro in zip(completed_candidates, candidate_macros):
        annotation_x = 40 if candidate["scale"] == 300 else 22
        annotation_y = 8 if candidate["scale"] == 300 else 18
        ax.annotate(
            f"{candidate_macro:.2f}%",
            (candidate["scale"], candidate_macro),
            xytext=(annotation_x, annotation_y),
            textcoords="offset points",
            color="#C43C4B",
            fontsize=15,
            arrowprops={"arrowstyle": "-", "color": "#C43C4B"},
        )
    for point in macros.itertuples():
        ax.annotate(
            f"{point.official_macro_percent:.2f}%",
            (point.scale_millions, point.official_macro_percent),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=15,
            color="#444444",
        )
        ax.annotate(
            f"{point.baseline_macro_percent:.2f}%",
            (point.scale_millions, point.baseline_macro_percent),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            fontsize=15,
            color="#2874C6",
        )
    ax.set_title("Marin Downstream Cross-check: Official vs Baseline vs VertiKV", fontsize=23, pad=16)
    ax.set_xlabel("Model scale", fontsize=19)
    ax.set_ylabel("10-task macro score (%)", fontsize=20)
    ax.set_xticks(
        macros.scale_millions,
        [f"{value}M" for value in macros.scale_millions],
        fontsize=18,
    )
    all_scores = np.r_[macros.official_macro_percent, macros.baseline_macro_percent, candidate_macros]
    ax.set_ylim(float(all_scores.min()) - 4, float(all_scores.max()) + 4)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=16, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, output_dir, "04_downstream_crosscheck_plus_candidate")


def main() -> None:
    args = parse_args()
    if args.candidate_compute_pflop_days is not None and args.candidate_compute_pflop_days <= 0:
        raise ValueError("--candidate-compute-pflop-days must be positive")
    additional_lengths = {
        len(args.additional_candidate_scores),
        len(args.additional_candidate_label),
        len(args.additional_candidate_scale_millions),
        len(args.additional_candidate_compute_pflop_days),
        len(args.additional_candidate_paloma_loss),
    }
    if len(additional_lengths) != 1:
        raise ValueError("all --additional-candidate-* options must occur the same number of times")
    baseline = pd.read_csv(args.baseline_tasks)
    macros = pd.read_csv(args.baseline_macros)
    loss_config = json.loads(args.baseline_loss.read_text())
    candidates = [
        {
            "label": args.candidate_label,
            "scale": args.candidate_scale_millions,
            "scores_path": args.candidate_scores,
            "scores": load_candidate(args, baseline, args.candidate_scores),
            "compute": args.candidate_compute_pflop_days,
            "paloma": args.candidate_paloma_loss,
        }
    ]
    candidates.extend(
        {
            "label": label,
            "scale": scale,
            "scores_path": scores_path,
            "scores": load_candidate(args, baseline, scores_path),
            "compute": compute,
            "paloma": paloma,
        }
        for scores_path, label, scale, compute, paloma in zip(
            args.additional_candidate_scores,
            args.additional_candidate_label,
            args.additional_candidate_scale_millions,
            args.additional_candidate_compute_pflop_days,
            args.additional_candidate_paloma_loss,
        )
    )
    for candidate in candidates:
        if candidate["compute"] is not None and candidate["compute"] <= 0:
            raise ValueError(f"candidate compute must be positive: {candidate['label']}")
        if candidate["paloma"] is not None and candidate["compute"] is None:
            raise ValueError(f"candidate Paloma loss requires compute coordinate: {candidate['label']}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.linewidth": 1.4})
    figure_official_scores(baseline, candidates, args.output_dir)
    figure_score_delta(baseline, candidates, args.output_dir)
    figure_loss_scaling(loss_config, candidates, args.output_dir)
    figure_macro(macros, candidates, args.output_dir)

    candidate = candidates[0]["scores"]
    official = baseline[f"official_{args.candidate_scale_millions}m"].to_numpy()
    result = baseline[["task", "result_key"]].copy()
    result["official_same_scale_percent"] = official
    result["candidate_score_percent"] = candidate
    result["candidate_minus_official_pp"] = candidate - official
    for additional in candidates[1:]:
        safe_label = re.sub(r"[^a-z0-9]+", "_", additional["label"].lower()).strip("_")
        additional_official = baseline[f"official_{additional['scale']}m"].to_numpy()
        result[f"{safe_label}_score_percent"] = additional["scores"]
        result[f"{safe_label}_minus_official_pp"] = additional["scores"] - additional_official
    result.to_csv(
        args.output_dir / "candidate_incremental_values.csv",
        index=False,
        float_format="%.8f",
    )
    metadata = {
        "candidate_label": args.candidate_label,
        "candidate_scale_millions": args.candidate_scale_millions,
        "candidate_scores": str(args.candidate_scores.resolve()),
        "candidate_shared10_macro_percent": float(candidate.mean()),
        "candidate_compute_pflop_days": args.candidate_compute_pflop_days,
        "candidate_paloma_c4_en_loss": args.candidate_paloma_loss,
        "candidates": [
            {
                "label": candidate["label"],
                "scale_millions": candidate["scale"],
                "scores": str(candidate["scores_path"].resolve()),
                "shared10_macro_percent": float(np.mean(candidate["scores"])),
                "compute_pflop_days": candidate["compute"],
                "paloma_c4_en_loss": candidate["paloma"],
            }
            for candidate in candidates
        ],
        "baseline_tasks": str(args.baseline_tasks.resolve()),
        "baseline_macros": str(args.baseline_macros.resolve()),
        "baseline_loss": str(args.baseline_loss.resolve()),
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    safe_label = re.sub(r"[^a-z0-9]+", "_", args.candidate_label.lower()).strip("_")
    print(f"FOUR_FIGURES_OK candidate={safe_label} shared10_macro={candidate.mean():.6f}")


if __name__ == "__main__":
    main()
