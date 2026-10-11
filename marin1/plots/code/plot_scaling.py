#!/usr/bin/env python3
"""Reproduce both scaling versions from portable, sanitized result tables."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIZES = {"130m": 512, "300m": 768, "520m": 1024, "1.2b": 1536}

def read_points(path):
    rows = list(csv.DictReader(path.open()))
    for row in rows:
        for key in ("compute_6nd_pflop_days", "paloma_c4_en_loss", "last_100_steps_mean"):
            if key in row:
                row[key] = float(row[key])
        if "seed" in row:
            row["seed"] = int(row["seed"])
        row["historical_reference"] = row.get("historical_reference", "False") == "True"
    return rows

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def save(fig, out, name):
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)

def fit_power_law(points, loss_column):
    """Fig. 3 / Appendix C: OLS log L = log a - alpha log C, C=6ND."""
    x = np.asarray([r["compute_6nd_pflop_days"] for r in points], dtype=float)
    y = np.asarray([r[loss_column] for r in points], dtype=float)
    assert len(x) >= 2 and len(set(x)) == len(x)
    assert np.all(np.isfinite(x)) and np.all(x > 0)
    assert np.all(np.isfinite(y)) and np.all(y > 0)
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    amplitude, exponent = float(np.exp(intercept)), float(-slope)
    assert exponent > 0, "Non-decreasing loss cannot support this scaling law"
    predicted = amplitude * x ** (-exponent)
    residual = np.sum((np.log(y) - np.log(predicted)) ** 2)
    total = np.sum((np.log(y) - np.log(y).mean()) ** 2)
    return dict(amplitude=amplitude, exponent=exponent,
                log_r_squared=float(1 - residual / total),
                loss_rmse=float(np.sqrt(np.mean((y - predicted) ** 2))),
                compute_min=float(x.min()), compute_max=float(x.max()),
                n_points=len(points), scales=";".join(r["size"] for r in points))

def draw_pair(ax, reference, method, loss_column, target, group, labels, advantage=True, vertikv=None):
    # Fit identical model scales on both sides. Unpaired final results remain
    # visible as hollow markers but do not change the comparative regression.
    common = {r["size"] for r in reference} & {r["size"] for r in method}
    fits = []
    colors = ("#777777", "#2878B5") if group == "official_vs_baseline" else ("#2878B5", "#E87524")
    series = list(zip((reference, method), labels, colors))
    if vertikv is not None:
        common &= {r["size"] for r in vertikv}
        series.append((vertikv, "VertiKV", "#E87524"))
    for points, label, color in series:
        paired = sorted([r for r in points if r["size"] in common], key=lambda r: SIZES[r["size"]])
        fit = fit_power_law(paired, loss_column) if len(paired) >= 2 else None
        xs = [r["compute_6nd_pflop_days"] for r in paired]
        ys = [r[loss_column] for r in paired]
        ax.scatter(xs, ys, marker="^" if label == "VertiKV" else "x", s=46, color=color, zorder=4)
        historical = [r for r in paired if r.get("historical_reference", False)]
        for row in historical:
            ax.scatter(row["compute_6nd_pflop_days"], row[loss_column], marker="D", s=55,
                       facecolors="white", edgecolors=color, zorder=5,
                       label=f"1.2B historical baseline (seed {row['seed']})")
        if fit:
            grid = np.geomspace(fit["compute_min"], fit["compute_max"], 250)
            ax.plot(grid, fit["amplitude"] * grid ** (-fit["exponent"]), color=color, lw=1.8,
                    label=rf"{label}: ${fit['amplitude']:.3f} C^{{-{fit['exponent']:.3f}}}$")
            compute_target = (fit["amplitude"] / target) ** (1 / fit["exponent"])
            fits.append(dict(group="official_baseline_vertikv" if vertikv is not None else group,
                             series=label, metric=loss_column, **fit,
                             target_loss=target, compute_at_target=compute_target,
                             target_within_measured_compute=fit["compute_min"] <= compute_target <= fit["compute_max"]))
        else:
            ax.plot([], [], color=color, marker="x", ls="none", label=label + " (fit pending)")
        extra = [r for r in points if r["size"] not in common]
        if extra:
            ax.scatter([r["compute_6nd_pflop_days"] for r in extra], [r[loss_column] for r in extra],
                       marker="o", s=38, facecolors="none", edgecolors=color, zorder=4,
                       label=label + " unpaired (excluded from fit)")
        for row in points:
            if label == "VertiKV":
                continue  # Model-size labels are already shown on the baseline points.
            if label == labels[0] and row["size"] in common and not row.get("historical_reference", False):
                continue
            ax.annotate(row["size"].upper(), (row["compute_6nd_pflop_days"], row[loss_column]),
                        xytext=(-5, 9) if row.get("historical_reference", False) else (5, -15),
                        textcoords="offset points", fontsize=8, color=color)
    if len(fits) == 2 and advantage and all(f["target_within_measured_compute"] for f in fits):
        c_base, c_method = [f["compute_at_target"] for f in fits]
        ratio = c_base / c_method
        ax.axhline(target, color="#888888", ls="--", lw=.9)
        for fit, color in zip(fits, colors):
            ax.vlines(fit["compute_at_target"], min(r[loss_column] for r in reference + method) - .035,
                      target, color=color, ls=":", lw=1)
        ax.annotate("", (c_base, target), (c_method, target),
                    arrowprops=dict(arrowstyle="<->", lw=1.2, color="black", shrinkA=0, shrinkB=0))
        ax.annotate(f"{ratio:.2f}× at loss {target:g}", (np.sqrt(c_base * c_method), target),
                    xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
        for fit in fits:
            fit["reference_compute_over_method_compute"] = ratio
    for fit in fits:
        fit.setdefault("reference_compute_over_method_compute", "")
    ax.set_xscale("log")
    ax.set_xlabel(r"Training compute $C_{6ND}$ (PFLOP-days)")
    ax.set_ylabel("Paloma C4-en validation loss" if loss_column == "paloma_c4_en_loss" else "Final training loss (last 100-step mean)")
    ax.grid(alpha=.22)
    ax.margins(x=.12, y=.10)
    ax.legend(frameon=False, fontsize=8)
    for fit, (points, _, _) in zip(fits, series):
        fit["includes_historical_reference"] = any(r.get("historical_reference", False) for r in points if r["size"] in common)
        fit["comparison_protocol_matched"] = group == "baseline_vs_vertikv" and not any(r.get("historical_reference", False) for r in reference + method if r["size"] in common)
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-size", choices=("520m", "1.2b"), default="1.2b")
    parser.add_argument("--data", type=Path, default=ROOT / "plots/data")
    parser.add_argument("--output", type=Path, default=ROOT / "plots/scaling_results")
    args = parser.parse_args()
    version = "without_1p2b" if args.max_size == "520m" else "with_1p2b"
    out = args.output / version
    out.mkdir(parents=True, exist_ok=True)
    tables = args.data / "scaling" / version
    sizes = list(SIZES)[:3] if args.max_size == "520m" else list(SIZES)
    rows = read_points(tables / "validation_points.csv")
    training = read_points(tables / "training_points.csv")
    official = [r for r in read_points(args.data / "reference/official_scaling.csv") if r["size"] in sizes]
    official_training = [r for r in read_points(args.data / "reference/official_training_points.csv") if r["size"] in sizes]
    for points in (rows, training):
        assert {r["size"] for r in points} == set(sizes)
        assert len({(r["size"], r["variant"]) for r in points}) == len(sizes) * 2
        for r in points:
            expected = 6 * int(r["non_embedding_parameters"]) * int(r["training_tokens"]) / 8.64e19
            assert np.isclose(r["compute_6nd_pflop_days"], expected, rtol=1e-12)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    base = [r for r in rows if r["variant"] == "baseline"]
    vert = [r for r in rows if r["variant"] == "vertikv"]
    note = " Independent-run fits are descriptive."
    if args.max_size == '1.2b':
        base_date = next(r['completed_at_utc'][:10] for r in base if r['size'] == '1.2b')
        vert_date = next(r['completed_at_utc'][:10] for r in vert if r['size'] == '1.2b')
        note += f'\n1.2B final runs: baseline completed {base_date}; VertiKV completed {vert_date} (UTC).'
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    fits = draw_pair(ax, official, base, "paloma_c4_en_loss", 3.2,
                     "official_vs_baseline", ("Official Marin AdamW 1x", "Our reproduction on H200"),
                     advantage=False, vertikv=vert)
    ax.set_title("C4 validation loss: official / baseline / VertiKV")
    fig.text(.5, -.035, "Measured points + log-log OLS." + note, ha="center", fontsize=8, color="#555555")
    save(fig, out, "validation_loss_scaling")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    fig.suptitle("Training loss: official / latest completed baseline", fontsize=13)
    for ax, size in zip(axes.flat, sizes):
        row = next(r for r in training if r["size"] == size and r["variant"] == "baseline")
        curve_path = args.data / "training_curves" / (size.replace("1.2b", "1p2b") + "_baseline.csv")
        records = list(csv.DictReader(curve_path.open()))
        assert [int(r["step"]) for r in records] == list(range(1, int(row["step"]) + 1))
        curve = [r for r in records if r["trailing_100_step_mean"]]
        smooth = [float(r["trailing_100_step_mean"]) for r in curve]
        assert np.isclose(smooth[-1], row["last_100_steps_mean"], rtol=1e-12)
        reference = next(r for r in official_training if r["size"] == size)
        reference_path = args.data / "training_curves" / (size.replace("1.2b", "1p2b") + "_official.csv")
        reference_records = list(csv.DictReader(reference_path.open()))
        assert [int(r["step"]) for r in reference_records] == list(range(1, int(row["step"]) + 1))
        reference_curve = [r for r in reference_records if r["trailing_100_step_mean"]]
        reference_smooth = [float(r["trailing_100_step_mean"]) for r in reference_curve]
        assert np.isclose(reference_smooth[-1], reference["last_100_steps_mean"], rtol=1e-12)
        ax.plot([int(r["step"]) for r in reference_curve], reference_smooth, color="#777777", ls="--",
                label="Official Marin AdamW 1x", lw=1.4)
        label = f"Our reproduction on H200 (baseline; seed {row['seed']})\ncompleted {row['completed_at_utc'][:10]}"
        ax.plot([int(r["step"]) for r in curve], smooth, color="#2878B5", label=label, lw=1.4)
        ax.annotate(f"{smooth[-1]:.4f}", (int(curve[-1]["step"]), smooth[-1]),
                    xytext=(-5, 7 if smooth[-1] >= reference_smooth[-1] else -14), textcoords="offset points",
                    ha="right", color="#2878B5", fontsize=8)
        ax.annotate(f"{reference_smooth[-1]:.4f}", (int(reference_curve[-1]["step"]), reference_smooth[-1]),
                    xytext=(-5, -14 if smooth[-1] >= reference_smooth[-1] else 7), textcoords="offset points",
                    ha="right", color="#777777", fontsize=8)
        ax.set(title=size.upper(), xlabel="Completed training updates", ylabel="Training loss (100-step mean)")
        ax.grid(alpha=.2)
        ax.margins(y=.10)
        ax.legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[len(sizes):]:
        ax.set_visible(False)
    fig.text(.5, -.02, "Official and latest baseline: identical 100-update trailing means; completed updates = official global_step + 1." +
             (" 1.2B baseline completed 2026-10-09." if args.max_size == "1.2b" else ""),
             ha="center", fontsize=8, color="#555555")
    save(fig, out, "training_loss_curves")
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    fits += draw_pair(ax, official_training, [r for r in training if r["variant"] == "baseline"],
                      "last_100_steps_mean", 3.0, "official_vs_baseline",
                      ("Official Marin AdamW 1x", "Our reproduction on H200"), advantage=False,
                      vertikv=[r for r in training if r["variant"] == "vertikv"])
    ax.set_title("Training loss scaling: official / baseline / VertiKV")
    fig.text(.5, -.02, "Measured points + log-log OLS." + note, ha="center", fontsize=8, color="#555555")
    save(fig, out, "training_loss_scaling")
    write_csv(tables / "fits_6nd.csv", fits)
    print(f"Scaling {version}: {len(sizes)} scales, three PNG/PDF pairs")

if __name__ == "__main__":
    main()
