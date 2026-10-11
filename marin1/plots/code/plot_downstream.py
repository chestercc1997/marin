#!/usr/bin/env python3
"""Plot checkpoint-bound accuracy results in the existing Marin plot style."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIZES = ("130m", "300m", "520m", "1.2b")
VARIANTS = ("baseline", "vertikv")
LABELS = {"baseline": "Our reproduction on H200", "vertikv": "VertiKV"}
COLORS = {"baseline": "#2878B5", "vertikv": "#E87524"}


def read(path):
    return json.loads(path.read_text())




def write_csv(path, rows, fieldnames=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)




def save(fig, out, name):
    fig.tight_layout()
    update = read(ROOT / "plots/data/UPDATE.json")
    base_date = update['baseline']['training_completed_at_utc'][:10]
    vert_date = update['vertikv']['training_completed_at_utc'][:10]
    fig.text(.5, -.015, f"1.2B final runs (UTC): baseline {base_date}; VertiKV {vert_date}; both seed 0. Independent-run comparisons.",
             ha="center", fontsize=8, color="#555555")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def key(row):
    return row["task"], row["shots"], row["metric"]


def draw_suite(rows, tasks, out, suite, title, official=None):
    lookup = {(r["size"], r["variant"], key(r)): r for r in rows}
    common = [t for t in tasks if all(lookup[s, v, t]["valid"] for s in SIZES for v in VARIANTS)]
    assert common, f"No common valid tasks: {suite}"
    summary = []
    for size in SIZES:
        for variant in VARIANTS:
            values = [lookup[size, variant, t]["score"] for t in common]
            summary.append(dict(suite=suite, size=size, variant=variant, task_count=len(common),
                                task_set=";".join(f"{t[0]}_{t[1]}shot" for t in common),
                                macro_accuracy_percent=100 * float(np.mean(values))))
    matrices = {v: np.asarray([[100 * lookup[s, v, t]["score"] if lookup[s, v, t]["valid"] else np.nan
                               for s in SIZES] for t in tasks]) for v in VARIANTS}
    matrices["delta"] = matrices["vertikv"] - matrices["baseline"]
    fig, axes = plt.subplots(1, 3, figsize=(15, max(5.2, len(tasks) * .37)))
    for ax, variant in zip(axes, ("baseline", "vertikv", "delta")):
        matrix = matrices[variant]
        delta = variant == "delta"
        limit = max(1., float(np.ceil(np.nanmax(np.abs(matrix))))) if delta else 100.
        cmap = plt.get_cmap("RdBu" if delta else "Purples").copy()
        cmap.set_bad("#eeeeee")
        image = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=-limit if delta else 0, vmax=limit)
        ax.set_xticks(range(4), [s.upper() for s in SIZES])
        ax.set_yticks(range(len(tasks)), [f"{t[0].replace('_', ' ')} ({t[1]}-shot)" for t in tasks])
        ax.set_title("VertiKV − baseline (pp)" if delta else LABELS[variant])
        for i in range(len(tasks)):
            for j in range(4):
                value = matrix[i, j]
                color = "white" if np.isfinite(value) and (abs(value) > .65 * limit if delta else value > 60) else "#222222"
                ax.text(j, i, "NA" if np.isnan(value) else f"{value:+.1f}" if delta else f"{value:.1f}",
                        ha="center", va="center", fontsize=8, color=color)
        fig.colorbar(image, ax=ax, fraction=.04, pad=.025).set_label("Percentage points" if delta else "Accuracy (%)")
    fig.suptitle(title + ": task accuracy", fontsize=12)
    save(fig, out, suite + "_accuracy_heatmaps")
    fig, axes = plt.subplots(int(np.ceil(len(tasks) / 4)), 4, figsize=(14, int(np.ceil(len(tasks) / 4)) * 2.65), squeeze=False)
    for i, task in enumerate(tasks):
        ax = axes.flat[i]
        if official:
            ys = [100 * official[s, task[0]]["score"] for s in SIZES[:3]]
            ax.plot(range(3), ys, color="#777777", marker="s", ls="--", lw=1.1, label="Official Marin AdamW 1x")
        for variant in VARIANTS:
            ys = matrices[variant][i]
            ax.plot(range(4), ys, color=COLORS[variant], marker="o" if variant == "baseline" else "^", lw=1.5, label=LABELS[variant])
            if variant == "baseline" and np.isfinite(ys[-1]) and lookup['1.2b', variant, task]['historical_reference']:
                ax.plot(3, ys[-1], marker="D", markerfacecolor="white", markeredgecolor=COLORS[variant], ms=6)
        ax.set_title(f"{task[0].replace('_', ' ')} · {task[1]}-shot / {task[2]}", fontsize=9)
        ax.set_xticks(range(4), [s.upper() for s in SIZES], fontsize=8)
        ax.set_ylabel("Accuracy (%)", fontsize=8)
        ax.grid(axis="y", alpha=.22)
        ax.margins(y=.15)
    for ax in list(axes.flat)[len(tasks):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle(title + ": measured accuracy by model scale", fontsize=12)
    save(fig, out, suite + "_task_accuracy_scaling")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "plots/data/downstream")
    parser.add_argument("--output", type=Path, default=ROOT / "plots/downstream_results")
    parser.add_argument("--data-output", type=Path, default=ROOT / "plots/data/downstream")
    args = parser.parse_args()
    figures, out = args.output.resolve(), args.data_output.resolve()
    figures.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    protocol = read(ROOT / "plots/data/reference/evaluation_protocol.json")
    protocol["suites"] = {name: settings for name, settings in protocol["suites"].items() if name in ("paper10", "core13")}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    rows = list(csv.DictReader((args.data / "all_task_accuracy.csv").open()))
    for row in rows:
        row["valid"] = row["valid"] == "True"
        row["historical_reference"] = row["historical_reference"] == "True"
        row["shots"] = int(row["shots"])
        row["score"] = float(row["score"]) if row["score"] else ""
    write_csv(out / "all_task_accuracy.csv", rows)
    titles = {"paper10": "Paper10 · HF tokenization", "core13": "Core13 · Levanter tokenization",
              "shared10": "Shared-10 · Levanter tokenization"}
    suites = {name: [(t["task"], t["shots"], t["primary_metric"]) for t in cfg["tasks"]] for name, cfg in protocol["suites"].items()}
    suites["shared10"] = [t for t in suites["core13"] if t[0] not in ("agieval_lsat_ar", "commonsense_qa") and t[:2] != ("hellaswag", 10)]
    assert len(suites["shared10"]) == 10
    old_order = ("lambada_openai", "openbookqa", "winogrande", "piqa", "boolq", "wsc273", "hellaswag", "arc_challenge", "arc_easy", "copa")
    suites["shared10"].sort(key=lambda t: old_order.index(t[0]))
    official_path = ROOT / "plots/data/reference/official_shared10_scores.csv"
    official_rows = list(csv.DictReader(official_path.open()))
    official = {(r["size"].lower(), r["task"]): dict(r, score=float(r["score"])) for r in official_rows}
    assert len(official_rows) == len(official) == 30
    for size in SIZES[:3]:
        for task, shots, metric in suites["shared10"]:
            assert official[size, task]["metric"] == metric
    write_csv(out / "official_shared10_reference.csv", official_rows)
    summaries = []
    for suite, tasks in suites.items():
        source_suite = "core13" if suite == "shared10" else suite
        chosen = [r for r in rows if r["suite"] == source_suite and key(r) in tasks]
        summaries.extend(draw_suite(chosen, tasks, figures, suite, titles[suite], official if suite == "shared10" else None))
    write_csv(out / "matched_macro_accuracy.csv", summaries)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, suite in zip(axes.flat, suites):
        data = [r for r in summaries if r["suite"] == suite]
        if suite == "shared10":
            task_labels = set(data[0]["task_set"].split(";"))
            common = [t for t in suites[suite] if f"{t[0]}_{t[1]}shot" in task_labels]
            ys = [100 * float(np.mean([official[size, t[0]]["score"] for t in common])) for size in SIZES[:3]]
            ax.plot(range(3), ys, color="#777777", marker="s", ls="--", lw=1.5, label="Official Marin AdamW 1x")
        for variant in VARIANTS:
            ys = [next(r["macro_accuracy_percent"] for r in data if r["size"] == size and r["variant"] == variant) for size in SIZES]
            ax.plot(range(4), ys, color=COLORS[variant], marker="o" if variant == "baseline" else "^", lw=1.9, label=LABELS[variant])
            for x, y in enumerate(ys):
                other_y = next(r["macro_accuracy_percent"] for r in data if r["size"] == SIZES[x] and r["variant"] != variant)
                above = y > other_y or (y == other_y and variant == "vertikv")
                ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, 7 if above else -14),
                            textcoords="offset points", ha="center", color=COLORS[variant], fontsize=8)
            if variant == "baseline" and any(r['historical_reference'] for r in rows if r['size']=='1.2b' and r['variant']=='baseline'):
                ax.plot(3, ys[-1], marker="D", markerfacecolor="white", markeredgecolor=COLORS[variant], ms=7)
        ax.set_xticks(range(4), [s.upper() for s in SIZES])
        ax.set_title(titles[suite] + f" · {data[0]['task_count']} common valid tasks", fontsize=10)
        ax.set_ylabel("Equal-weight macro accuracy (%)")
        ax.grid(axis="y", alpha=.25)
        ax.margins(y=.16)
        ax.legend(frameon=False, fontsize=8)
    save(fig, figures, "macro_accuracy_scaling")
    invalid = [r for r in rows if not r["valid"]]
    write_csv(out / "excluded_or_missing_tasks.csv", invalid, fieldnames=list(rows[0]))
    lines = ["# Marin1 下游准确率图", "", "图例按用户要求统一为 `Our reproduction on H200` 与 `VertiKV`。训练硬件等原始信息仍在 scaling 数据 CSV 中保留；图例名称不改写原始运行记录。", "",
             "仿照原 `marin/plots`：等权 macro scaling、逐任务准确率热图、VertiKV 减 baseline 的百分点差值热图，并增加逐任务随模型规模的曲线。所有图均输出 PNG/PDF。", "",
             "保留 paper10 与 core13，tokenizer / shots / acc 或 acc_norm 均遵循各自固定合同，分别绘制，不跨 suite 混合。shared10 从 core13 中抽取原 Marin plots 对应十项（去掉 LSAT、CommonsenseQA 和 HellaSwag 10-shot）。", "",
             "shared10 图额外沿用旧 `marin/plots` 中官方 Marin AdamW 1x 的 130M、300M、520M 发布参考分数，在同一共同有效任务集上平均。官方只有三个规模，1.2B 不补值；其余 suite 不混入此参考系列。来源 `official_shared10_reference.csv`，这是旧图的已归档论文参考，不是本次 H200 新测结果。", "",
             "macro 为所有八组模型共同有效任务的固定等权平均，任务集合见 `matched_macro_accuracy.csv`。新 1.2B baseline 的 BoolQ 标签与完整样本数已验证，当前共同有效任务恢复为 Paper10 10 项、Core13 13 项、Shared10 10 项。缺失任务不使用零或猜测填补。", "",
             "1.2B baseline 与 VertiKV 均采用最新完成的 seed 0 / 对齐协议完整结果，分别于 2026-10-09、2026-10-10 (UTC) 完成训练。VertiKV 已替换此前完成的 run；完整评测和结果包已核验，全部分数绑定最终 step 23040 checkpoint。不同运行的趋势和差值作为描述性比较。", "",
             "520M VertiKV 的 suite 汇总标记缺失；此处使用绑定 checkpoint 的 EVAL_CONTRACT 与单任务 SUCCESS，核验每份 results.json SHA256 和完整样本数。画出有效单任务分数不意味着整套 pipeline 的最终导出标记已成功。", "",
             "| Suite | 固定共同有效任务数 |", "|---|---:|"]
    for suite in suites:
        lines.append(f"| {suite} | {next(r['task_count'] for r in summaries if r['suite']==suite)} |")
    lines += ["", f"图目录：`{figures.relative_to(ROOT)}`。主图 `macro_accuracy_scaling.png/pdf`；各 suite 的 `*_accuracy_heatmaps` 包含 baseline、VertiKV、差值三张热图，`*_task_accuracy_scaling` 为逐任务曲线。", "",
              "数据：`all_task_accuracy.csv`、`matched_macro_accuracy.csv`、`excluded_or_missing_tasks.csv`。", "", "复现：", "", "```bash",
              "python3 plots/code/plot_downstream.py", "```"]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    (out / "verification.json").write_text(json.dumps(dict(
        task_rows=len(rows), valid_rows=sum(r["valid"] for r in rows),
        excluded_or_missing_rows=len(invalid),
        fixed_task_sets={suite: next(r["task_count"] for r in summaries if r["suite"] == suite) for suite in suites},
        source="portable sanitized accuracy tables",
    ), indent=2) + "\n")
    print(json.dumps(dict(task_rows=len(rows), valid=sum(r["valid"] for r in rows), excluded_or_missing=len(invalid)), indent=2))


if __name__ == "__main__":
    main()
