# Marin1 下游准确率图

图例按用户要求统一为 `Our reproduction on H200` 与 `VertiKV`。训练硬件等原始信息仍在 scaling 数据 CSV 中保留；图例名称不改写原始运行记录。

仿照原 `marin/plots`：等权 macro scaling、逐任务准确率热图、VertiKV 减 baseline 的百分点差值热图，并增加逐任务随模型规模的曲线。所有图均输出 PNG/PDF。

保留 paper10 与 core13，tokenizer / shots / acc 或 acc_norm 均遵循各自固定合同，分别绘制，不跨 suite 混合。shared10 从 core13 中抽取原 Marin plots 对应十项（去掉 LSAT、CommonsenseQA 和 HellaSwag 10-shot）。

shared10 图额外沿用旧 `marin/plots` 中官方 Marin AdamW 1x 的 130M、300M、520M 发布参考分数，在同一共同有效任务集上平均。官方只有三个规模，1.2B 不补值；其余 suite 不混入此参考系列。来源 `official_shared10_reference.csv`，这是旧图的已归档论文参考，不是本次 H200 新测结果。

macro 为所有八组模型共同有效任务的固定等权平均，任务集合见 `matched_macro_accuracy.csv`。新 1.2B baseline 的 BoolQ 标签与完整样本数已验证，当前共同有效任务恢复为 Paper10 10 项、Core13 13 项、Shared10 10 项。缺失任务不使用零或猜测填补。

1.2B baseline 与 VertiKV 均采用最新完成的 seed 0 / 对齐协议完整结果，分别于 2026-10-09、2026-10-10 (UTC) 完成训练。VertiKV 已替换此前完成的 run；完整评测和结果包已核验，全部分数绑定最终 step 23040 checkpoint。不同运行的趋势和差值作为描述性比较。

520M VertiKV 的 suite 汇总标记缺失；此处使用绑定 checkpoint 的 EVAL_CONTRACT 与单任务 SUCCESS，核验每份 results.json SHA256 和完整样本数。画出有效单任务分数不意味着整套 pipeline 的最终导出标记已成功。

| Suite | 固定共同有效任务数 |
|---|---:|
| paper10 | 10 |
| core13 | 13 |
| shared10 | 10 |

图目录：`plots/downstream_results`。主图 `macro_accuracy_scaling.png/pdf`；各 suite 的 `*_accuracy_heatmaps` 包含 baseline、VertiKV、差值三张热图，`*_task_accuracy_scaling` 为逐任务曲线。

数据：`all_task_accuracy.csv`、`matched_macro_accuracy.csv`、`excluded_or_missing_tasks.csv`。

复现：

```bash
python3 plots/code/plot_downstream.py
```
