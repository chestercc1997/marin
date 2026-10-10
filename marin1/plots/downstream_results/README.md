# 当前下游准确率图

只保留 Paper10、Core13、Shared10 与三套件平均准确率；每组各有 PNG/PDF。V100 系列和旧日期目录已删除。

| 图 | PNG | PDF |
|---|---|---|
| 平均准确率 | [PNG](macro_accuracy_scaling.png) | [PDF](macro_accuracy_scaling.pdf) |
| Paper10 热力图 | [PNG](paper10_accuracy_heatmaps.png) | [PDF](paper10_accuracy_heatmaps.pdf) |
| Paper10 逐任务曲线 | [PNG](paper10_task_accuracy_scaling.png) | [PDF](paper10_task_accuracy_scaling.pdf) |
| Core13 热力图 | [PNG](core13_accuracy_heatmaps.png) | [PDF](core13_accuracy_heatmaps.pdf) |
| Core13 逐任务曲线 | [PNG](core13_task_accuracy_scaling.png) | [PDF](core13_task_accuracy_scaling.pdf) |
| Shared10 热力图 | [PNG](shared10_accuracy_heatmaps.png) | [PDF](shared10_accuracy_heatmaps.pdf) |
| Shared10 逐任务曲线 | [PNG](shared10_task_accuracy_scaling.png) | [PDF](shared10_task_accuracy_scaling.pdf) |

1.2B baseline 已替换为新完成的 seed 0 结果，BoolQ 有效，共同任务恢复为 Paper10 10 项、Core13 13 项、Shared10 10 项；VertiKV 仍为此前完成的结果；Shared10 灰线为官方历史发布参考。图例 `Our reproduction on H200` 沿用用户指定名称，原始训练硬件记录为 NVIDIA L20X，不能据图例核验 H200。

数据、统计口径与来源：[下游数据说明](../data/downstream/README.md)。完整图表入口：[plots/README.md](../README.md)。
