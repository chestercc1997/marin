# Marin1 图表

每组图各有一份 PNG 和 PDF。Scaling 保留两个独立版本；当前下游图只保留 Paper10、Core13、Shared10。

当前 1.2B baseline 已使用 2026-10-09 新完成训练及完整下游测试结果重画全部相关图。两个版本的 **training loss scaling、validation loss scaling 均包含官方 Marin AdamW 1x、最新 baseline、VertiKV 三组**；随 step 的训练曲线保持官方与最新 baseline 对照。1.2B 曲线读取 `data/training_curves/1p2b_baseline.csv` 全部 23040 步，最后 100 步均值为 **2.6411455130577086**（官方为 2.645255835056305），子图标明完成日期 2026-10-09。Scaling 与下游图中的 1.2B VertiKV 已替换为最新完成的最终结果：训练完成于 2026-10-10 18:18 UTC（北京时间 10 月 11 日 02:18），完整评测及导出也已完成；C4 loss 为 **2.8892515918932764**，最后 100 步训练 loss 均值为 **2.622256569862366**。数据来源和完成时间见 [更新记录](data/UPDATE.json)。

130M、300M、520M、1.2B 的官方完整 training loss 曲线均来自固定官方 AdamW 1x 运行记录，分别含 5120、11520、10240、23040 个 update。双方均绘制实际连续100步的滚动均值；官方 `global_step` 从0计数，统一转换为完成 update 数 `global_step + 1`。数值 CSV 与官方来源链接见 [官方曲线来源](data/reference/official_training_curves.json)，不插值或用最终 loss 推造曲线。

## Scaling 与训练 loss

`scaling_results/without_1p2b/` 只使用 130M、300M、520M，拟合不含 1.2B。

| 图 | PNG | PDF |
|---|---|---|
| Validation loss scaling | [PNG](scaling_results/without_1p2b/validation_loss_scaling.png) | [PDF](scaling_results/without_1p2b/validation_loss_scaling.pdf) |
| Training loss scaling | [PNG](scaling_results/without_1p2b/training_loss_scaling.png) | [PDF](scaling_results/without_1p2b/training_loss_scaling.pdf) |
| Training loss 曲线 | [PNG](scaling_results/without_1p2b/training_loss_curves.png) | [PDF](scaling_results/without_1p2b/training_loss_curves.pdf) |

`scaling_results/with_1p2b/` 使用 130M、300M、520M、1.2B，loss scaling 对比官方、最新 baseline 和 VertiKV；1.2B baseline 使用新完成的 seed 0 数据，1.2B VertiKV 使用本次最新完成的 seed 0 最终结果。

| 图 | PNG | PDF |
|---|---|---|
| Validation loss scaling | [PNG](scaling_results/with_1p2b/validation_loss_scaling.png) | [PDF](scaling_results/with_1p2b/validation_loss_scaling.pdf) |
| Training loss scaling | [PNG](scaling_results/with_1p2b/training_loss_scaling.png) | [PDF](scaling_results/with_1p2b/training_loss_scaling.pdf) |
| Training loss 曲线 | [PNG](scaling_results/with_1p2b/training_loss_curves.png) | [PDF](scaling_results/with_1p2b/training_loss_curves.pdf) |

拟合采用 `C = 6ND` 与 log-log OLS 幂律拟合，官方与 baseline 使用相同规模及训练预算。四规模版的 1.2B baseline 已替换为 2026-10-09 完成的 seed 0 / 对齐协议结果。不同运行的拟合作为描述性比较。训练 loss 使用最后 100 步均值。详细口径见 [三规模数据说明](data/scaling/without_1p2b/README.md) 与 [四规模数据说明](data/scaling/with_1p2b/README.md)。

## 下游准确率

`downstream_results/` 直接存放图，没有日期目录或 `latest` 链接。热力图包含 baseline 准确率、VertiKV 准确率、两者差值（百分点）。

| 图 | PNG | PDF |
|---|---|---|
| 三套件平均准确率 scaling | [PNG](downstream_results/macro_accuracy_scaling.png) | [PDF](downstream_results/macro_accuracy_scaling.pdf) |
| Paper10 准确率与差值热力图 | [PNG](downstream_results/paper10_accuracy_heatmaps.png) | [PDF](downstream_results/paper10_accuracy_heatmaps.pdf) |
| Paper10 各任务准确率 | [PNG](downstream_results/paper10_task_accuracy_scaling.png) | [PDF](downstream_results/paper10_task_accuracy_scaling.pdf) |
| Core13 准确率与差值热力图 | [PNG](downstream_results/core13_accuracy_heatmaps.png) | [PDF](downstream_results/core13_accuracy_heatmaps.pdf) |
| Core13 各任务准确率 | [PNG](downstream_results/core13_task_accuracy_scaling.png) | [PDF](downstream_results/core13_task_accuracy_scaling.pdf) |
| Shared10 准确率与差值热力图 | [PNG](downstream_results/shared10_accuracy_heatmaps.png) | [PDF](downstream_results/shared10_accuracy_heatmaps.pdf) |
| Shared10 各任务准确率 | [PNG](downstream_results/shared10_task_accuracy_scaling.png) | [PDF](downstream_results/shared10_task_accuracy_scaling.pdf) |

Paper10 使用 HF tokenization，Core13/Shared10 使用 Levanter tokenization。新 baseline 的 BoolQ 标签及 3270 个完整样本已验证，固定共同有效任务数恢复为 10、13、10。Shared10 由 Core13 抽取。全部下游图仅展示 baseline、VertiKV 及两者差值，已移除官方参考点、参考线和图例。V100 系列已从当前图、CSV 汇总与绘图入口移除。详细说明见 [下游数据说明](data/downstream/README.md)。

图例沿用用户指定的 `Our reproduction on H200`。当前原始训练记录的硬件名称是 `NVIDIA L20X`，详见 `data/scaling/*/validation_points.csv` 的 `training_device` 字段；图例命名不作为硬件核验依据。

## 数据、代码与复现

```text
plots/
├── README.md                    # 所有图的入口
├── figure_index.csv             # 图名、分类及 PNG/PDF 路径
├── scaling_results/
│   ├── without_1p2b/             # 三组图：三个规模
│   └── with_1p2b/                # 三组图：四个规模
├── downstream_results/          # 七组准确率图
├── data/
│   ├── scaling/                 # 两版逐点数据、拟合参数及比较
│   └── downstream/              # 准确率、固定任务平均及来源
└── code/
    ├── plot_scaling.py
    ├── plot_downstream.py
    └── rebuild.sh               # 离线重画全部图
```

从任何目录重画当前全部图：

```bash
bash plots/code/rebuild.sh
```

图只读取仓库内 `plots/data/` 的脱敏 CSV。运行日志、服务器快照和部署配置不随仓库发布。训练曲线仅含 step、loss 和滑动均值。详细口径见 [结果说明](../docs/RESULTS.md)。
