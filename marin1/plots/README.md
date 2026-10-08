# Marin1 图表

每组图各有一份 PNG 和 PDF。Scaling 保留两个独立版本；当前下游图只保留 Paper10、Core13、Shared10。

## Scaling 与训练 loss

`scaling_results/without_1p2b/` 只使用 130M、300M、520M，拟合不含 1.2B。

| 图 | PNG | PDF |
|---|---|---|
| Validation loss scaling | [PNG](scaling_results/without_1p2b/validation_loss_scaling.png) | [PDF](scaling_results/without_1p2b/validation_loss_scaling.pdf) |
| Training loss scaling | [PNG](scaling_results/without_1p2b/training_loss_scaling.png) | [PDF](scaling_results/without_1p2b/training_loss_scaling.pdf) |
| Training loss 曲线 | [PNG](scaling_results/without_1p2b/training_loss_curves.png) | [PDF](scaling_results/without_1p2b/training_loss_curves.pdf) |

`scaling_results/with_1p2b/` 使用 130M、300M、520M、1.2B，包含此前的 1.2B baseline 与 VertiKV 数据。

| 图 | PNG | PDF |
|---|---|---|
| Validation loss scaling | [PNG](scaling_results/with_1p2b/validation_loss_scaling.png) | [PDF](scaling_results/with_1p2b/validation_loss_scaling.pdf) |
| Training loss scaling | [PNG](scaling_results/with_1p2b/training_loss_scaling.png) | [PDF](scaling_results/with_1p2b/training_loss_scaling.pdf) |
| Training loss 曲线 | [PNG](scaling_results/with_1p2b/training_loss_curves.png) | [PDF](scaling_results/with_1p2b/training_loss_curves.pdf) |

拟合采用 VertiKV Fig. 3 的 `C = 6ND` 与 log-log OLS 幂律拟合。四规模版的 1.2B baseline 是 seed 6198 / 旧训练协议，作为历史点标注；其余是当前 seed 0 协议。训练 loss 使用最后 100 步均值。详细口径见 [三规模数据说明](data/scaling/without_1p2b/README.md) 与 [四规模数据说明](data/scaling/with_1p2b/README.md)。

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

Paper10 使用 HF tokenization，Core13/Shared10 使用 Levanter tokenization。固定共同有效任务数分别为 9、12、9；历史 baseline 的 BoolQ 无效，标 NA，并从所有模型的对应平均中移除。Shared10 由 Core13 抽取，灰线为此前用户要求保留的官方 Marin 发布参考，并非本次测量。V100 系列已从当前图、CSV 汇总与绘图入口移除。详细说明见 [下游数据说明](data/downstream/README.md)。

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
