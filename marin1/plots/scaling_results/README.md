# Scaling 两个版本

这里仅保留两个图目录，每个目录有三组 PNG/PDF：validation loss scaling、training loss scaling、training loss 曲线。

| 版本 | 规模 | Validation scaling | Training scaling | 训练曲线 |
|---|---|---|---|---|
| 不含 1.2B | 130M、300M、520M | [PNG](without_1p2b/validation_loss_scaling.png) / [PDF](without_1p2b/validation_loss_scaling.pdf) | [PNG](without_1p2b/training_loss_scaling.png) / [PDF](without_1p2b/training_loss_scaling.pdf) | [PNG](without_1p2b/training_loss_curves.png) / [PDF](without_1p2b/training_loss_curves.pdf) |
| 含 1.2B | 130M、300M、520M、1.2B | [PNG](with_1p2b/validation_loss_scaling.png) / [PDF](with_1p2b/validation_loss_scaling.pdf) | [PNG](with_1p2b/training_loss_scaling.png) / [PDF](with_1p2b/training_loss_scaling.pdf) | [PNG](with_1p2b/training_loss_curves.png) / [PDF](with_1p2b/training_loss_curves.pdf) |

两版分别拟合三个或四个规模；四规模版包括 seed 6198 / 旧协议的历史 1.2B baseline。原始数据及拟合参数见 [三规模数据](../data/scaling/without_1p2b/README.md) 和 [四规模数据](../data/scaling/with_1p2b/README.md)。完整图表入口：[plots/README.md](../README.md)。
