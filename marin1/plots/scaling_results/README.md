# Scaling 两个版本

这里仅保留两个图目录，每个目录有三组 PNG/PDF：validation loss scaling、training loss scaling、training loss 曲线。

两个版本的 validation loss scaling 与 training loss scaling 均包含官方 Marin AdamW 1x、最新 baseline、VertiKV 三组数据。随 step 的 training loss 曲线保持官方与最新 baseline 对照，使用双方完整训练记录及相同100步均值，官方步数统一为 `global_step + 1`。1.2B baseline 与 VertiKV 均使用最新完成的 23040 步最终结果，分别于 2026-10-09、2026-10-10 (UTC) 完成训练；图下注明完成日期。

| 版本 | 规模 | Validation scaling | Training scaling | 训练曲线 |
|---|---|---|---|---|
| 不含 1.2B | 130M、300M、520M | [PNG](without_1p2b/validation_loss_scaling.png) / [PDF](without_1p2b/validation_loss_scaling.pdf) | [PNG](without_1p2b/training_loss_scaling.png) / [PDF](without_1p2b/training_loss_scaling.pdf) | [PNG](without_1p2b/training_loss_curves.png) / [PDF](without_1p2b/training_loss_curves.pdf) |
| 含 1.2B | 130M、300M、520M、1.2B | [PNG](with_1p2b/validation_loss_scaling.png) / [PDF](with_1p2b/validation_loss_scaling.pdf) | [PNG](with_1p2b/training_loss_scaling.png) / [PDF](with_1p2b/training_loss_scaling.pdf) | [PNG](with_1p2b/training_loss_curves.png) / [PDF](with_1p2b/training_loss_curves.pdf) |

两版分别对官方、baseline、VertiKV 拟合三个或四个规模，统一使用实际非 embedding 参数与训练 token 数的 `C = 6ND`；独立运行的拟合用于描述性比较。原始数据及拟合参数见 [三规模数据](../data/scaling/without_1p2b/README.md) 和 [四规模数据](../data/scaling/with_1p2b/README.md)，官方训练来源见 [来源记录](../data/reference/official_training_curves.json)。完整图表入口：[plots/README.md](../README.md)。
