# 当前发布结果

[所有图](../plots/README.md) 共 13 组 PNG/PDF。Scaling 分成不含 1.2B 的三规模版，以及含最新完成的 1.2B baseline 的四规模版；两个版本的 training loss scaling 与 validation loss scaling 均包含官方 Marin AdamW 1x、最新 baseline、VertiKV。随 step 的完整 training loss 曲线保持官方与最新 baseline 对照。1.2B VertiKV scaling 点及下游结果来自 2026-10-10 (UTC) 最新完成的 run，全部绑定 step 23040 最终 checkpoint。下游只保留 Paper10、Core13、Shared10。

Scaling 采用 VertiKV Fig. 3 / Appendix C 的 `C = 6ND / 8.64e19`（PFLOP-days）及 log-log OLS：`L(C) = a C^(-alpha)`。N 是实际非 embedding 参数数，D 是实际训练 token 数。横轴为对数 compute，纵轴为线性 loss。训练 loss 使用最后 100 步均值。

四规模版的 1.2B baseline 已更新为 2026-10-09 完成的 seed 0 / 对齐协议结果，C4 loss 为 2.907130221914385，官方为 2.9054462909698486。最终100步 training loss 均值本次为 2.6411455130577086，官方为 2.645255835056305。所有规模均已收齐固定官方运行的完整训练记录，双方按实际完成 update 与相同100步均值对齐。不同运行的趋势用于描述性比较。1.2B VertiKV 已采用最新完成的完整训练与评测结果：C4 loss 为 2.8892515918932764，最后 100 步训练 loss 均值为 2.622256569862366，分别比最新版 baseline 低 0.614992% 与 0.715180%；Paper10 / Core13 / Shared10 平均准确率分别为 60.699261% / 54.284555% / 60.999802%。双方 seed、数据、采样、batch、训练预算及逐步 LR 已核验一致。原始训练硬件记录为 NVIDIA L20X；沿用的 H200 图例名称不代表硬件已核验。

下游 macro 使用八组模型共同有效任务的固定等权平均：Paper10 10 项、Core13 13 项、Shared10 10 项。新 baseline 的 BoolQ 标签和完整 3270 样本已核实，恢复纳入共同任务集合。下游图仅展示 baseline、VertiKV 及两者差值。

结果表保留模型、协议、seed、训练 token 数、指标和 checkpoint 哈希；删除服务器地址、内部路径和运行位置，run ID 使用公开模型别名。训练曲线 CSV 仅含 step、loss 与 100 步滑动均值。

参考：[VertiKV](https://github.com/chestercc1997/vertikv)，commit `e9356000c1910fce76ec4ce016425f45d0674934`；[Marin 发布结果](https://github.com/marin-community/marin/tree/97cfef3590679c41908f5b9432d853b0228aac8c/experiments/optimizer_sweep/Analysis/Results)，作为独立历史参考。

离线重画不需要训练数据、服务器快照或另一份 checkout：

```bash
bash plots/code/rebuild.sh
```
