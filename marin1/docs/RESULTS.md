# 当前发布结果

[所有图](../plots/README.md) 共 13 组 PNG/PDF。Scaling 分成不含 1.2B 的三规模版，以及含历史 1.2B baseline 与 VertiKV 的四规模版；下游只保留 Paper10、Core13、Shared10。

Scaling 采用 VertiKV Fig. 3 / Appendix C 的 `C = 6ND / 8.64e19`（PFLOP-days）及 log-log OLS：`L(C) = a C^(-alpha)`。N 是实际非 embedding 参数数，D 是实际训练 token 数。横轴为对数 compute，纵轴为线性 loss。训练 loss 使用最后 100 步均值。

四规模版的 1.2B baseline 为 seed 6198 / 旧协议，其余为 seed 0 / 当前协议；历史点以空心菱形标识，四点趋势用于描述性比较。原始训练硬件记录为 NVIDIA L20X；沿用的 H200 图例名称不代表硬件已核验。

下游 macro 使用八组模型共同有效任务的固定等权平均：Paper10 9 项、Core13 12 项、Shared10 9 项。历史 baseline 的 BoolQ 无效，标 NA 并从所有组的对应 macro 中移除，不填零或估计值。Shared10 灰线为官方历史发布参考。

结果表保留模型、协议、seed、训练 token 数、指标和 checkpoint 哈希；删除服务器地址、内部路径和运行位置，run ID 使用公开模型别名。训练曲线 CSV 仅含 step、loss 与 100 步滑动均值。

参考：[VertiKV](https://github.com/chestercc1997/vertikv)，commit `e9356000c1910fce76ec4ce016425f45d0674934`；[Marin 发布结果](https://github.com/marin-community/marin/tree/97cfef3590679c41908f5b9432d853b0228aac8c/experiments/optimizer_sweep/Analysis/Results)，作为独立历史参考。

离线重画不需要训练数据、服务器快照或另一份 checkout：

```bash
bash plots/code/rebuild.sh
```
