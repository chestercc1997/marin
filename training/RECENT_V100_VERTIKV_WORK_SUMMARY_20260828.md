# 近期 V100 多机训练与 VertiKV 130M 复现简报

更新时间：2026-08-28

## 1. 从 H800 迁移到 32×V100

因公司 H800 服务器近期被其他同事占用，暂时无法继续使用，已将 Marin
baseline 与 VertiKV 相关代码迁移到 K39、K42、K51、K53 四台服务器，每台
8×V100。由于没有权限使用 Slurm，最终采用 **Ray gang placement 调度 32 个
JAX 单 GPU 进程，NCCL/TCP 经私网 `eth0` 通信**，并由 K39 提供共享 NFS
checkpoint。

期间修复了节点身份冲突、Ray/NCCL 端口与网卡选择、离线 tokenizer、JAX
CPU/CUDA 双后端、batch 轴以及异步 checkpoint 完成判定等问题。四机双向私网
实测约 8.4–9.0 Gbit/s，32 卡 collective、checkpoint 写入和断点恢复均已通过。

此前经常无法连接 K39，并不是服务器宕机：故障时其内网、SSH 22 端口和主机
指纹均正常，问题位于 `cluster.example.invalid` 公网网关、NAT 端口映射或上游路由，
而且内网访问公网映射还存在 NAT hairpin 限制。现在训练控制、tmux 恢复和节点
通信均改走 `192.0.2.0/24` 私网；必要时从 K53 跳转，不再依赖不稳定的公网
入口。由于没有网关日志，目前只能定位到公网接入层，不能进一步断言具体设备。

## 2. V100 上的 loss 爆炸问题

最初为了适配没有原生 BF16 Tensor Core 的 V100，launcher 将官方
`p=f32,c=bfloat16` 静默改成了 `p=f32,c=f16`，但没有启用 loss scaling。
超大词表交叉熵中的大量微小梯度因此在 FP16 转换时下溢为 0；结合 AdamW
`epsilon=1e-20` 和 warmup 中持续升高的学习率，loss 从 step 99 的 `8.93`
上升到 step 403 的 `22.7`，表现为逐步发散。

修复方式是恢复官方 **BF16 compute + FP32 parameters**，同时保持 global batch
128、warmup 2000 和完整 5120-step cosine horizon，不再按硬件静默改变精度。
严格 100-step 验证中，V100 step 98 loss 为 `6.92`，与 H800 step 101 的
`6.94` 基本一致，随后完整训练保持稳定。

## 3. VertiKV 130M 复现进展

在组网和精度问题修复后，VertiKV 已基于 Marin 130M baseline 完成 32×V100、
5120 steps、2.684B tokens 的 BF16 训练，并完成 checkpoint、Paloma C4-en 和
下游任务验证。当前 shared-10 downstream macro 为 `45.97%`，Paloma C4-en
validation loss 为 `3.4755`。

## 130M 用时对比

| 项目 | H800 baseline | V100 baseline 严格前缀 | V100 VertiKV |
| --- | ---: | ---: | ---: |
| GPU / 拓扑 | 4×H800，单机 | 32×V100，四机 | 32×V100，四机 |
| 精度 | BF16 | BF16 | BF16 |
| 实测速度 | 4.53 s/step | 约 9.2 s/step | 平均 9.09 s/step（稳态 8.9–9.4） |
| 5120-step 用时 | 6:30:14 | 仅完成严格前缀测试 | 12:56:02 |
| 状态 | 完成 | 100-step 验证通过 | 完成 |

V100 VertiKV 的墙钟时间约为 H800 baseline 的 `1.99×`。V100 baseline BF16
前缀与 VertiKV 的 step time 接近，说明差距主要来自 V100 非原生 BF16、四机
10GbE 通信和 vanilla attention；这组数据不能单独用于归因 VertiKV 的算力开销。

