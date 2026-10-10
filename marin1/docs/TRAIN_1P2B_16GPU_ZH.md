# 1.2B baseline：16 GPU

入口为部署根目录的 `16gpu.sh`，使用一个 8 GPU master 和一个 8 GPU worker。
同一条命令由平台在两个节点执行。脚本后缀为 `.sh`。

```bash
bash "$DEPLOY_ROOT/16gpu.sh"
```

部署运行配置默认从 `runtime/16gpu.json` 读取，也可用 `--profile` 指定。
公共代码不包含训练数据、tokenizer、Paloma 原始文件或私有服务器配置。
配置必须提供 `MARIN1_RUN_ID` 和下列路径：

| 配置字段 | 内容 |
| --- | --- |
| `MARIN1_DATA_MANIFEST` | 转换后的训练 token 数据 manifest |
| `MARIN1_RUN_ROOT` | 持久化输出目录 |
| `MARIN1_EVAL_DATA_ROOT` | 离线下游数据 bundle |
| `MARIN1_TOKENIZER` | tokenizer 目录 |
| `MARIN1_PALOMA_ROOT` | Paloma C4-en 原始文件目录 |
| `MARIN1_TRAIN_DATA_READINESS` | 训练 manifest、token 数及抽样校验记录 |
| `MARIN1_EVAL_DATA_READINESS` | 离线评测 manifest 校验记录 |
| `MARIN1_HARNESS_ARCHIVE` | 可选：固定版本的 harness 源码归档 |

相对路径以配置文件所在目录为基准。平台提供节点角色、master 地址和端口。
`--dry-run` 显示训练与评测配置；`--prepare-only` 校验输入并准备评测环境。
两者均不训练。

训练固定为 baseline、seed 0、BF16、SDPA、global batch 256、每卡 microbatch 1、
梯度累积 16 次，共 23040 个 update。checkpoint 只写在
1001、2001、5001、10001、20001、23040，共六个。

每个 update 的 loss、learning rate、grad norm、tokens/s 写入训练目录的
`metrics.jsonl`。每个节点的完整启动日志写入运行目录的 `launcher-logs/`。
训练曲线会与官方记录比较；1001、2001、5001、10001、20001 做完整 C4，
10001、20001 做完整 Core13，结果保存在 `diagnostics/update-*/`。
官方 `global_step` 从 0 开始，因此完成 update 数为它加 1。
训练 loss 与 held-out C4 loss 分开比较；差值用于人工检查，不设未经验证的质量阈值。

评测环境按 Python、PyTorch、CUDA 及依赖指纹缓存在每个节点本地，
加锁准备并执行真实导入检查。保留镜像提供的 CUDA PyTorch。
失败退出码和 traceback 会同时保留在平台日志与启动日志。

训练完成后自动启动 16 GPU 共享队列，包含 90 项工作、57 个 MMLU subject。
检查任务进展和真实 GPU 利用率。全部评测与导出完成后才写入
`PIPELINE_SUCCESS.json`。训练 `SUCCESS.json` 只代表训练完成。
新的代码部署使用新的 run ID；恢复同一 run 时必须保持代码与训练身份一致。
