# 训练

`configs/official_1x.json` 定义 130M、300M、520M、1.2B 的固定预算、模型和优化器参数。`configs/sampling/seed-0.json` 保存 token 采样规则。`configs/data_manifest.example.json` 是格式示例，示例 token 数不表示实际数据已经就绪。

准备 `uint32` token 文件及对应 manifest，必要时使用 `tools/convert_levanter_cache.py --help` 转换 Levanter cache。Shard 路径相对于 manifest 解析，数据需满足实际预算与 readiness 校验。

在仓库根目录配置自己的输入与输出：

```bash
export MARIN1_DATA_MANIFEST="$PWD/data/data_manifest.json"
export MARIN1_RUN_ROOT="$PWD/runs"
export MARIN1_RUN_ID=example-baseline
export MARIN1_MODEL_SIZE=130m
export MARIN1_VARIANT=baseline
export MARIN1_GPU_COUNT=8
export MARIN1_NNODES=1
export MARIN1_PRECISION=bf16
export MARIN1_STAGE=preflight
python3 tools/package_deployment.py
bash start.sh
```

按照 `preflight` → `smoke10` → `smoke100` → `full` 验证并训练；`full` 使用自动训练后评测流程，因此需先按 [评测说明](EVALUATION.md) 准备环境及数据。需要单独训练时，使用 `train_start.sh` 和相应阶段变量；直接进入 full 需满足 `MARIN1_DIRECT_FULL` 校验。

多机训练在每个节点分别启动入口，设置相同节点数、GPU 数及 rendezvous 参数，各节点使用不同 `MARIN1_NODE_RANK`。`MARIN1_MASTER_ADDR` 和 `MARIN1_MASTER_PORT` 在运行时配置，不写入仓库。

同一运行的恢复保留原 run ID、数据哈希、seed 和 recipe。Baseline / VertiKV 使用相同数据与预算，新实验使用独立 run ID。SDPA 是默认后端；FlashAttention 需通过实际 GPU 验证后启用。

仓库保留 1x 的固定采样数组供离线复现。8x 大型数组不随仓库发布；需要时安装 `.[sampling]`，运行 `python3 tools/generate_sampling_plan.py --plan configs/sampling/8x/seed-0.json`。生成器核验固定 JAX 版本、component seeds 和数组 SHA256，保留原计划字节及身份。

运行输出可能包含机器信息和本地路径，留在被 Git 忽略的 `runs/` 中；发布结果使用脱敏数值表。
