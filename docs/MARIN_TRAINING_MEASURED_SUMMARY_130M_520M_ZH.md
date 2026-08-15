# Marin 130M–520M 训练与实测用时简表

## 结论

本组实验参考的是 Marin 优化器论文 **Fantastic Pretraining Optimizers and
Where to Find Them**（arXiv `2509.02046v2`）中 AdamW `1x` 最终基线，配置来源为
Marin commit `97cfef3590679c41908f5b9432d853b0228aac8c` 的
`Analysis/Results/adamw/<size>/1/result.json::best_config`。

三条曲线的数据都已训练完成，但不能表述成“三个模型全程都只用 4 卡”：

- 130M：全程 4×H800。
- 300M：先 4 卡，曾按要求切到 8 卡，最后再切回 4 卡完成。
- 520M：全程使用 4×H800，期间两次从完整 checkpoint 恢复。

GPU 数变化只改变吞吐和梯度累积次数；global batch、token 预算、学习率计划、
优化器状态和数据状态均保持不变。因此 validation-loss–compute 曲线仍可直接比较，
但三者的墙钟训练时间不能当作严格的“统一四卡性能测试”。

## 训练方法

- 从随机初始化开始，使用固定 Marin/Levanter/JAX 训练路径；不是历史 OLMo、
  Dolma17 或 PyTorch recipe-port checkpoint 的续训。
- 模型均为 32 层，序列长度 4096，Llama 3.1 tokenizer，参数使用 f32、计算使用
  bfloat16。
- 优化器为 AdamW：`beta=(0.9, 0.98)`、最大梯度范数 1.0、cosine decay 到 0。
- 训练 token 数使用 optimizer-study 的 `20 × 核心参数量` 规则，而不是
  speedrun 脚本按名义参数量估算出的较短 schedule。
- 数据混合权重为 DCLM-Baseline `3.8`、StarCoderData `0.25`、Proof-Pile-2
  `0.055`，使用锁定 revision 和 Llama 3.1 tokenization cache。
- 本地训练使用锁定的 1.2B/1x 数据子集适配，因此属于官方配方级复现，不能声称
  与官方完整语料池逐样本、逐顺序完全一致。
- 为避免训练受评测数据授权影响，训练期 Paloma/CORE eval 被关闭；表中的
  Paloma C4-en loss 是训练完成后对最终 checkpoint 统一重测得到的。

## 配置、GPU 和实测结果

| 模型 | 核心参数 | token 预算 | global batch | 总 step | 实际 GPU 路径 | 有效训练墙钟时间 | 含暂停的端到端时间 | 本地最终 C4-en loss | 官方 loss |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 130M | 134,217,728 | 2,684,354,560 | 128 | 5,120 | 4 卡 | ≈6小时31分 | ≈6小时45分 | 3.520384 | 3.529143 |
| 300M | 301,989,888 | 6,039,797,760 | 128 | 11,520 | 4卡 → 8卡 → 4卡 | ≈15小时46分 | ≈21小时32分 | 3.255531 | 3.263506 |
| 520M | 536,870,912 | 10,737,418,240 | 256 | 10,240 | 4卡 → 4卡恢复 → 4卡恢复 | ≈42小时50分 | ≈48小时11分 | 3.109074 | 3.109556 |

其中 4 卡训练时每卡 microbatch 为 1：130M/300M 使用 32 次梯度累积以保持
global batch 128，520M 使用 64 次梯度累积以保持 global batch 256。

## 用时口径

“有效训练墙钟时间”来自各训练进程日志中的实际起止时间/`elapsed`，并把 checkpoint
恢复后的多个训练段相加；它包含正常 checkpoint I/O，但不包含机器不可用、容器重建、
切卡等待等停机时间。“端到端时间”是首次有效训练开始到最终 HF checkpoint 写完的
自然时间，因此会包含这些暂停。

- 130M：成功训练段约 6小时31分；从本阶段最初启动到完成约 6小时45分。
- 300M：前 4 卡段约 9小时24分，8 卡段约 4小时01分，最后 4 卡段约
  2小时20分，合计约 15小时46分。折算约 79.1 GPU·小时。
- 520M：三个 4 卡训练段约 16小时00分、22小时23分、4小时27分，合计约
  42小时50分。折算约 171.3 GPU·小时。

由于 300M 中途使用过 8 卡，如果论文需要报告统一硬件用时，建议主表写
validation loss、token 数和训练 compute；墙钟时间放在实现说明中，并明确标注
300M 的混合 GPU 历史。

## 可复核证据

- 训练合同：`marin/training/recipes/OFFICIAL_1X_CONTRACTS.json`
- 基线选择：`marin/provenance/OPTIMIZER_BASELINE_SELECTION_PROVENANCE.json`
- 训练完成标记：
  `marin/training/runs/official_1x_adamw_subset_v1/<size>/PIPELINE_STAGE_SUCCESS.json`
- 训练日志：`marin/training/logs/official_1x_adamw_subset_v1_*.log`
- 最终 validation 结果：
  `marin/evaluation/results/final_checkpoint_paloma_c4_en_v1/<size>.json`
- 官方/本地对照表：
  `marin/plots/scaling_results/130m_520m_cfull_crosscheck/marin_official_adamw_1x_crosscheck.csv`

本文档不记录主机名、IP、用户目录、密钥或其他机器敏感信息。
