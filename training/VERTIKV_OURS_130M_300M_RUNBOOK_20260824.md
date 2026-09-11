# VertiKV Ours（用户称方法 E）Marin 130M/300M 运行手册

更新时间：2026-08-25（Asia/Shanghai）

## 结论与执行架构

- 方法定义以 `/root/vertikv-supplementary/VertiKV.pdf` 当前论文的 **Ours** 为准；不把旧实验分支 `gate_e` 当作最终模型。
- 四机均为 8×Tesla V100-SXM2-32GB，总计 32 GPU：K39 `192.0.2.10`、K42 `.143`、K51 `.144`、K53 `.145`。
- 集群没有 Slurm；训练使用已经验证的 **Ray gang placement + 每 GPU 一个 JAX process + NCCL over eth0**。K39 是 Ray/JAX driver，NFS checkpoint 根位于 `/mnt/marin-checkpoints`。
- 长任务全部由 tmux 托管。SSH 只用于人工进入；训练本身不依赖 SSH agent、主机别名或热点。

## Ours 公式

每层、每个 `Z ∈ {K,V}` 分别有 write/read head-wise sigmoid gate，以及一个学习的 retention logit：

```text
alpha_Z = sigmoid(rho_Z)
M_Z[l] = (1 - alpha_Z * G_Z_write[l]) * M_Z[l-1] + G_Z_write[l] * Z[l]
Z_tilde[l] = (1 - G_Z_read[l]) * Z[l] + G_Z_read[l] * RMSNorm_no_affine(M_Z[l])
```

写入先于读取，融合发生在 RoPE 和 causal attention 之前。状态仅沿网络深度传播，每次 forward 从零开始，forward 后丢弃，不引入随序列长度增长的额外 KV cache。

初始化与优化器：VertiKV 是 Marin baseline 的受控架构变体，完整扩展模型从随机初始化开始重新预训练，不载入预训练 baseline 权重。Marin backbone 的结构和初始化实现不改；gate weight 与 Marin Q/K/V 同尺度非零初始化，write bias `0`、read bias `-2`、retention logit `0`。AdamW 更新 backbone 与全部 VertiKV 新增参数，所有参数沿用对应 Marin baseline 的峰值 LR（130M/300M 均为 `0.008`）、weight decay、beta、epsilon、梯度裁剪和 cosine schedule。所有 smoke 使用 full schedule 的前缀，不把 2,000-step warmup 压缩到 5/50 step。

## Marin 训练合同

| 模型 | baseline recipe reference | D / FFN | 层 / 头 / KV 头 | 新增参数 | 全模型峰值 LR | full steps |
|---|---:|---:|---:|---:|---:|---:|
| 130M | `OptimizerStudy/adamw_130m_1@3a0d8597...` | 512 / 2048 | 32 / 8 / 8 | 525,376 | 0.008 | 5,120 |
| 300M | `OptimizerStudy/adamw_300m_1@56acfe1d...` | 768 / 3072 | 32 / 12 / 12 | 1,181,248 | 0.008 | 11,520 |

V100 使用 FP16 policy `p=f32,c=f16`；主优化器与相应 Marin baseline 合同保持一致。

## 当前验证状态

- 2026-08-25 用户澄清实验定义：VertiKV 必须与 baseline 一样从头预训练完整模型；此前将“不要改动基座模型参数”误解为冻结 backbone 的尝试已经停止并隔离。
- VertiKV 公式、baseline 兼容、前后向梯度、NamedArray microbatch、全参数优化：6/6 通过。
- optimizer step 审计确认 backbone、gate 和 retention 都产生非零更新，并共享 Marin baseline LR schedule。
- 四节点源码：Ray 原子同步并逐文件 SHA-256 验证通过。
- 旧的 32 卡 smoke10/smoke100/full 工件不再有效，已整体隔离。
- 冻结式 32 卡 smoke/full 工件已移入 `20260825_frozen_backbone_misinterpretation`，不用于报告。
- 纠正后的 130M 全参数预训练已通过 32 卡 smoke10 和 smoke100：smoke10 step 9 `loss=11.7`；smoke100 的观测从 `11.7` 稳定下降到 `8.96`，稳态约 `6.3–8.1 s/step`。
- 130M full 已于 2026-08-25 12:38（Asia/Shanghai）从随机初始化启动；首次尝试在 step 256 checkpoint 遇到一次 NFS `fsync` EIO，最后完整 checkpoint 为 step 125。四节点随后 16 MiB fsync 复测均通过。
- 为减少 checkpoint 开销和 NFS 写入暴露，130M/300M full 改为每 60 分钟保存临时恢复点、每 1,024 steps 保留永久 checkpoint；模型、优化器、数据和 LR schedule 不变。失败后从完整 step 125 恢复。
- full 前有自动 loss 门禁：loss 必须有限、smoke 最大值不超过 20、末值不超过 12。
- 下游评测 smoke：7/10 family 首次通过；SocialIQA、MMLU、Arithmetic 已固定到 K53 并自动重试（共享结果目录见下文）。

无效或异常尝试均被保留在：

```text
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/failed_attempts/
```

历史无效 32 卡工件分别位于 `20260825_unfrozen_backbone_compressed_warmup` 和 `20260825_frozen_backbone_misinterpretation`；均只做可恢复移动，没有删除。

## 脚本

```text
/root/marin/vertikv_marin/model.py
/root/marin/vertikv_marin/optimizer.py
/root/marin/training/tools/run_vertikv_ours_v100_ray32.py
/root/marin/training/tools/run_vertikv_stage.sh
/root/marin/training/tools/run_vertikv_training_pipeline.sh
/root/marin/training/tools/run_vertikv_downstream_family.py
/root/marin/training/tools/run_vertikv_downstream_ray.py
/root/marin/training/tools/run_vertikv_downstream.sh
/root/marin/training/tools/aggregate_vertikv_downstream.py
```

完整流水线具有幂等 checkpoint/合同检查，重复启动会跳过已经完成的 stage：

```bash
tmux new-session -d -s vertikv_ours_130m_300m \
  bash /root/marin/training/tools/run_vertikv_training_pipeline.sh
```

当前固定 32 卡拓扑已经通过多卡基础设施验收，`run_vertikv_stage.sh` 对 `all-32gpu` 自动使用 `--direct-32gpu`：保留网络、collective、checkpoint I/O 门禁，跳过重复的 1/8/2/16 卡训练门禁。32 卡内部仍严格执行 `smoke10 -> smoke100 -> full`。

旧的完整流水线顺序如下（仅在需要重新做缩放验收时使用）：

```text
K39-1GPU smoke10
K39-8GPU smoke10
K39+K42 2GPU smoke10
K39+K42 16GPU smoke10
K39+K42 16GPU smoke100（独立随机初始化，验证 100-step loss 趋势）
四机 32GPU smoke10
四机 32GPU smoke100（独立随机初始化，验证 100-step loss 趋势）
四机 32GPU full（独立随机初始化，从 step 0 正式预训练）
十类下游评测与聚合
```

## 路径与观察命令

训练 checkpoint：

```text
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/130m/
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/300m/
```

日志与评测：

```text
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/logs/
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/eval_smoke/
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/eval_full/130m/
/mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/eval_full/300m/
```

登录 K39 后常用命令：

```bash
tmux attach -t vertikv_ours_130m_300m
tail -f /mnt/marin-checkpoints/official_1x_v100_fp16/vertikv_ours/logs/training_pipeline.log
/root/marin/envs/marin-v100-jax052/bin/ray status --address=192.0.2.10:6379
```

离开 tmux 但不终止任务：按 `Ctrl-b`，再按 `d`。

## 下游协议

直接从 Levanter native checkpoint 加载，不要求 HF export。与论文十类 family 对齐：PIQA、HellaSwag、WinoGrande、OpenBookQA、ARC-Easy、CommonsenseQA、SocialIQA、MMLU 使用 5-shot；SciQ、Basic Arithmetic 使用 0-shot。每类保留原始 `results.json`，并生成 `family_scores.csv` 和 `summary.json`。

该实现使用当前 Marin 环境内的 EleutherAI lm-eval task 定义。它与论文 OLMES 展示协议做 family/shot 对齐，但不会把标准 lm-eval 的数值冒充为 OLMES `primary_score`；最终报告会同时记录 task、shot 和实际 metric 名称。
# Unattended full-run recovery

Full training launched through `training/tools/vertikv_k39_tmux_via_ray.py`
is guarded by default. The tmux session survives SSH/client disconnects. If a
Ray/JAX gang exits, the guardian waits 60 seconds and launches it again. Before
every launch it performs an `fsync` probe on checkpoint storage and moves only
`step-N` directories missing `metadata.json` to the sibling
`incomplete-checkpoints/<stage>/` quarantine. It then resumes from the latest
checkpoint with valid metadata. Quarantined data and `RECOVERY_AUDIT.jsonl`
are retained; recovery never deletes a checkpoint.

Smoke runs remain one-shot by default. Pass `--restart-on-failure` to guard a
smoke run as well. Full runs require `--checkpoint-root-override`, which makes
the recovery target explicit and prevents broad filesystem mutations.
