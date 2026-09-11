# V100 Marin baseline LOSS 漂移诊断（2026-08-25）

## 结论

1. 已确认主因不是 V100 本身，也不是 VertiKV，而是 V100 launcher 曾把官方 `p=f32,c=bfloat16` 改成了 `p=f32,c=f16`，同时没有 loss scaling。这并非严格复刻 H800 配置。
2. FP16 HLO 在交叉熵反向中先用 FP32 计算，再把 `32×4096×128256` 的 dense logits gradient 转成 FP16。典型非目标词梯度约为 `1/(131072×128256)≈5.95e-11`，低于 FP16 最小 subnormal `5.96e-8`，会大面积变成 0；BF16 的指数范围可保留这些小量级。
3. 这会让 AdamW 收到结构性失真的稀疏梯度。130M 配置同时使用 `epsilon=1e-20` 和上升中的 LR，因此错误会随更新累积，表现为 loss 先降、随后持续抬升，而不是立刻 NaN。
4. smoke 曾把 warmup 从官方 2000 压到 50，且验收只检查 finite/checkpoint，没有比较 loss 轨迹；这是漏检和额外干扰项。full run 已恢复 warmup=2000 仍发散，说明它不是 full run 的根因。

## 证据

- 官方配置：`training/recipes/OFFICIAL_1X_CONTRACTS.json` 和 Marin source 均为 `p=f32,c=bfloat16`、warmup 2000、global batch 128、总日程 5120 steps。
- H800 BF16：step 101 loss `6.94`，step 404 loss `4.89`。
- V100 FP16：step 99 loss `8.93`，step 403 loss `22.7`，step 433 loss `27.8`，step 510 loss `39.6`。
- V100 FP16 HLO：`training/logs/v100_staged/all-32gpu/full/rank-24/official-1x-130m-v100-all-32gpu-full/artifacts/train_step.hlo.txt` 的 `%150` 明确把 dense gradient 从 FP32 转成 FP16。
- V100 BF16 HLO：对应 `%150` 已变成 FP32→BF16；train-step HLO 有 387 行 BF16 tensor，未发现独立 FP16 tensor。
- VertiKV 与 baseline 出现同类曲线，公共 precision 路径是共同变量，方法实现不是首要嫌疑。

## 修正与预期

- 严格前缀测试保留 `p=f32,c=bfloat16`、AdamW 全参数、global batch 128、accumulation 4、warmup 2000 和完整 5120-step cosine horizon，只执行并保存前 100 updates；不能把 optimizer horizon 压成 100。
- 实测表明 dense vocab gradient 不再因 FP16 下溢丢失，loss 已恢复下降并贴近 H800 曲线；完整 5120-step baseline 应继续使用 BF16。
- V100 没有原生 BF16 Tensor Core，严格 BF16 可能明显慢于 FP16。不同 GPU、collective 拓扑和 V100 的 vanilla attention 也意味着只能要求数值轨迹复现，不能宣称 bitwise 一致。
- 如果必须使用 FP16，应另立“V100 适配配置”，加入经验证的 static/dynamic loss scaling；它不能再称为 H800 baseline 的严格复刻。

## 严格 BF16 前缀测试

- 状态：`TRAIN_RETURNED_SUCCESS`，32/32 rank 正常返回，exit status 0。
- 结果：step 58 loss `7.86`，step 79 loss `7.26`，step 93 loss `7.09`，step 98 loss `6.92`；H800 step 101 为 `6.94`，而 FP16 step 99 为 `8.93`。
- 性能：去除首轮编译后约 `9.2s/it`；FP16 约 `6.5s/it`，BF16 在 V100 上慢约 42%。
- checkpoint：step 100，`is_temporary=false`，timestamp `2026-08-25T23:36:47.159622`。
- contract：`/mnt/marin-checkpoints/official_1x_v100_bf16_strict/130m/strict100/RUN_CONTRACT.json`
- 独立输出：`/mnt/marin-checkpoints/official_1x_v100_bf16_strict/130m/strict100`
- 驱动日志：`/mnt/marin-checkpoints/official_1x_v100_bf16_strict/130m/logs/130m_all-32gpu_strict100.log`
- 备注：短前缀使用 fixed-horizon wrapper，Draccus 无法额外导出该 wrapper 的 YAML artifact；权威 JSON contract、训练、HLO 和 checkpoint 均完整，不影响数值结论。
