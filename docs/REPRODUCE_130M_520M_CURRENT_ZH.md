# 当前 Marin 130M/300M/520M 版本复现路径

## 1. 复现目标与边界

这份路径复现当前目录里已经完成的 Marin optimizer-paper AdamW 1x
三尺度实验：相同源码提交、数据文件集合与 SHA256、Llama 3.1 tokenizer
行为、模型结构、优化器、token budget、最终 checkpoint 验证集和论文
10-task 下游协议。

“完整复现”在这里指协议和输入可审计一致。不同驱动、GPU、JAX/XLA
版本或并行恢复边界可能改变浮点规约顺序，因此完整重训不承诺 checkpoint
逐字节相同。相同 checkpoint 重跑评测应在数值精度内一致；完整重训用第
8 节的容差验收。

本地精简包没有携带大数据、token cache、虚拟环境和模型权重。下面命令
应在一台有足够磁盘的 Linux CUDA 机器执行。推荐 4 张 H800 80GB、至少
500GB 可用磁盘；训练数据本身约 70.46GB，token cache 和 checkpoints
还会继续占用空间。

## 2. 固定版本

| 项目 | 固定值 |
|---|---|
| Marin 源码 | `97cfef3590679c41908f5b9432d853b0228aac8c` |
| 运行时 overlay | 仅兼容性改动，见 `training/protocols/SOURCE_COMPATIBILITY_OVERLAY.md` |
| 下游 harness | `lm-eval@0ba88dfebbe0eeaf8f3a005b81b3371208e9b74c` |
| tokenizer | Llama 3.1，128,256 vocab；当前文件与训练时原文件 SHA256 均为 `76e48799…` |
| 训练卡数 | 当前标准复现入口固定 4 卡，GPU `0,1,2,3` |

从 `marin/` 根目录执行，运行路径只使用相对路径：

```bash
cd marin
export MARIN_ROOT=.
```

不要把 `HF_TOKEN`、主机名、IP、SSH key 或个人目录写进仓库、命令历史或
日志。需要 gated dataset 时，只通过当前 shell 的环境变量提供 token。

## 3. 创建锁定环境

要求系统已有 `python3`、NVIDIA 驱动和 CUDA 12 兼容运行时。安装完全由
源码树中的 `uv.lock` 和保留的 uv wheel 驱动：

```bash
bash training/tools/bootstrap_current_environment.sh
```

成功标志：

```text
READY: .../envs/marin-97cfef-cuda12
```

同时检查以下证据均为 READY：

```bash
grep '^state' provenance/env_status/marin-97cfef-cuda12.status.tsv
jq -r '.state' provenance/env/ENVIRONMENT_LOCK_ISOLATION.json
jq -r '.state' provenance/env/INSTALLED_ENVIRONMENT_ISOLATION.json
jq -r '.strict_contract_ok' provenance/OFFICIAL_1X_RUNTIME_CONTRACT_VERIFICATION.json
```

预期依次为 `READY`、`READY_LOCK_ISOLATED`、
`READY_INSTALLED_ENVIRONMENT_ISOLATED`、`true`。

## 4. 下载并校验训练数据

当前训练不是 7.2TB 全量 DCLM，而是为三个 1x 训练预算锁定、并带 25%
component margin 的官方 shard subset。文件级 SHA256 是训练 gate 的一部分。

| component | Hugging Face repo | revision/commit | 文件 | 字节 |
|---|---|---|---:|---:|
| DCLM Baseline | `mlfoundations/dclm-baseline-1.0` | `a3b142c` / `a3b142c183aebe5af344955ae20836eb34dcf69b` | 256 | 65,388,558,439 |
| StarCoderData | `bigcode/starcoderdata` | `9fc30b5` / `9fc30b578cedaec69e47302df72cf00feed7c8c4` | 12 | 3,897,000,236 |
| Proof-Pile-2 | `EleutherAI/proof-pile-2` | `901a927` / `901a9273a770e9d4138c5ddd91802f9c5c6cdc4b` | 8 | 1,177,782,526 |

先在 Hugging Face 接受所需数据条款，再执行：

```bash
read -rsp 'HF token: ' HF_TOKEN; echo
export HF_TOKEN
bash training/tools/download_current_training_subset.sh
unset HF_TOKEN
```

下载可断点复用；已有文件仍会按清单尺寸和 LFS SHA256 校验。最终必须是：

```bash
jq -r '.state' provenance/OFFICIAL_1P2B_1X_SUBSET_VERIFICATION.json
# READY
sha256sum data/tokenizer/llama3_1_8b/tokenizer.json
# 76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa
jq -r '.state' provenance/LLAMA31_TOKENIZER_EQUIVALENCE.json
# READY_BEHAVIOR_EQUIVALENT
```

说明：当前 tokenizer 字节 hash 与训练时记录完全一致：
`76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa`。
当前文件也已与官方 checkpoint tokenizer 重新逐项比较。已有报告
逐项验证了 vocab、merges、added tokens、BOS/EOS 以及三个官方 checkpoint
tokenizer 的行为等价性；官方导出仅在 merges 的 JSON 表示形式上不同。
不要再对 tokenizer 内容做字段级修改或脱敏。

权威数据合同是 `data/manifests/OFFICIAL_1P2B_1X_SUBSET.json`；不要手工换
shard、revision 或混合权重。

## 5. 原生 tokenization

```bash
envs/marin-97cfef-cuda12/bin/python training/tools/run_native_tokenization.py
envs/marin-97cfef-cuda12/bin/python training/tools/refresh_training_data_gate.py \
  --root "$MARIN_ROOT" \
  --gate "$MARIN_ROOT/data/manifests/TRAINING_DATA_GATE_20260810.json"
```

验收：

```bash
jq -r '.state' provenance/NATIVE_TOKENIZATION_VERIFICATION.json
jq -r '.gate' data/manifests/TRAINING_DATA_GATE_20260810.json
```

预期为 `READY` 和 `READY_OFFICIAL_1P2B_SUBSET_INPUTS`。Proof-Pile-2 中
名为 `test`/`validation` 的目录是该官方预训练语料自身的路径；代码只对
这一 component 开启 `allow_test_in_train=True`。

## 6. 四卡训练

固定训练合同：

| 尺度 | 层/宽度/FFN/头 | core 参数 | token budget | global batch | steps | LR / WD / eps / warmup |
|---|---|---:|---:|---:|---:|---|
| 130M | 32/512/2048/8 | 134,217,728 | 2,684,354,560 | 128 | 5,120 | 0.008 / 0.1 / 1e-20 / 2,000 |
| 300M | 32/768/3072/12 | 301,989,888 | 6,039,797,760 | 128 | 11,520 | 0.008 / 0.1 / 1e-10 / 2,000 |
| 520M | 32/1024/4096/16 | 536,870,912 | 10,737,418,240 | 256 | 10,240 | 0.004 / 0.2 / 1e-10 / 1,000 |

共同设置：sequence length 4096、AdamW、beta `(0.9, 0.98)`、gradient
clip 1、cosine decay 到 0、参数 fp32/计算 bf16、mixture weights
`3.8 : 0.25 : 0.055`。4 卡只改变物理资源映射，不改变 global batch、
token budget 或 step 数。

建议在 tmux 中顺序执行：

```bash
tmux new-session -d -c . -s marin_130_300_520 \
  "MARIN_ROOT=. bash training/tools/run_marin_130_300_520_pipeline.sh"
tmux attach -t marin_130_300_520
```

成功需要三个 marker 同时存在，不能只看 tmux 或旧日志：

```bash
for size in 130m 300m 520m; do
  jq -r '[.model_size,.state,.gpu_count,.per_device_parallelism] | @tsv' \
    "training/runs/official_1x_adamw_subset_v1/$size/PIPELINE_STAGE_SUCCESS.json"
done
```

应分别得到 `EXECUTOR_RETURNED_SUCCESS`、GPU 数 4、
`per_device_parallelism=1`。最终 HF checkpoints 是 `step-5119`、
`step-11519`、`step-10239`。

当前留存实验的实测墙钟时间约为 130M 6小时45分、300M 21小时32分、
520M 48小时11分。历史 300M 中间有一次 8 卡 checkpoint 恢复，最终又回到
4 卡；新的标准复现路径从头到尾固定 4 卡，所以墙钟时间会随硬件和集群
负载变化。

## 7. 最终 checkpoint 测试

### 7.1 Paloma C4-en validation loss

Paloma 需要先在 Hugging Face 接受数据条款：

```bash
read -rsp 'HF token: ' HF_TOKEN; echo
export HF_TOKEN
bash training/tools/run_paloma_official_download.sh
unset HF_TOKEN
envs/marin-97cfef-cuda12/bin/python training/tools/run_native_paloma_tokenization.py
EVAL_GPUS=0 bash evaluation/tools/run_final_checkpoint_paloma_eval.sh
```

该脚本逐模型运行，只使用指定 GPU；`EVAL_GPUS=0,1,2,3` 也合法。目标结果：

| 尺度 | 当前 C4-en loss |
|---|---:|
| 130M | 3.5203835964 |
| 300M | 3.2555308342 |
| 520M | 3.1090741158 |

结果文件在 `evaluation/results/final_checkpoint_paloma_c4_en_v1/*.json`。

### 7.2 论文 10-task 下游评测

任务及 shots 固定为：LAMBADA 0、OpenBookQA 0、WinoGrande 0、PIQA 10、
BoolQ 10、WSC273 0、HellaSwag 0、ARC-Challenge 10、ARC-Easy 10、
COPA 0。primary metric 和 split 以
`evaluation/protocols/BENCHMARK_PROTOCOL_CONTRACT.json` 为准。

```bash
export HF_TOKEN=...  # 仅数据下载期间设置；若缓存都公开可不设置
bash evaluation/tools/run_eval_data_downloads.sh
unset HF_TOKEN

envs/marin-97cfef-cuda12/bin/python evaluation/tools/prepare_official_optimizer_evals.py \
  --root "$MARIN_ROOT"
for size in 130m 300m 520m; do
  envs/marin-97cfef-cuda12/bin/python evaluation/tools/run_official_optimizer_eval.py \
    --model-size "$size" --gpu 0 --batch-size 8 --execute
done
```

必须出现 30 个 `COMPLETE` marker 和 30 个 `results_*.json`。当前 10-task
macro 分数为 44.2008%、48.9146%、53.4711%；论文官方同尺度参考为
45.80%、48.57%、53.31%。

## 8. 验收、作图与可接受误差

同一 checkpoint 重跑：数据/任务/shot/metric 必须完全相同，loss 和 score
应在确定性数值误差内一致。完整重训建议采用以下 fail-closed 验收：

- 三个训练 success marker、最终 step 和 30 个下游 COMPLETE marker 齐全；
- 每个模型的 C4-en loss 与当前值绝对差不超过 `0.03`；
- 每个模型的 10-task macro 与当前值绝对差不超过 `1.5` 个百分点；
- loss 随 130M→300M→520M 单调下降，macro score 单调上升；
- 超出容差时先比较 data verification、tokenizer SHA256、source commit、
  global batch/steps 和任务 manifest，不能直接把偏差归因于随机性。

重画当前图：

```bash
python3 plots/code/plot_marin_scaling_6nd.py
python3 plots/code/plot_marin_scaling_cfull.py
python3 plots/code/plot_marin_official_crosscheck.py
python3 plots/code/plot_marin_baseline_downstream.py
python3 plots/code/plot_marin_official_downstream_crosscheck.py
```

主要输出位于：

- `plots/scaling_results/130m_520m_6nd/`
- `plots/scaling_results/130m_520m_cfull/`
- `plots/scaling_results/130m_520m_cfull_crosscheck/`
- `plots/downstream_results/baseline_10task/`
- `plots/downstream_results/official_crosscheck_10task/`

若只想复核现有结果而不重训，从第 7 节开始，并把同一版本的三个最终 HF
checkpoint 放回文档规定的 `training/runs/.../hf/step-*` 路径。
