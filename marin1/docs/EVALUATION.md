# 评测

Paloma loss 与下游准确率分开报告。`configs/evaluation.json` 固定任务、shots、tokenization、seed 与主指标；Paper10 使用 HF tokenization，Core13 使用 Levanter tokenization。保留旧协议执行兼容性，当前发布图只使用 Paper10、Core13 及从 Core13 抽取的 Shared10。

评测环境保持原 CUDA PyTorch 安装，按 `requirements-eval.txt` 安装其余依赖；harness 使用 `evaluation/HARNESS_SOURCE.json` 中的固定 commit 并检查文件 SHA256。Tokenizer、Paloma 原始文件和离线数据 bundle 由使用者另行准备，不随代码发布。

```bash
export MARIN1_RUN_ROOT="$PWD/runs"
export MARIN1_STAGE=prepare-eval
bash start.sh
python3 -m marin1.prepare_eval_data --help
python3 -m marin1.eval_paloma --help
python3 -m marin1.evaluate --help
python3 -m marin1.eval_queue --help
```

下游使用共享动态队列，每个 GPU 一个 scorer。MMLU 拆为 57 个 subject；按样本数加权汇总，保留完整 shots、seed、prompt 语义与样本数。检查真实 GPU 利用率和任务进展，队列 RUNNING 状态不能代替进程或利用率证据。

每次评测绑定 final checkpoint、原始训练身份及完整 step；更换 scorer 或评测设置时使用新 evaluation ID。`SUCCESS.json` 只代表训练完成；Paloma、全部必需任务和最终导出成功，才写入 `PIPELINE_SUCCESS.json`。

测试通过 CPU/Gloo 检查共享队列、collective、模型恢复及 MMLU 拆分汇总。GPU 性能与 FlashAttention 验收需在用户环境运行。原始日志保留在用户运行目录，发布时只使用脱敏 CSV。
