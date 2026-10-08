# Marin1

原生 PyTorch 的 Marin baseline / VertiKV 实现，支持单机及多机 DDP 训练、同一运行的 checkpoint 恢复、文档边界 attention、Paloma 验证和共享队列下游评测。

```text
marin1/        模型、训练、checkpoint、评测与协调代码
configs/       固定 recipe、采样计划、评测协议与示例配置
jobs/          通用训练和评测入口
paper_tools/   实验指标与结果导出
tools/         数据转换、打包与发布前检查
tests/         CPU/Gloo 回归及可选 GPU/harness 检查
docs/          训练、评测与结果说明
evaluation/    公开上游来源和校验清单
plots/         两版 scaling、训练 loss、下游准确率及脱敏 CSV
```

安装与测试：

```bash
python3 -m pip install -e '.[test,plot]'
python3 -m pytest
```

模型规模为 130M、300M、520M、1.2B。训练需自行准备数据；入口与配置见 [训练说明](docs/TRAINING.md)。评测协议、共享队列及结果校验见 [评测说明](docs/EVALUATION.md)。

图表入口：[plots/README.md](plots/README.md)。离线重画全部 13 组图：

```bash
bash plots/code/rebuild.sh
```

Baseline / VertiKV 正式比较需匹配数据、seed、batch 与预算；历史 1.2B baseline 的协议差异在图中明确标注。当前原始硬件记录为 NVIDIA L20X，沿用的 H200 图例名称不能用于证明硬件。

仓库只包含通用代码、公开参考及脱敏结果。运行数据、checkpoint、原始日志、私有部署配置和凭据不随代码发布；服务器参数在运行时配置。上传前检查：

```bash
python3 tools/check_public_tree.py
```

打包：

```bash
python3 tools/package_deployment.py --output dist/marin1.tar.gz
```
