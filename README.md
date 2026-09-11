# Marin / VertiKV 130M · 300M · 520M

本仓库保存 Marin AdamW 1x 复现与 VertiKV 实验代码、训练合同、评测结果和分析图表。最新同步：**2026-09-11**；此前的 baseline 复现资产继续保留。

## 最新结果

| VertiKV 模型 | 完成更新数 | Paloma C4-en loss ↓ | Marin CORE 13-task 平均准确率 ↑ |
|---|---:|---:|---:|
| 130M | 5,120 | 3.475490 | 41.2265% |
| 300M | 11,520 | 3.222231 | 45.5832% |
| 520M | 10,240 | 3.073689 | 49.1003% |

来源：[Paloma 原始结果与图表](training/analysis/downstream_crosscheck/)及 [CORE 逐任务结果和汇总](evaluation/results/vertikv_ours/eval_marin_core/)。300M、520M 的 paper 10-family 平均准确率分别为 41.0657%、43.4960%，见[对应协议的结果](evaluation/results/vertikv_ours/eval_paper/)；它与 CORE 使用不同的任务设置。

9 月 11 日校准分析在 loss=3.15 处，得到 VertiKV 相对**复现 baseline** 的估计计算量优势 1.240658×，即少 19.3976%。这是三个尺度端点的拟合结果；复现 baseline 的历史转录来源及验证边界见技术报告。

![校准后的 scaling 图](training/analysis/vertikv_scaling_audit/03_loss_scaling_plus_candidate.png)

## 阅读与代码入口

- [最新技术报告：Marin / OLMo 指数、采样、预算与训练轨迹](training/analysis/VERTIKV_SCALING_TECHNICAL_REPORT.md)
- [离线排版报告 HTML（下载后打开，内嵌公式与图）](training/analysis/VERTIKV_SCALING_TECHNICAL_REPORT.html)
- [520M 完成汇总与图表](training/analysis/downstream_crosscheck/vertikv_520m_incremental/SUMMARY.md)
- [VertiKV 模型与优化器](vertikv_marin/)、[训练评测入口](training/tools/README.md)、[代码分类索引](training/maintenance/CODE_INDEX.md)
- [本次同步范围与验证记录](docs/UPDATE_20260911_ZH.md)、[工作区说明](WORKSPACE.md)
- [从任意目录复现图表与配置训练环境](docs/REPRODUCE_VERTIKV_ZH.md)
- [原 baseline 复现说明（2026-08-15 版本）](docs/REPRODUCE_130M_520M_CURRENT_ZH.md)

## 验证发布文件

```bash
python3 provenance/releases/20260911/verify_publication.py
sha256sum --check --quiet CURRENT_FILE_MANIFEST.sha256
```

发布校验仅需要 Python 标准库。CPU 图表和报告可使用仓库内输入直接重建：

```bash
python3 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.lock.txt
.venv-analysis/bin/python workspace.py scaling --install
.venv-analysis/bin/python workspace.py verify
```

脚本按自身位置解析仓库路径，训练数据和 checkpoint 默认放在仓库内，可通过环境变量改到共享存储。训练仍需按[复现说明](docs/REPRODUCE_VERTIKV_ZH.md)准备 GPU、固定依赖和数据。仓库不包含模型权重、checkpoint 张量、数据集、token 缓存、虚拟环境或凭据。
