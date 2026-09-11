# Marin / VertiKV 工作区

本目录包含官方代码快照、本地 VertiKV 实现，以及130M/300M/520M训练与评测资产。**不是一个单独的上游 Git 仓库**，不要在根目录执行大范围清理、重置或移动。

## 当前结果与常用入口

- [Marin / OLMo 技术审计：拟合、采样、训练设置与 token/参数](training/analysis/VERTIKV_SCALING_TECHNICAL_REPORT.md)
- [离线排版阅读版：公式解释与 Dynamic Conv 指数对照](training/analysis/VERTIKV_SCALING_TECHNICAL_REPORT.html)
- [校准后的 scaling 图](training/analysis/downstream_crosscheck/vertikv_520m_incremental/figures/03_loss_scaling_plus_candidate.pdf)
- [本地代码分类索引](training/maintenance/CODE_INDEX.md)：逐文件归入10类，附语法检查状态。
- [维护记录与保留范围](training/maintenance/README.md)
- [训练/评测脚本入口说明](training/tools/README.md)

```bash
# 不启动训练：语法检查与更新代码分类索引
python3 /root/marin/workspace.py check

# 重新绘制技术文档中的全部图；默认仅更新审计目录
python3 /root/marin/workspace.py scaling

# 同时备份并更新520M目录的校准图与对比图
python3 /root/marin/workspace.py scaling --install

# 验证公式、数据来源、图哈希和文档链接
python3 /root/marin/workspace.py verify
```

`workspace.py` 不提供自动训练/删除功能；scaling 命令自动使用现有固定 Python 环境，保留历史下游分数和评测完成记录。

## 目录职责

| 目录 | 职责 | 维护规则 |
|---|---|---|
| `vertikv_marin/` | 本地模型与优化器 | 已被运行合同记录源码哈希；变更须另做数值/合同验证 |
| `training/tools/` | 训练、评测、数据和基础设施入口 | 按分类索引查找；保持被脚本/合同引用的原路径 |
| `training/tests/` | 本地回归测试 | 区分CPU合同测试与需要模型环境的数值测试 |
| `training/analysis/` | 技术报告与图、CSV、分析脚本 | 新 scaling 权威入口为 `vertikv_scaling_audit/` |
| `training/maintenance/` | 分类清单、检查器、维护审计 | 可重复运行；不执行所检查的训练代码 |
| `training/recipes/`、`configs/`、`protocols/` | 训练设置与流程合同 | 不因目录整洁而改写历史合同 |
| `training/manifests/`、`audits/`、`authorizations/` | 完整性、验收、授权证据 | 保留原文；新检查另存版本 |
| `training/logs/`、`runs/` | 运行记录 | 不能把历史失败日志当无用缓存删除 |
| `code/marin-97cfef…/` | 官方固定源码 | 只读参考，不做批量格式化或重构 |
| `code/marin-97cfef…-runtime/` | 实验实际使用的适配快照 | 同样保护，不能把它与官方副本盲目去重 |
| `data/`、`provenance/` | 数据/缓存/来源证据 | 固定采样清单及 tokenization 信息必须保留 |
| `envs/`、`tools/uv*` | 依赖环境与工具链 | 不是本地业务代码，不做自动清理 |
| `.cache/`、`compilation-cache/`、`.baseline-downloads/` | 运行缓存/下载中间资产 | 本轮未删除；清理前需确认不被运行或续传依赖 |

模型 checkpoint 与大部分评测结果在 `/mnt/marin-checkpoints/`，不在本目录中移动。以前的 runbook/报告按日期保留，不与当前结论混用。
