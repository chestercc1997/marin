# 代码维护记录 — 2026-09-11

本轮采用**保留原路径的逻辑归类与兼容性维护**，不批量搬迁训练文件。原因是模型源码、runtime快照和部分入口被历史合同/哈希引用；目录重排会破坏现有复现链。

已完成：

1. 新增工作区总说明和统一 `workspace.py` 入口，把图表重建、采样预算审计与校验集中起来。
2. 为本地Python/shell源文件建立10类索引，并记录SHA-256；文件总数以最新 `maintenance_audit.json` 为准。对两份官方/运行快照分别登记501个Python和5个shell文件，作为受保护上游代码。
3. 对索引中的本地文件执行Python AST/compile或`bash -n`语法检查，不导入/执行被检查的训练模块；检查结果见最新审计文件。
4. 修复一个确定的流程回退风险：旧520M finalize入口在存在校准标记时，改为调用新的统一绘图和验证流程，不再生成旧横轴，也不重写历史评测完成审计。
5. 新增该兼容行为的回归测试（1项通过）及复现baseline横截面回归测试（2项通过），并运行原VertiKV V100合同测试（8项通过）；没有训练或GPU数值测试。
6. 技术文档与分析代码已迁到 `training/analysis/`。旧图已备份；数据、checkpoint、官方源码、环境和历史日志均未删除。

详细结果：

- [逐文件分类](CODE_INDEX.md)
- [机器可读清单](code_inventory.csv)
- [维护检查结果](maintenance_audit.json)
- [技术分析及新图](../analysis/VERTIKV_SCALING_TECHNICAL_REPORT.md)

```bash
python3 /root/marin/workspace.py check
/root/marin/envs/marin-v100-jax052/bin/python /root/marin/training/tests/test_calibrated_finalize.py
/root/marin/envs/marin-v100-jax052/bin/python /root/marin/training/tests/test_scaling_reference.py
/root/marin/envs/marin-v100-jax052/bin/python /root/marin/training/tools/test_vertikv_v100_contracts.py
```

## 尚未做的操作

没有自动删除“看似没用”的历史脚本、将上游与runtime副本去重、升级依赖、改变训练模型或重签合同。文件清单不能证明某个入口已无外部调用者；语法检查也不能证明所有分布式/恢复路径均正确。如果后续要物理搬迁或深层重构，应先固定新的源码版本、补兼容入口，再验证训练合同和数值轨迹。
