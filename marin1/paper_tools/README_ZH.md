# 实验结果导出

`paper_run.py` 包装训练入口，保留 recipe、代码校验和及实验身份，采集吞吐和 GPU 利用率，再由 `export_paper.py` 汇总指标。输出写入用户指定的运行目录，属于私有运行材料，不应提交到仓库。

发布图只读取 `plots/data/` 中的脱敏数值表；主图的参数和统计口径见 `docs/RESULTS.md`。
