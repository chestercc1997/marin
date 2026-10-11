# Scaling 数据

`validation_points.csv` 为 held-out loss，`training_points.csv` 为最终训练 loss，`fits_6nd.csv` 为 log-log OLS 幂律拟合，`baseline_vertikv_comparison.csv` 为成对比较，`official_reference_points.csv` 为公开 Marin 参考。

无服务器位置或内部路径。统计口径见 [结果说明](../../../../docs/RESULTS.md)。

1.2B baseline 已更新为 2026-10-09 完成的 seed 0 / 对齐协议完整结果。其训练曲线包含全部 23040 个 update，C4 loss 为 2.907130221914385。当前 validation/training loss scaling 均包含官方、最新 baseline 和 VertiKV 三组点及拟合；1.2B VertiKV 为 2026-10-10 (UTC) 最新完成的 seed 0 run，已核验训练、完整评测和导出完成；最终 checkpoint SHA256 为 `5231388fb6f4391816db2c58d3aac748e8a41eeec61fc8754353f9a0506c8447`。C4 loss 为 2.8892515918932764，最后 100 步训练 loss 均值为 2.622256569862366。随 step 的训练曲线仅对照官方与最新 baseline。完整官方 training loss 来源为 `../../reference/official_training_curves.json`，最终100步统计为 `../../reference/official_training_points.csv`。
