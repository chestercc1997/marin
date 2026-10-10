# Scaling 数据

`validation_points.csv` 为 held-out loss，`training_points.csv` 为最终训练 loss，`fits_6nd.csv` 为 log-log OLS 幂律拟合，`baseline_vertikv_comparison.csv` 为成对比较，`official_reference_points.csv` 为公开 Marin 参考。

无服务器位置或内部路径。统计口径见 [结果说明](../../../../docs/RESULTS.md)。

当前 validation/training loss scaling 均包含官方、baseline、VertiKV 三组点及拟合。随 step 的训练曲线仅对照官方与最新 baseline。完整官方 training loss 来源为 `../../reference/official_training_curves.json`，最终100步统计为 `../../reference/official_training_points.csv`。
