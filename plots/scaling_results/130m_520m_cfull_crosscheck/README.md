# Marin AdamW 1x official cross-check

This package compares the local final-checkpoint Paloma `c4_en` losses with the
public Marin optimizer-sweep `baseline.loss` values at pinned commit
`97cfef3590679c41908f5b9432d853b0228aac8c`. The comparison uses the same 130M/300M/520M AdamW 1x recipe
family and the same `C_full` values as the local scaling plot.

- Local fit: `3.023164 * C^(-0.050264)`, log-space R2 `0.996740`.
- Marin official fit: `3.023791 * C^(-0.051146)`, log-space R2 `0.998034`.
- Maximum absolute per-scale relative loss difference: `0.2482%`.
- Official 1.2B holdout: measured `2.905446` vs.
  local three-point-curve prediction `2.875815`
  (`-1.0199%`).

The official `baseline.loss` field is used instead of `min_loss`, because
`min_loss` may select a hyperparameter ablation rather than the matching
baseline run.

Standalone official outputs:

- `marin_official_validation_scaling_cfull_130m_520m.{png,pdf}`
- `marin_official_scaling_points_cfull_130m_520m.csv`
