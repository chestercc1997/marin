# Marin official downstream cross-check

This package compares our final-checkpoint results with the published AdamW
1x downstream values in Appendix B.4 of arXiv `2509.02046v2`.
Official sources are Tables 30, 31, and 32, using their first columns
(2B, 6B, and 10B respectively). The paper publishes these values rounded
to three decimal places; no missing cell is imputed.

The task protocol is the same 10-row paper suite used by our measurement.
The macro score is the unweighted mean over the ten accuracy-style metrics.
C4-en validation loss is intentionally excluded from this downstream macro.

## Macro cross-check

| Size | Ours | Official | Ours - official |
|---|---:|---:|---:|
| 130M | 44.20% | 45.80% | -1.60 pp |
| 300M | 48.91% | 48.57% | +0.34 pp |
| 520M | 53.47% | 53.31% | +0.16 pp |

## Outputs

- `marin_official_downstream_scaling.{png,pdf}`: official-only analogue
  of the measured scaling plot.
- `marin_official_task_score_heatmap.{png,pdf}`: official 3 x 10 matrix.
- `marin_official_vs_ours_downstream_scaling.{png,pdf}`: macro overlay.
- `marin_official_vs_ours_task_delta_heatmap.{png,pdf}`: cell-level delta.
- `official_task_scores.csv`: values transcribed from paper Tables 30-32.
- `official_vs_ours_task_scores.csv`: task-level cross-check.
- `official_vs_ours_macro_summary.csv`: macro cross-check.

Official paper: <https://arxiv.org/abs/2509.02046>
