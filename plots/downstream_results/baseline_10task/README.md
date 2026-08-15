# Marin baseline downstream results

This package contains the complete measured `3 model sizes × 10 tasks = 30`
final-checkpoint result matrix for the Marin 130M, 300M, and 520M baselines.
No cell is imputed.

The macro score equally averages the 10 task scores. For tasks exposing
length-normalized accuracy, `acc_norm` is used; otherwise `acc` is used. All
included metrics are higher-is-better accuracy-style scores.

This is a visual analogue of `drawing_plots_new/origin_24_downstream`, but it is
explicitly a 10-task package and must not be described as Native24.

Outputs:

- `marin_baseline_downstream_scaling.{png,pdf}`: equal-weight 10-task macro.
- `marin_baseline_task_score_heatmap.{png,pdf}`: all 30 measured task scores.
- `baseline_task_scores.csv`: long-form measured task results.
- `baseline_macro_summary.csv`: one macro row per model size.
