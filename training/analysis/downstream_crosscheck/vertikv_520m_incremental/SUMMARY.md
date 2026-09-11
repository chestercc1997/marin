# VertiKV 520M evaluation

Completed 10 paper families, 13 Marin CORE tasks and full Paloma C4-en validation.

Paloma C4-en loss: 3.0736887454986572

The four figures include the previous 130M and 300M results. See figures/candidate_incremental_values.csv and results/completion_audit.json.

## Scaling calibration — 2026-09-11

Figure 03 fits VertiKV and the reproduced Marin baseline on a calibrated analytical-compute axis. The equal-loss arrow uses the reproduced baseline (purple), NOT the official reference (gray): at loss 3.15, compute advantage is 1.240658×, or 19.3976% less estimated compute. The historical-axis compatibility plot and Figure 06 diagnostics use the same reproduced reference. Figures 05–07 cover OLMo comparison, exponent sensitivity, sampling and token/parameter budgets. Figures 01, 02 and 04 retain their original downstream scores.

- [Technical report](../../VERTIKV_SCALING_TECHNICAL_REPORT.md)
- [Offline typeset report with embedded equations](../../VERTIKV_SCALING_TECHNICAL_REPORT.html)
- [Updated scaling figure](figures/03_loss_scaling_plus_candidate.pdf)
- [Baseline exponent comparison with Dynamic Conv](figures/08_baseline_exponent_reference.pdf)
- [OLMo per-domain slope diagnostics](figures/09_olmo_domain_slope_diagnostics.pdf)
- [Dynamic Conv Figure 3 reconstructed from published SVG](figures/10_dynamic_conv_fig3_reconstruction.pdf)
- [OLMo archived validation trajectories and budget-fraction slope check](figures/11_olmo_training_trajectory.pdf)
- [Current figure hashes](figures/scaling_figure_artifact_manifest.json)
- [Previous Figure 03](figures/before_scaling_calibration_20260911/03_loss_scaling_plus_candidate.pdf)

The old `completion_audit.json`, `training_compute_audit.json`, `run_metadata.json` and candidate CSV preserve the historical evaluation/proxy-coordinate record. They are not the source of the new scaling x-coordinates. Use `figures/scaling_calibration_audit.json` for the calibrated figure.

Figures 08–10 diagnose baseline slopes rather than absolute loss height. Dynamic Conv figure coordinates are extracted from the authors' published SVG, not original evaluation logs. The reproduced Marin baseline retains its historical-transcription provenance; its near-perfect agreement with the old 0.050 fit is not independent evidence of a universal scaling exponent.

Rebuild: `python3 /root/marin/workspace.py scaling --install`; verify: `python3 /root/marin/workspace.py verify`.

Follow-up evidence: all three historical Marin baseline training-completion markers were found, but those logs did not run the required Paloma evaluation. Training losses are not substituted into Figure 03. OLMo baselines reached their configured budgets; late-validation trajectories provide only weak support for a small-model optimization deficit. Figure 11 intermediate slopes use interpolated archived checkpoints under the original full-run schedules, not newly trained short-budget endpoints.
