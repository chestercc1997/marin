# VertiKV 300M experiment summary

- Configuration: Marin 300M AdamW 1x contract, 6,039,797,760 tokens, BF16, vanilla attention, 4 nodes / 32×V100, 11,520 steps.
- Training: final logged loss `2.9500`; end-to-end wall time `76.39 h` (includes gates, compilation and final checkpoint), throughput `21962 tokens/s`.
- Downstream: shared 10-task macro `50.84%`, versus baseline reproduction `48.91%` (`+1.93` percentage points); all 10 paper families and all 13 Marin CORE entries completed.
- Paloma C4-en: loss `3.2222`, versus baseline reproduction `3.2560` (`-0.0338`, lower is better).
- Compute proxy: `0.2273859657` PFLOP-days versus baseline `0.2265000000`, a `+0.3912%` parameter-token increase at identical token count. This is a plot proxy, not measured V100 hardware FLOPs.

Conclusion: VertiKV 300M should be judged from the paired downstream and Paloma deltas above; the method adds only 0.39% to the same-token parameter-based compute proxy. Wall-clock efficiency is reported separately because the V100 topology and kernels are not directly comparable to the earlier H800 baseline run.
