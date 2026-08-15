# Marin validation scaling with full compute

This directory uses the compute definition from Figure 3 / Appendix D of
*Dynamic Short Convolutions Improve Transformers*:

`C_full = 6 * N_ne * D + 12 * n_layers * d_model * L * D`

with `L = 4096` and `1 PFLOP-day = 8.64e19 FLOPs`. `N_ne` is the exact
non-embedding parameter count from each final checkpoint.

The three-point log-space fit is:

`L(C_full) = 3.023164 * C_full^(-0.050264)`, `R^2 = 0.996740`.

Paper-style rounded label: `3.023 × C^(-0.050)`.

All losses are newly measured Paloma `c4_en` losses at the final checkpoints.
The coefficient should only be compared directly when validation data,
tokenization, and model/data conventions are also matched.
