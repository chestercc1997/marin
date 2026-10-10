# VertiKV 1.2B 1x on sixteen GPUs

Run `bash vertikv16gpu.sh` on both platform roles: one eight-GPU master and one
eight-GPU worker. The immutable deployment supplies `runtime/vertikv16gpu.json`.
`--dry-run` resolves topology and prints the exact recipe without starting training.
Use the same training image, mounts and resource allocation as the clean baseline.

The new runtime profile owns the VertiKV run ID. Inherited baseline run/profile
variables cannot select the baseline output directory. Resume is limited to this
run's own contract and checkpoints; training starts from scratch when none exist.

## Shared baseline corrections

Both variants use the aligned core initialization, correlated initial embedding
and untied output head, no embedding weight decay, seed-0 mixture/permutation
sampling, 4095 targets per 4096-token block, and EOS document isolation including
activation-checkpoint recomputation. RMSNorm and RoPE retain their corrected
precision paths. AdamW uses LR .002, warmup 2000, beta1 .9, beta2 .98, epsilon
1e-10, weight decay .2, clip 2, global batch 256 and 23040 updates. Nonfinite loss
or gradient norm is rejected before the optimizer step. These are corrections
and stability measures, not proof of the historical loss spike's cause.

## Gate preset

`configs/vertikv_1x.json` adds only the following gate settings to the baseline
recipe. All settings are saved in checkpoint `model_config`; the recipe hash
binds them to run/resume/evaluation identity.

| Parameter | Value | Purpose |
| --- | --- | --- |
| Gate weight initialization std | .02, truncated at ±3 std | Same as completed 130M/300M/520M runs |
| K/V write bias | 0 | Nominal sigmoid write .5 |
| K/V read bias | -2 | Nominal sigmoid read .1192 |
| K/V retention logit | 0 | Nominal sigmoid alpha .5 |
| Gate sigmoid and depth-state accumulation | Compute dtype (BF16 in this run) | Same as completed 130M/300M/520M runs |

The nominal gates describe zero projected input; real gates vary with hidden
states. At these nominal values, `state_next = .75 * state + .5 * KV`.
K and V have independent learned gates and retention scalars. State is local to
the token and propagated through depth; StateRMSNorm is non-affine over KV heads
and head dimension. Reading uses the updated raw state before RoPE. Fused K/V
remain in BF16 for attention. Gate matrices use the shared optimizer LR
and weight decay; biases and retention scalars have no weight decay.

This preset matches the actual gate initialization and state precision from
completed native PyTorch 130M/300M/520M runs. The earlier proposed .001/FP32
preset is superseded; it had no training evidence. FP32 recurrence remains an
optional implementation path covered by CPU regression, but is not selected for
this formal run. All four sizes use 32 layers and head dimension 64. Completed
small-model runs support using this preset; they do not establish optimal 1.2B
quality. Keep the 1.2B optimizer and budget from the completed clean baseline,
not the smaller models' LR/batch/warmup. Added parameters are 4721728.
Equal seed and initialization distribution do not imply identical backbone
weight tensors between variants. Full-scale GPU memory and throughput remain
pending for the new 1.2B run.

## Validation and evaluation

The recipe/LR audit now accepts the requested variant, still checks the pinned
shared schedule, and checks the gate preset for VertiKV. Official baseline loss
comparisons remain descriptive and do not gate training on quality.
The formal checkpoint loader recognizes the new recipe hash and checks the
saved gate and precision settings against that recipe before downstream scoring.

Save checkpoints at updates 1001, 2001, 5001, 10001, 20001 and 23040; record
loss/LR/gradient norm/throughput at every update. Run full C4 at the first five
milestones and full Core13 at 10001 and 20001. After training, the same sixteen-GPU
dynamic queue runs all 90 final tasks, including 57 independent MMLU subjects,
full Paloma and all downstream suites. Downstream batch is 32 and Paloma batch
is 8. `PIPELINE_SUCCESS.json` certifies complete train/validation/downstream/export.
When reusing baseline resources, wait for its complete pipeline to finish.

CPU regression coverage verifies FP32/BF16 finite gradients, checkpoint
recomputation, EOS isolation, gate equations, variant-aware calibration and run
isolation. It does not establish full-scale CUDA/BF16 memory or training quality.
