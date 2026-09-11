# 150M RWGate Final-Checkpoint Mechanism Analysis

## Experiment scope

This directory contains the paper-facing data for the final-checkpoint behavior
analysis of the 150M RWGate / Gate-5-E-1 model.

Checkpoint:

`workspace/OLMo-150M-Gate-5-E-1-perhead-newdataset/step1750-unsharded`

Model:

- 12 Transformer layers
- 12 KV heads
- sequence length: 4096
- precision: BF16
- batch size: 1

Domains:

- dolma_stack
- dolma_wiki
- dolma_books
- c4_en

For every domain, eight segments were analyzed:

`0, 10, 20, 30, 40, 50, 60, 70`

Total analyzed tokens:

`4 domains × 8 samples × 4096 tokens = 131072 tokens`

## Directory roles

- `source/`: read-only source CSV/JSON files copied from completed runs.
- `qualitative/`: decoded high/low gate token examples from dolma_stack.
- `raw_links/`: symbolic links to the large raw gate traces.
- `derived/`: generated cross-domain summary CSV files.
- `figures/`: generated paper figures.
- `tables/`: generated CSV and LaTeX tables.
- `scripts/`: reproducible processing and plotting scripts.

## Important source files

### gate_layer_summary.csv

Layer-wise K/V read and write gate statistics.

Primary columns:

- `layer`
- `gate`
- `mean`
- distribution statistics

### source_target_routing.csv

Structural source-to-target routing coefficients.

Primary columns:

- `stream`
- `source_layer`
- `target_layer`
- `memory_retention_coefficient`
- `read_routing_coefficient`
- `is_cross_layer`

These are structural routing coefficients, not exact activation contributions,
because RMSNorm is applied before memory readout.

### gate_dynamicity_by_head.csv

Token-conditioned variation for every fixed layer-head.

Primary metric:

`within_sample_token_std_mean`

This is computed by taking the standard deviation over tokens within each
sample for a fixed layer-head and then averaging across samples.

### gate_dynamicity_by_layer.csv

Layer-level aggregation of token-conditioned dynamicity.

### gate_head_summary.csv

Mean activation and distribution statistics for each layer-head.

### source_target_routing_by_head.csv

Head-resolved structural routing.

## Intended main-paper results

1. Cross-domain mean K structural routing matrix.
2. Cross-domain mean V structural routing matrix.
3. Cross-domain layer-wise gate mean with domain standard deviation.
4. Mean token-conditioned dynamicity for K-write, K-read, V-write, and V-read.
5. A compact core-metrics table containing:
   - Layer-2 V-write
   - Layer-2 V-read
   - Layer-1 to Layer-12 K routing
   - Layer-1 to Layer-12 V routing
   - mean dynamicity of all four gate types

## Important interpretation constraints

- Exclude routing diagonal entries when discussing cross-layer reuse.
- Layer 1 read gates are special because memory is initially zero and the model
  uses write-before-read.
- Do not describe structural routing coefficients as exact causal or activation
  contributions.
- Do not infer a universal semantic role from a few token-context examples.
- Do not modify files under `source/`.
