# VertiKV 130M incremental cross-check

Everything created for the VertiKV overlay lives in this subdirectory. The
four UUID-named source PNGs in the parent directory are inputs for visual and
numeric reconstruction only; the rebuild never writes to them.

The historical plotting source was not found in the checked `/root/marin`
tree. Searches by all four chart titles and distinctive values only match the
replacement code here. Therefore the baseline CSV/JSON files under `data/`
record the values transcribed from the supplied figures explicitly.

Run:

```bash
./rebuild.sh
```

This generates four PNG/PDF pairs under `figures/` and writes the exact
plotted candidate values and run metadata beside them.

`build_four_figures.py` accepts a new candidate's lm-eval `task_scores.csv`,
label, model scale, compute, and optional same-protocol Paloma C4-en loss. See
`python build_four_figures.py --help` for the reusable interface. If the
Paloma result exists at `results/vertikv_130m_paloma_c4_en.json`, `rebuild.sh`
adds it automatically; otherwise figure 3 marks the exact metric as not run.

The downstream comparison is over the ten tasks shared by the supplied
figures and the completed VertiKV CORE_TASKS run. It must not be confused with
the separate full CORE-13 macro.

## Current measured values

- Shared-10 downstream macro: `45.974571%` (official 130M: `45.80%`).
- Paloma C4-en validation loss: `3.4754903316497803`.
- The supplied loss plot implies official 130M loss `3.5290`, so VertiKV is
  `-0.0535096684` lower on the same metric.
- Baseline 130M and VertiKV 130M both trained for exactly `2,684,354,560`
  tokens (`5120 steps * 128 sequences * 4096 tokens`). The previous `0.06386`
  position was wrong because it treated the baseline as a 2B-token run and
  applied a second token multiplier.
- VertiKV adds `525,376` parameters to the baseline's `134,217,728` core
  parameters (`+0.3914356%`). Because the historical source for the supplied
  compute coordinate was not found, the corrected overlay uses the explicit
  parameter-token proxy `0.04758 * (134217728 + 525376) / 134217728`, giving
  `0.0477662451` PFLOP-days. This is only `0.0001862451` PFLOP-days to the
  right of the baseline point, not 34.2% higher.

The Paloma value was evaluated over all 236 4096-token sequences using the
exact `allenai/paloma` commit recorded in `results/paloma_c4_en_data.json`, the
local Llama 3.1 tokenizer, VertiKV step 5120, vanilla attention, and BF16
compute. `results/vertikv_130m_paloma_c4_en.json` records the checkpoint and
cache-ledger hashes.

`results/training_compute_audit.json` records the two recipe contracts, exact
token counts, parameter counts, the rejected calculation, and the corrected
plot coordinate.

## Reuse with another result

An lm-eval `task_scores.csv` works directly:

```bash
/root/marin/envs/marin-v100-jax052/bin/python build_four_figures.py \
  --candidate-scores /path/to/task_scores.csv \
  --candidate-label "NewMethod 300M" \
  --candidate-scale-millions 300 \
  --candidate-compute-pflop-days 0.24 \
  --candidate-paloma-loss 3.20 \
  --output-dir figures/newmethod_300m
```

Use `--score-unit percent` if the input scores are already in `[0,100]`;
otherwise the default expects fractions in `[0,1]`. Omit
`--candidate-paloma-loss` when that exact protocol was not run: the script
will not substitute training loss.

To reproduce the current Paloma input and evaluation after the exact raw
shards are present:

```bash
/root/marin/envs/marin-v100-jax052/bin/python tokenize_paloma_c4_en.py
/root/marin/envs/marin-v100-jax052/bin/python eval_vertikv_paloma_c4_en.py
./rebuild.sh
```
