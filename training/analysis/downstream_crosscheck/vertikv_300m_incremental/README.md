# VertiKV 300M incremental cross-check

This directory is independent from both the four UUID-named source PNGs and
the completed VertiKV 130M overlay. Nothing here overwrites either set.

The supervised sequence waits for the BF16 step-11520 checkpoint, then runs:

1. the ten VertiKV paper downstream families;
2. Marin's exact 13-entry optimizer-sweep `CORE_TASKS` protocol;
3. the full pinned Paloma C4-en validation split; and
4. four baseline-vs-VertiKV 300M comparison figures.

After those stages, `finalize_vertikv_300m_experiment.py` performs a strict
completion audit over the pinned baseline SHA-256, all three training
checkpoints/contracts, full-run loss and timing, the 10 paper families, all 13
Marin CORE entries, Paloma C4-en, the compute proxy, and all PNG/PDF outputs.
Only a successful audit writes `results/completion_audit.json` and
`SUMMARY.md`.

`rebuild.sh` is restartable after the evaluation CSV and Paloma JSON exist.
The 300M plot coordinate is `0.22650 * (301989888 + 1181248) / 301989888 =
0.2273859656651815` PFLOP-days, so the added VertiKV parameters increase the
same-token compute proxy by only `0.3911548%`.
