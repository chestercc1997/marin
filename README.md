# Marin 130M/300M/520M current reproduction package

This directory now contains only the current optimizer-paper AdamW 1x
reproduction path and its retained evidence:

- pinned Marin source `97cfef3590679c41908f5b9432d853b0228aac8c`;
- documented runtime compatibility overlay;
- pinned DCLM Baseline, StarCoderData, and Proof-Pile-2 subset manifests;
- native tokenization and 4-GPU training entrypoints;
- final-checkpoint Paloma C4-en and paper-era 10-task evaluation;
- measured results, official cross-check data, and plotting code.

Start with [docs/REPRODUCE_130M_520M_CURRENT_ZH.md](docs/REPRODUCE_130M_520M_CURRENT_ZH.md).
The local handoff intentionally excludes raw datasets, token caches, model
weights, checkpoints, virtual environments, and machine credentials; those
assets are rebuilt by the documented path.

Operational scripts use `MARIN_ROOT`. No real host name, user name, IP address,
SSH key, token, or machine-specific library path is part of the runnable
contract.
