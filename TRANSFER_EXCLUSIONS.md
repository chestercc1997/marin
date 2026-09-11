# Transfer exclusions

The 2026-09-11 update follows the payload exclusions below. It adds the small
final-checkpoint `metadata.json` files and run contracts as evidence, without
checkpoint tensor payloads. Only logs explicitly referenced by the current
scaling audits and small evaluation records are included. See
`docs/UPDATE_20260911_ZH.md` for the current update scope.

The following content was intentionally excluded to avoid copying very large,
machine-bound, secret-bearing, or reproducible cache data.

## Runtime directories recreated on demand

The transfer-time empty skeletons were removed during cleanup. The current
download, environment, tokenization, training, and evaluation scripts recreate
their required directories under `envs/`, `data/`, `tmp/`, `training/runs/`,
and `evaluation/results/`.

## Other exclusions

- generated `provenance/env/` reports
- compressed source archives; the two retained source trees are sufficient
- all `.git` metadata
- Python and test caches
- `.executor_info`, `.executor_status`, and PID files
- `.env`, `.netrc`, SSH private/public key files
- model/data payload extensions: `.pt`, `.safetensors`, `.npy`, `.npz`,
  `.arrow`, `.parquet`, `.bin`
- compressed/archive payloads: `.tar`, `.tar.gz`, `.tgz`, `.zip`, `.zst`,
  `.gz`

A post-transfer hard check confirmed that no retained file exceeds 100 MiB.
The largest retained file is a 22,346,263-byte packaged dependency wheel.
