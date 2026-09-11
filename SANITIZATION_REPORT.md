# Sanitization report

## 2026-09-11 update

The August 15 policy below describes the initial package. The September 11
experiment snapshot additionally retains original runtime paths and recorded
source hashes as provenance. Its live cluster IPs, external SSH hostname and
cluster key/control paths are replaced with examples. A literal W&B credential
in a referenced external source snapshot is removed. Original and published
hashes are recorded separately in
`provenance/releases/20260911/publication_manifest.json`.
No credentials, model tensors, datasets or environments are included. See
`docs/UPDATE_20260911_ZH.md` for the scope and reproduction requirements.
First-party scripts now resolve paths from the checkout location. Deployment
configuration paths are relative and expanded when loaded; CPU report inputs
are included in the repository. Original paths inside historical records are
provenance identifiers, resolved through the publication manifest when needed.

## Initial package — 2026-08-15

Sanitization was applied to locally produced operational assets under `docs/`,
`evaluation/`, `provenance/`, `training/`, selected `data/` metadata, and the
workspace README.

The following machine-specific values were replaced:

- remote hostnames and internal service domains
- IPv4 addresses and machine-specific network endpoints
- remote storage, user-home, platform, and local-user absolute paths
- GPU UUIDs
- explicit PID fields and PID log tokens
- path-encoded evaluation result directory names

Portable path policy:

- Marin root: `.`
- ABC-LLM root: `..`
- caches, checkpoints, data, logs, and results: relative to `.`
- credentials: environment variables only; no credential file location is recorded

High-confidence scanning found no private key, SSH public key, AWS key,
GitHub token, Hugging Face token, OpenAI-style token, bearer token, or secret
assignment in the operational assets.

The cleanup additionally removed `pretty_env_info` from all 30 downstream
result JSON files. This discarded exact CPU, kernel, CUDA-driver, and topology
fingerprints while preserving task settings, metrics, sample counts, hashes,
timings, and scores.

Vendored upstream source code is preserved byte-for-byte except for omitted Git
metadata and large payload types. Generic absolute paths inside upstream source
and tokenizer vocabulary tokens such as `/root` and `/platform` are upstream
semantics, not records about the local or training machines.

Post-sanitization validation passed for all copied JSON files, operational
Shell scripts, and operational Python files. No absolute or broken symlink is
present.
