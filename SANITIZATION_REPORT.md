# Sanitization report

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
