# Sanitized local Marin workspace

The description and counts below refer to the original 2026-08-15 package.
The repository now also includes the 2026-09-11 VertiKV update; start with
`README.md` and `docs/UPDATE_20260911_ZH.md` for the current scope.

This directory is a sanitized, size-bounded Marin reproduction package,
assembled on 2026-08-15.

The copy retains source trees, documentation, training and evaluation tools,
recipes, manifests, logs, provenance records, tokenizer metadata, directory
skeletons, and all completed official optimizer-paper evaluation results.

Large datasets, model weights, checkpoints, virtual environments, caches,
temporary files, W&B state, Git histories, and compressed source archives were
not transferred. Empty transfer skeletons and obsolete experiment snapshots
were removed during the current-version cleanup. See `TRANSFER_EXCLUSIONS.md`
and `docs/CLEANUP_CURRENT_20260815.md`.

Machine-specific values in locally produced operational assets were removed.
Workspace references use paths relative to the `marin/` root, and current
launchers default `MARIN_ROOT` to `.`.

Integrity and scope:

- 7,889 files and 2,099 directories after cleanup, including the hash manifest
- approximately 121.0 MB of retained file content, including the hash manifest
- no retained file larger than 100 MiB
- 30 official evaluation result JSON files
- 30 official evaluation `COMPLETE` markers
- no retained symlinks

`CURRENT_FILE_MANIFEST.sha256` records the final sanitized tree hashes.
