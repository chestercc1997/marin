# Marin optimizer-paper source compatibility overlay

## Immutable source

The authoritative source export remains unchanged at:

`./code/marin-97cfef3590679c41908f5b9432d853b0228aac8c`

Its `OFFICIAL_COMMIT` and `PINNED_COMMIT` files both identify Marin commit `97cfef3590679c41908f5b9432d853b0228aac8c`.

## Upstream import mismatch

`marin/optimizer_sweep/template.py` imports `approximate`, `check_baseline_run`,
`create_configs`, and `grab_best_run` from `marin.optimizer_sweep.utils`, but that
module does not define them. The same pinned export defines all four in
`marin.optimizer_sweep.utils_simp`.

In addition, `marin.optimizer_sweep.utils` creates `wandb.Api()` at import time,
although that object is unused by the module. This makes an otherwise local
launcher import require W&B credentials and is not part of training semantics.

This prevents the official optimizer sweep launcher from importing. It is a source wiring error, not a training-setting choice.

## Runtime overlay policy

The runtime copy is:

`./code/marin-97cfef3590679c41908f5b9432d853b0228aac8c-runtime`

Exactly two runtime files may differ: `template.py` imports the four misplaced
helpers from `utils_simp`, while `utils.py` removes the unused import-time W&B
API construction. The immutable export must not be edited. Before any launch,
`diff -qr` excluding generated `__pycache__`/`*.pyc` files must show only those
two files, the runtime import audit must pass,
and the configuration contract verifier must remain 47/47.

Patch file:

`./training/patches/template_create_configs_import.patch`

`./training/patches/utils_remove_wandb_import_side_effect.patch`

This overlay does not change model architecture, optimizer values, token budget, data mixture, tokenizer, or dataset revisions.
