#!/usr/bin/env python3
"""Run pinned lm-eval 0ba88df with the narrow datasets-3.6 compatibility shim."""

from __future__ import annotations

import datasets as hf_datasets
from datasets.features.features import _FEATURE_TYPES


_original_load_dataset = hf_datasets.load_dataset

# Some pinned caches encode variable-length sequences as ``List``. Datasets
# 3.6 names the equivalent feature ``Sequence`` and otherwise cannot read them.
_FEATURE_TYPES.setdefault("List", hf_datasets.Sequence)


def _load_dataset_without_removed_kwarg(*args, **kwargs):
    # Marin 97cfef3 locks datasets 3.6, which removed this historical keyword.
    # Dataset identity, config, revision, split, and task prompt stay unchanged.
    kwargs.pop("trust_remote_code", None)
    return _original_load_dataset(*args, **kwargs)


hf_datasets.load_dataset = _load_dataset_without_removed_kwarg

from lm_eval.__main__ import cli_evaluate  # noqa: E402


if __name__ == "__main__":
    cli_evaluate()
