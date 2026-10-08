from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from marin1.data import WeightedTokenDataset


def write_component(root: Path, name: str, start: int) -> dict:
    component = root / name
    component.mkdir()
    values = np.arange(start, start + 90, dtype=np.uint32)
    path = component / "tokens.bin"
    values.tofile(path)
    return {
        "path": f"{name}/tokens.bin",
        "token_count": len(values),
        "byte_count": values.nbytes,
        "min_token_id": int(values.min()),
        "max_token_id": int(values.max()),
    }


def test_weighted_dataset_is_deterministic(tmp_path: Path) -> None:
    components = {
        name: [write_component(tmp_path, name, offset)]
        for name, offset in (("dclm_baseline", 0), ("starcoderdata", 100), ("proofpile_2", 200))
    }
    manifest = tmp_path / "data_manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "dtype": "uint32", "vocab_size": 300, "components": components})
    )
    weights = {"dclm_baseline": 3.8, "starcoderdata": 0.25, "proofpile_2": 0.055}
    first = WeightedTokenDataset(manifest, sequence_length=8, vocab_size=300, weights=weights, seed=0)
    second = WeightedTokenDataset(manifest, sequence_length=8, vocab_size=300, weights=weights, seed=0)
    assert torch.equal(first.sample(1234), second.sample(1234))
    inputs, labels = first.batch([0, 1], torch.device("cpu"))
    assert inputs.shape == labels.shape == (2, 8)
    assert torch.equal(inputs[:, 1:], labels[:, :-1])
    assert torch.equal(labels[:, -1], torch.full((2,), -100))


def test_mixture_choice_tracks_weights(tmp_path: Path) -> None:
    components = {
        name: [write_component(tmp_path, name, offset)]
        for name, offset in (("dclm_baseline", 0), ("starcoderdata", 100), ("proofpile_2", 200))
    }
    manifest = tmp_path / "data_manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "dtype": "uint32", "vocab_size": 300, "components": components})
    )
    weights = {"dclm_baseline": 3.8, "starcoderdata": 0.25, "proofpile_2": 0.055}
    dataset = WeightedTokenDataset(
        manifest, sequence_length=8, vocab_size=300, weights=weights, seed=0
    )
    counts = [0, 0, 0]
    for sample_id in range(20_000):
        counts[dataset.component_for_sample(sample_id)] += 1
    frequencies = [count / sum(counts) for count in counts]
    expected = [weight / sum(weights.values()) for weight in weights.values()]
    assert all(abs(actual - target) < 0.01 for actual, target in zip(frequencies, expected))
