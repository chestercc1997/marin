from __future__ import annotations

import bisect
import hashlib
import math
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


class LevanterSamplingPlan:
    """Reference block-mixture permutations plus no-replacement LCG shuffles."""

    def __init__(self, seed, weights, lengths, path=None):
        path = Path(path) if path else Path(__file__).resolve().parents[1] / f"configs/sampling/seed-{seed}.json"
        payload = json.loads(path.read_text())
        if payload['seed'] != seed or payload['schema_version'] != 1:
            raise ValueError('sampling plan seed/schema differs from training')
        array_path = path.parent / payload['permutations']
        if hashlib.sha256(array_path.read_bytes()).hexdigest() != payload['permutations_sha256']:
            raise ValueError('sampling permutation checksum mismatch')
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.permutations = np.load(array_path, mmap_mode='r', allow_pickle=False)
        self.block_size = payload['block_size']
        if self.permutations.shape != (payload['blocks'], self.block_size) or self.permutations.dtype != np.uint16:
            raise ValueError('invalid sampling permutation shape/dtype')
        if len(weights) > len(payload['component_rng_seeds']):
            raise ValueError('sampling plan has too few component keys')
        values = np.array(list(weights.values()), dtype=np.float64)
        if np.any(values <= 0):
            raise ValueError('mixture weights must be positive')
        self.counts = (values / values.sum() * self.block_size).astype(np.int64)
        self.counts[np.argmax(self.counts)] += self.block_size - self.counts.sum()
        if np.any(self.counts == 0):
            raise ValueError('nonzero component receives zero samples per mixture block')
        self.base_components = np.repeat(np.arange(len(weights)), self.counts)
        self.base_offsets = np.concatenate([np.arange(n) for n in self.counts])
        self.lengths = lengths
        self.parameters = []
        for length, rng_seed in zip(lengths, payload['component_rng_seeds']):
            rng = np.random.Generator(np.random.PCG64(rng_seed))
            if length == 1:
                self.parameters.append((1, 0))
                continue
            while True:
                a = int(rng.integers(1, length))
                if math.gcd(a, length) == 1:
                    break
            self.parameters.append((a, int(rng.integers(0, length))))

    def location(self, sample_id):
        if not 0 <= sample_id < self.permutations.size:
            raise IndexError('sample outside exported Levanter sampling plan; export a longer plan')
        block, offset = divmod(sample_id, self.block_size)
        base = int(self.permutations[block, offset])
        component = int(self.base_components[base])
        index = int(block * self.counts[component] + self.base_offsets[base]) % self.lengths[component]
        a, b = self.parameters[component]
        return component, (a * index + b) % self.lengths[component]


@dataclass(frozen=True)
class TokenShard:
    path: Path
    token_count: int


class ComponentDataset:
    def __init__(self, shards: list[TokenShard], sequence_length: int) -> None:
        if not shards:
            raise ValueError("a component must contain at least one token shard")
        self.shards = shards
        self.sequence_length = sequence_length
        self.sample_width = sequence_length
        self._arrays: dict[Path, np.memmap] = {}
        self._cumulative_tokens: list[int] = []
        total = 0
        for shard in shards:
            if shard.token_count < 1 or shard.path.stat().st_size != shard.token_count * 4:
                raise ValueError(f"token count does not match file size for {shard.path}")
            total += shard.token_count
            self._cumulative_tokens.append(total)
        self.num_windows = total // self.sequence_length
        if not self.num_windows:
            raise ValueError('component is too small for one sequence')

    def _array(self, path: Path) -> np.memmap:
        if path not in self._arrays:
            self._arrays[path] = np.memmap(path, mode="r", dtype=np.uint32)
        return self._arrays[path]

    def sample(self, window: int) -> torch.Tensor:
        if not 0 <= window < self.num_windows:
            raise IndexError('component window outside token cache')
        start = window * self.sequence_length
        shard_index = bisect.bisect_right(self._cumulative_tokens, start)
        previous = 0 if shard_index == 0 else self._cumulative_tokens[shard_index - 1]
        local_start, remaining = start - previous, self.sequence_length
        pieces = []
        while remaining:
            shard = self.shards[shard_index]
            width = min(remaining, shard.token_count - local_start)
            pieces.append(self._array(shard.path)[local_start:local_start + width])
            remaining -= width
            shard_index += 1
            local_start = 0
        tokens = np.concatenate(pieces).astype(np.int64, copy=False)
        return torch.from_numpy(tokens)


class WeightedTokenDataset:
    def __init__(
        self,
        manifest_path: Path,
        *,
        sequence_length: int,
        vocab_size: int,
        weights: dict[str, float],
        seed: int,
        sampling_plan: Path | None = None,
        eos_id: int = 128001,
    ) -> None:
        payload = json.loads(manifest_path.read_text())
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported or missing data manifest schema version")
        if payload.get("dtype") != "uint32":
            raise ValueError("only uint32 token manifests are supported")
        if payload.get("vocab_size") != vocab_size:
            raise ValueError(
                f"manifest vocabulary {payload.get('vocab_size')} does not match model vocabulary {vocab_size}"
            )
        manifest_components = payload.get("components", {})
        if set(manifest_components) != set(weights):
            raise ValueError(
                f"manifest components {sorted(manifest_components)} do not match "
                f"recipe components {sorted(weights)}"
            )
        self.seed = seed
        self.eos_id = eos_id
        self.names = list(weights)
        self.components: list[ComponentDataset] = []
        root = manifest_path.parent
        for name in self.names:
            entries = manifest_components[name]
            for entry in entries:
                if int(entry.get("byte_count", -1)) != int(entry["token_count"]) * 4:
                    raise ValueError(f"invalid byte count for {name}: {entry}")
                if int(entry.get("min_token_id", -1)) < 0:
                    raise ValueError(f"invalid minimum token ID for {name}: {entry}")
                if int(entry.get("max_token_id", vocab_size)) >= vocab_size:
                    raise ValueError(f"token ID outside model vocabulary for {name}: {entry}")
            shards = [
                TokenShard(
                    path=(root / entry["path"]).resolve(),
                    token_count=int(entry["token_count"]),
                )
                for entry in entries
            ]
            self.components.append(ComponentDataset(shards, sequence_length))
        self.plan = LevanterSamplingPlan(seed, weights, [c.num_windows for c in self.components], sampling_plan)

    def component_for_sample(self, sample_id: int) -> int:
        return self.plan.location(sample_id)[0]

    def sample(self, sample_id: int) -> torch.Tensor:
        component, window = self.plan.location(sample_id)
        return self.components[component].sample(window)

    def batch(self, sample_ids: Iterable[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        packed = torch.stack([self.sample(sample_id) for sample_id in sample_ids]).to(device=device)
        labels = torch.roll(packed, shifts=-1, dims=1)
        labels[:, -1] = -100
        return packed, labels

    def training_batch(self, sample_ids: Iterable[int], device: torch.device):
        inputs, labels = self.batch(sample_ids, device)
        boundaries = torch.zeros_like(inputs)
        boundaries[:, 1:] = (inputs[:, :-1] == self.eos_id).to(inputs.dtype)
        return inputs, labels, boundaries.cumsum(dim=1)
