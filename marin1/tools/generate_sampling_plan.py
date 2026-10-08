#!/usr/bin/env python3
"""Recreate a pinned sampling array without changing its plan or expected hash."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/sampling/seed-0.json')
    args = parser.parse_args()
    payload = json.loads(args.plan.read_text())
    target = args.plan.parent / payload['permutations']
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != payload['permutations_sha256']:
            raise ValueError('existing array does not match the pinned plan')
        print('Existing sampling array matches the pinned SHA256')
        return
    import jax
    import jax.numpy as jnp
    if jax.__version__ != payload['jax_version']:
        raise ValueError('install the pinned sampling optional dependency')
    data_key = jax.random.split(jax.random.PRNGKey(payload['seed']), 4)[0]
    mix_key, shuffle_key = jax.random.split(data_key)
    seeds = []
    for _ in payload['component_rng_seeds']:
        shuffle_key, subkey = jax.random.split(shuffle_key)
        seeds.append(int(jax.random.randint(subkey, (), 0, 2**30)))
    if seeds != payload['component_rng_seeds']:
        raise ValueError('component seed stream differs from the pinned plan')
    blocks, block_size = payload['blocks'], payload['block_size']
    permutations = np.empty((blocks, block_size), dtype=np.uint16)
    base = jnp.arange(block_size, dtype=jnp.int32)
    compute = jax.jit(jax.vmap(lambda i: jax.random.permutation(jax.random.fold_in(mix_key, i), base)))
    for start in range(0, blocks, 128):
        stop = min(start + 128, blocks)
        permutations[start:stop] = np.asarray(compute(jnp.arange(start, stop, dtype=jnp.uint32)))
    temporary = target.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.save(stream, permutations, allow_pickle=False)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != payload['permutations_sha256']:
        temporary.unlink()
        raise ValueError('generated sampling array differs from the pinned SHA256')
    temporary.replace(target)
    print('Sampling array generated and pinned SHA256 verified')

if __name__ == '__main__':
    main()
