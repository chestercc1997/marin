"""Pinned VertiKV 1.2B 1x run, using the shared clean sixteen-GPU pipeline."""
from .baseline1x import main

if __name__ == '__main__':
    raise SystemExit(main(variant='vertikv', profile_name='vertikv16gpu.json'))
