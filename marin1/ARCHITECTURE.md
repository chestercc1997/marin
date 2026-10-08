# Architecture and equivalence boundary

The port keeps the experiment definition but replaces the execution stack.

| Concern | Existing Marin path | marin1 path |
|---|---|---|
| Tensor framework | JAX/XLA | PyTorch |
| Model framework | Haliax/Equinox/Levanter | `torch.nn.Module` |
| Launch | Marin executor/Ray/JAX devices | single- and multi-node `torchrun` |
| Collectives | XLA/NCCL | DDP/NCCL |
| Checkpoint | Levanter/Orbax | `torch.save` |
| Training data | Levanter TensorStore cache | raw `uint32` memory map |

VertiKV uses, for each layer and K/V stream:

```text
state_l = (1 - sigmoid(retention_l) * write_l) * state_(l-1)
          + write_l * projection_l

fused_l = (1 - read_l) * projection_l
          + read_l * RMSNorm_no_affine(state_l)
```

The write and read gates are token- and KV-head-dependent projections of the
normalized layer input. Fusion occurs before RoPE and causal attention. The raw
state is carried through depth and discarded after the forward pass.

Formal comparisons must pair baseline and VertiKV from this PyTorch stack with
the same seed, data manifest, GPU count, global batch, and schedule. A PyTorch
checkpoint is not interchangeable with an old JAX checkpoint.
