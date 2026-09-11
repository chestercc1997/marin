# Marin baseline 130M: four-node, 32-GPU readiness

Date: 2026-08-22 (Asia/Shanghai)

## Decision

Use four servers with eight V100 GPUs per server:

| Node | Role | Planned GPUs | Private IP |
| --- | --- | ---: | --- |
| `zju-k39` | Ray head and JAX coordinator | 8 | `192.0.2.10` |
| `zju-k42` | Ray worker | 8 | `192.0.2.11` |
| `zju-k51` | Ray worker | 8, pending live confirmation | `192.0.2.12` |
| `zju-k53` | Ray worker | 8 | `192.0.2.13` |

Target world size: 32 processes, one JAX process per GPU.

Do not deploy Slurm for this run. The machines do not currently have
`slurmd`, `srun`, or Munge, while the repository already contains a Ray
placement-group launcher. Ray performs gang placement and process startup;
JAX/XLA and NCCL perform the actual multi-node gradient collectives over the
private `eth0` network.

The public endpoints at `cluster.example.invalid:31542-31545` are management SSH
endpoints only. Ray, JAX, NCCL, data replication, and checkpoint traffic must
use the private `192.0.2.0/24` network.

## Evidence available in the current K53 session

- K53 exposes eight NVIDIA V100 PCI devices at `05:00.0` through `0c:00.0`.
- `/root/marin/provenance/env_status/v100/zju-k53.json` is `READY` and records:
  - NVIDIA driver `580.173.02`;
  - Python `3.12.13`;
  - JAX `0.5.2`, JAX CUDA plugin/PJRT `0.5.1`;
  - Ray `2.45.0`;
  - Levanter `1.2.dev1437` and Haliax `1.4.dev378`.
- The current Codex sandbox does not expose `/dev/nvidia*`; therefore live
  `nvidia-smi` must be checked from an ordinary host SSH shell, not inferred
  from the sandbox device namespace.
- The last retained audits report eight V100s on K39 and K42.
- The last retained K51 audit reports only seven visible V100 PCI devices.
  A current eight-GPU K51 result is required before adopting the four-by-eight
  topology.

## Why this Codex session cannot yet audit the other nodes

The current K53 session contains `/root/.ssh/authorized_keys`, which permits
incoming access, but it has no outgoing SSH private key and no forwarded SSH
agent (`ssh-add` reports that no authentication agent is available).

Private-IP SSH connectivity to K39 and K42 reaches OpenSSH successfully and
offers `publickey,password`, but authentication from this session ends with
`Permission denied`. Accessing the public port mappings from inside the same
private network also times out because the gateway does not provide a usable
NAT hairpin path.

Do not copy a personal private key onto K53. The preferred access method is an
SSH agent-forwarded session or a Codex session started directly on K39.

## Live four-node audit

From any one of the four cluster nodes, run the bundled collector. It audits
the current node locally and uses the private network for the other nodes:

```bash
bash /root/marin/training/tools/audit_v100_4node_over_ssh.sh
```

If no SSH agent or private key is available, SSH prompts interactively for the
remote root password. A dedicated identity can instead be selected without
copying it into the script:

```bash
bash /root/marin/training/tools/audit_v100_4node_over_ssh.sh \
  --identity /path/to/dedicated/cluster/key
```

The script writes timestamped reports below `training/audits/` and makes no
changes on the remote nodes.

Alternatively, run the following from a workstation that can authenticate to
the four public SSH aliases:

```bash
for host in zju-k39 zju-k42 zju-k51 zju-k53; do
  echo "===== $host ====="
  ssh "$host" '
    hostname
    nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv,noheader
    ip -br -4 address
    /root/marin/envs/marin-v100-jax052/bin/python - <<"PY"
import importlib.metadata
import jax
print("jax", importlib.metadata.version("jax"))
print("ray", importlib.metadata.version("ray"))
print("devices", jax.devices())
PY
  '
done
```

All four nodes must report GPU indices `0-7`, the same driver version, the
same pinned package versions, and a working CUDA JAX device before the
four-node topology is accepted.

## Completed local launcher changes

On 2026-08-23 the validator, manifest example, Ray resource rendering,
authorization, and contract tests were migrated from the old five-node
`8+8+7+5+4` topology to:

```python
EXPECTED_SLOTS = {
    "zju-k39": 8,
    "zju-k42": 8,
    "zju-k51": 8,
    "zju-k53": 8,
}
```

The following local artifacts now agree on this topology:

- `training/tools/validate_v100_32gpu_cluster.py`;
- `training/configs/V100_32GPU_CLUSTER.example.json`;
- Ray resource rendering and contract tests;
- `training/authorizations/TRAIN_130M_V100_4NODE_32GPU_20260823.json`.

The GPU-free contract suite passes 28/28 tests, and the rendered plan contains
exactly eight bundles for each of K39, K42, K51, and K53. The strict resolved
manifest remains intentionally absent until the live audits prove all four
nodes and resolve the exact common driver runtime.

## Remaining training gates

Even after all four nodes confirm eight GPUs, the full 5,120-step baseline run
must wait for:

1. identical runtime trees and pinned environments on all four nodes;
2. verified private-network throughput and bidirectional JAX/NCCL collectives;
3. complete native tokenized training caches on every node;
4. a checkpoint path visible with identical semantics from all four nodes;
5. staged `preflight`, `collective`, `checkpoint_io`, `smoke10`, and
   `smoke100` success before the `full` stage.

The intended execution path is Ray + JAX + NCCL, not Slurm.
