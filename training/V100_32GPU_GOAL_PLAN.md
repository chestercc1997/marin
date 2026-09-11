# Marin 130M on 32 V100 GPUs

This document is the operating contract for the four-node, 32-GPU goal. It is
deliberately separate from the audited H800/BF16 1x contract: V100 hardware
requires a different precision and attention decision, so results must not be
reported as a bitwise reproduction of the H800 run.

## Fixed training allocation

| Node alias | Training GPUs | Global process IDs |
| --- | ---: | ---: |
| `zju-k39` | 8 | 0-7 |
| `zju-k42` | 8 | 8-15 |
| `zju-k51` | 8 | 16-23 |
| `zju-k53` | 8 | 24-31 |

This allocation replaces the superseded five-node `8+8+7+5+4` design. The
user selected K39, K42, K51, and K53 as four eight-GPU workers and removed
K180 from the training topology. The last retained K51 audit saw only seven
PCI devices, so the strict live preflight must prove all eight K51 devices
before any 32-GPU execution is allowed.

The launcher uses one Ray actor and one JAX process per selected GPU. Ray only
reserves and starts the workers. Model tensors and collectives are handled by
JAX/XLA and NCCL, not by Ray's object store.

The official 130M global batch is 128 sequences, so each GPU receives one
sequence per microstep and performs four gradient-accumulation microsteps per
optimizer update.

## Known facts and current blockers

- K39 is Ubuntu 22.04 in KVM with 72 vCPUs, 314 GiB RAM, and eight PCIe Tesla
  V100 32 GiB devices.
- The retained 2026-08-19 audits for K39, K42, and K51 predate the current
  environment rollout and are not sufficient to prove live training readiness.
  K53 has a later READY environment record for driver 580.173.02, JAX 0.5.2,
  and Ray 2.45.0. All four nodes still require a new ordinary-host-shell audit.
- K39 through K53 expose only Virtio `eth0` at `192.0.2.10` through
  `192.0.2.13`, all `/23` with MTU 1450 and no visible RDMA interface.
  Actual private-network throughput is not known yet.
- The audited VM images all report hostname `n1`. This is explicitly accepted:
  unique private IP plus unique Ray resource is the node identity, while every
  provenance record also retains the ZJU alias. No hostname mutation is needed.
- `/root/marin` is on a node-local ext4 disk, not shared storage.
- The environment READY record was produced under `/lpai/marin`; its relocated
  `/root/marin/envs` directory is not an installed environment and must not be
  trusted.
- The strict raw-data verifier now records DCLM as READY (256/256 pinned files)
  and ProofPile-2 as READY (8/8 pinned files). StarCoderData is the only raw
  component still NOT_READY (0/12): its official repository is gated and K39
  has no authorized `HF_TOKEN` in the current environment.
- Tokenized caches are not present on this K39 filesystem, so the refreshed
  training gate remains fail-closed. After the owner personally accepts the
  official StarCoderData terms and completes the pinned download, native
  tokenization and cross-node replica verification are still required. No
  mirror, substitute dataset, stale READY JSON, or missing cache directory is
  accepted by the launcher.

## Attention and precision decision

V100 is compute capability 7.0. CUDA FlashAttention-2 and NVIDIA Transformer
Engine fused attention require compute capability 8.0 or newer, so neither is
a valid V100 backend.

Pinned Levanter 1.2.dev1437 includes a blockwise, pure-JAX FlashAttention
implementation. The 130M model has sequence length 4096 and head dimension 64,
which are compatible with this implementation. The model must explicitly use
`AttentionBackend.JAX_FLASH`; leaving the backend at its GPU default first
tries unsupported Transformer Engine fused attention.

Candidate block sizes are 256, 512, and 1024. Select the winner with a one-GPU
forward/backward benchmark and confirm finite loss for at least 100 optimizer
steps. `VANILLA` is the correctness baseline.

The first V100 candidate precision is `p=f32,c=f16`. Because this pinned
Levanter code does not expose dynamic loss scaling, acceptance requires a
finite-loss/finite-gradient smoke test. `p=f32,c=f32` is the stable fallback.
The original `p=f32,c=bfloat16` contract is not an efficient V100 path.

## Parallelism decision

The 130M configuration has about 265.6 million trainable parameters after its
two untied 128,256-by-512 embedding matrices are included. It fits on every
32-GiB V100 with replicated Adam state, so the initial topology is pure data
parallelism:

- batch axis spread over all 32 devices;
- `fsdp_axis=None` so parameters and optimizer state remain replicated;
- tensor parallel size 1;
- per-device parallelism 1;
- gradient accumulation 4.

This avoids layer-by-layer FSDP all-gathers across the virtual Ethernet data
plane. If memory measurements disprove the fit, FSDP is reconsidered only
after measuring network cost.

An FP32 gradient for this model is about 1.06 GB. A simple 32-rank ring
all-reduce moves about 2.06 GB per rank per optimizer step. The theoretical
wire-time lower bounds are approximately 1.65 seconds at 10 Gbit/s, 0.66
seconds at 25 Gbit/s, and 0.16 seconds at 100 Gbit/s, before protocol and
contention overhead. Therefore 32 GPUs are accepted only after measurement;
if 32-GPU throughput is not materially better than 16 GPUs, the efficient
production allocation will use fewer training GPUs and assign the rest to
tokenization/evaluation.

## Cluster and environment target

All nodes must have the same values for the following before joining a run:

- Ubuntu release, kernel ABI needed by the driver, timezone, and synchronized
  clock;
- one exact NVIDIA proprietary data-center driver package and matching
  `nvidia-smi` runtime version on every node (not the open kernel module and
  not Nouveau); R550 is the initial candidate after confirming all node images;
- pinned CUDA 12 Python wheels from the Marin lock, including JAX 0.5.2,
  jaxlib/JAX CUDA plugin 0.5.1, cuDNN 9.5.1.17, and NCCL 2.26.2;
- Python and every package resolved from the same `uv.lock` and
  `pyproject.toml` hashes;
- Marin runtime commit `97cfef3590679c41908f5b9432d853b0228aac8c`;
- Ray 2.45.0 and identical node-local project paths;
- identical tokenizer, tokenized-cache manifests, and file hashes.

CUDA libraries come from the frozen Python environment. The host supplies the
proprietary NVIDIA driver only; avoid an unrelated system CUDA toolkit or an
`LD_LIBRARY_PATH` that shadows the locked wheels.

## Ray/JAX launch design

Ray runs on private addresses only. K39 is the head and coordinator. Each Ray
node advertises one custom numeric resource per allowed training GPU, for
example `zju_k39=8` and `zju_k53=8`. The launcher creates one atomic placement
group containing 32 bundles of one CPU, one GPU, and one unit of the matching
node resource. This enforces the 8+8+8+8 allocation and prevents a partial
run from starting.

Each actor receives:

- a dense process ID from 0 through 31;
- the same private K39 coordinator address and port;
- `num_processes=32` and `local_device_ids=[0]` after Ray restricts
  `CUDA_VISIBLE_DEVICES` to its assigned GPU;
- explicit `DistributedConfig` in Levanter;
- Ray auto-start disabled inside Levanter;
- all HTTP(S)/ALL proxy variables removed for JAX coordination;
- `NCCL_SOCKET_IFNAME=eth0` and, unless another node exposes RDMA,
  `NCCL_IB_DISABLE=1`.

The driver waits for the placement group to become ready before starting any
JAX actor. Any actor failure aborts the run and releases the group.

The checked-in implementation is
`training/tools/run_official_1x_v100_ray32.py`. It defaults to a read-only
plan. Its execution stages are `preflight`, `collective`, `checkpoint_io`,
`smoke10`, `smoke100`, and `full`; the full stage additionally requires
`--confirm-full-run`. Smoke and full stages use separate checkpoint
subdirectories so scheduler/data-loader state from a short run cannot
contaminate the official 5,120-step run. `collective` performs a real global
JAX `psum`, while `checkpoint_io` validates cross-node visibility, content
hashes, atomic rename, fsync, and cleanup without requiring training data.
The first `smoke100` launch must restore the full trainer state from
`smoke10/step-10`; subsequent identical `smoke100` launches restore their own
latest checkpoint. Re-running an interrupted `full` command uses the same
run ID and checkpoint root and therefore resumes the exact production state.
Every training stage first creates an immutable `RUN_CONTRACT.json` that pins
the manifest/topology, data-gate hashes, batch and parallelism, precision,
attention backend/block size, step target, and run ID. A changed invocation is
rejected before Ray allocation. Incomplete or beyond-target checkpoint trees
also fail closed; an already-complete target returns successfully without
occupying GPUs. Interrupted runs resume from the numerically greatest verified
`step-N` directory through an explicit `load_checkpoint_path`, avoiding
Levanter's default timestamp-based selection. A fresh stage explicitly sets
`load_checkpoint=False`; after its initial `smoke10` import, `smoke100`
resumes only from its own checkpoint root.

The `--scope` gate grows independently of the stage:

| Scope | Selected global slots | Purpose |
| --- | --- | --- |
| `k39-1gpu` | 0 | driver, environment, attention, and trainer correctness |
| `k39-8gpu` | 0-7 | intra-node collectives and one-node scaling |
| `k39-k42-2gpu` | 0, 8 | smallest real cross-node collective |
| `k39-k42-16gpu` | 0-15 | two-node scaling and checkpoint pressure |
| `all-32gpu` | 0-31 | four-node acceptance and production |

Stage progression is machine-enforced through timestamped provenance and
checkpoint contracts. A collective cannot bypass its same-scope preflight;
cross-node training cannot bypass collective/checkpoint I/O; and the final
run requires completed 1-, 8-, 2-, 16-, and 32-GPU smoke evidence, including
the 16- and 32-GPU 100-step restore tests. The latest attempt is authoritative,
so a newer failed retry blocks progression even if an older success exists.

Selected slots are remapped to dense JAX process IDs for each invocation, but
both the dense rank and immutable global slot are recorded. Validation-scope
checkpoints live below `checkpoint_root/validation/<scope>/...`; only the
all-32 scope uses the production stage paths. `full` is rejected for every
scope except `all-32gpu`.

Validation scopes scale the effective global batch as four sequences per
selected GPU: 4, 32, 8, 64, and 128 for the 1-, 8-, cross-node 2-, 16-, and
32-GPU scopes. With `per_device_parallelism=1`, every scope therefore exercises
four real gradient-accumulation microsteps per optimizer update without making
the 1-GPU smoke process 128 sequences per step. The 32-GPU smoke/full scope is
still the exact official global batch of 128.

This interpretation was checked against the exact locked Levanter
`1.2.dev1437` wheel (SHA-256
`f05f155a32ab2eb047bb21d5f41380d5c6a5d9eb3d771fee111e14bd1bc8cbe5`).
Its trainer defines the global microbatch as
`per_device_parallelism * data_axis_size` and uses
`train_batch_size / microbatch_size` accumulation steps. At 32-way pure data
parallelism, the configured values therefore mean a global microbatch of 32,
four accumulation steps, and four sequences per GPU per optimizer update.

`training/tools/render_v100_ray_commands.py` renders the per-node Ray 2.45
commands but never executes them. All inter-node Ray ports and JAX port 29500
must be bidirectionally reachable only on the verified private training
network. Ray requires direct worker-to-worker communication, so the public SSH
proxy is not a training data plane.
NCCL additionally uses kernel ephemeral TCP ports; production access must be
restricted to the four exact private IPs rather than mistakenly opening only
the fixed Ray/JAX ports or exposing a broad public rule.

## Data and checkpoint layout

Training data should be replicated to node-local SSD using a verified manifest;
each JAX process then reads only its addressable batch shard. Raw data need not
be copied to every node after tokenization. The V100 launcher deliberately
builds Levanter cache configs with `include_raw_paths=False`, so worker nodes do
not attempt to reopen K39-only raw paths.
At every training preflight, one actor per selected node performs a live full
file-set/size/SHA-256 verification against the tokenized manifest. This closes
the stale-status window while avoiding one full cache scan per GPU.

Distributed checkpoints require one path visible with identical semantics from
all four nodes. The preferred first implementation is a private-network NFS
checkpoint export with atomic-rename validation. Object storage is also valid
if credentials and bandwidth are available. Do not point distributed
TensorStore checkpoints at four unrelated local directories with the same
pathname.

## Validation gates

Do not skip gates or launch the full 5,120-step run directly.

1. Run `training/tools/audit_v100_multihost_node.sh` on each node and compare
   the reports.
2. Install and reboot into the NVIDIA proprietary driver on one node; verify
   all local GPUs and PCIe topology before repeating sequentially.
3. Build the frozen environment on one node, run a single-GPU JAX probe, and
   benchmark JAX Flash block sizes against vanilla attention.
4. Measure private-network latency and `iperf3` throughput one pair at a time.
5. Validate NCCL/JAX collectives on `k39-1gpu`, `k39-8gpu`,
   `k39-k42-2gpu`, `k39-k42-16gpu`, then `all-32gpu`.
6. Run 130M `smoke10` on one GPU, then 8 GPUs on one node.
7. Run 10-100 steps on 2 nodes, then all 4 nodes/32 GPUs; compare tokens/s,
   collective time, loss, GPU utilization, and checkpoint/resume.
8. Start the 5,120-step run only after data/tokenization gates and all
   environment hashes are READY.

The environment and attention tools are:

- `training/tools/bootstrap_v100_environment.sh` (read-only unless explicitly
  passed `--execute`; never changes the host driver);
- `training/tools/render_v100_infra_rollout.py` (renders the exact sequential
  driver/environment/NFS mutation and rollback review artifact but never
  executes it; unresolved package versions or node identities are accepted
  only in explicit example mode);
- `training/tools/benchmark_v100_attention.py` (read-only plan unless passed
  `--execute --node-alias zju-k39`, requires exactly one visible V100, and
  writes the measured auto-selection gate used by the trainer);
- `training/tools/benchmark_v100_private_link.py` (one bounded source/target
  pair per invocation; atomically records threshold evidence and never fans
  out);
- `training/tools/render_v100_network_commands.py` (renders the six strict
  K39↔worker forward/reverse tests but never executes them);
- `training/tools/resume_official_data_download.sh` (fail-closed pinned resume;
  execution requires `HF_TOKEN` plus explicit confirmation that the user
  accepted the StarCoderData terms);
- `training/tools/render_v100_acceptance_commands.py` (renders the complete
  staged Ray/JAX acceptance sequence but never executes it or confirms full
  training);
- `training/tools/verify_v100_tokenized_replica.py` (strict local-replica file
  set, byte size, and SHA-256 verification);
- `training/tools/verify_v100_runtime_tree.py` (immutable per-file runtime
  source inventory; the launcher performs one complete scan per selected
  node and lightweight manifest/pin checks in every GPU actor);
- `training/tools/validate_v100_32gpu_cluster.py` (strict topology and hash
  validation).

The concrete driver, NFS, local-cache, Ray, test-order, and rollback decisions
are in `training/V100_32GPU_INFRA_RUNBOOK.md`.

## Safety boundary

The inventory script is read-only. Driver installation, disabling Nouveau,
rebooting, opening private ports, exporting NFS, starting persistent Ray
daemons, and distributing SSH keys are infrastructure mutations and require an
explicit approval and rollback plan immediately before execution.

## Primary references

- JAX multi-controller guide: <https://docs.jax.dev/en/latest/multi_process.html>
- JAX installation and CUDA support: <https://docs.jax.dev/en/latest/installation.html>
- Ray placement groups: <https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>
- NVIDIA Transformer Engine attention support:
  <https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/attention/attention.html>
- FlashAttention CUDA GPU support: <https://github.com/Dao-AILab/flash-attention>
- NVIDIA CUDA Linux driver modules:
  <https://docs.nvidia.com/cuda/archive/12.6.0/cuda-installation-guide-linux/index.html>
