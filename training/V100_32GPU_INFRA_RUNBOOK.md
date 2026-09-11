# Four-node V100 infrastructure runbook

This runbook describes the intended end state. It is not authorization to
change drivers, services, mounts, firewalls, or routes. Execute each mutation
only after the four read-only audits agree and the user approves that phase.

`training/tools/render_v100_infra_rollout.py` turns the resolved cluster
manifest plus exact common driver/NFS package versions into a reviewable JSON
artifact. It never connects or mutates. Strict rendering is rejected while
the exact common driver or NFS package version is unresolved. Its mutation lists are split
into three independently approved phases: proprietary driver and reboot,
frozen user environment, and checkpoint NFS. Every node is processed in the
recorded order and progression stops after the first discrepancy.

## Evidence currently available

K39 has eight 32 GiB PCIe Tesla V100 devices, but currently loads Nouveau and
has no NVIDIA character devices or working `nvidia-smi`. Its only visible data
interface is Virtio `eth0`, `192.0.2.10/23`, MTU 1450. `/root/marin` is on a
1 TiB ext4 virtual disk with approximately 922 GiB free.

K39 runs kernel `5.15.0-78-generic` with matching headers installed. Its
current Ubuntu 22.04 repositories offer proprietary
`nvidia-driver-550-server=550.127.05-0ubuntu0.22.04.1`; no NVIDIA package is
currently installed. Boot mode reports no exposed EFI tree and `mokutil` is
absent, so Secure Boot remains unproven rather than assumed disabled. Its
package candidate must be refreshed before any installation.

K42, K51, and K53 have since been audited with the same OS/kernel/headers,
Nouveau state, Virtio `eth0`, `/23` network, MTU 1450, and no visible RDMA.
Their private IPs are `192.0.2.11`, `.144`, and `.145`. K42 has eight PCIe
V100s, the retained K51 audit has only seven visible SXM2 V100s, and K53 has
eight visible SXM2 V100s. Their retained driver candidate was
`550.163.01-0ubuntu0.22.04.2`, so a current four-node audit must replace these
stale package and GPU observations before selecting the exact common runtime.

Bounded three-packet checks from K39 reached K42, K51, and K53 with no loss and
average RTTs of 0.397, 0.631, and 0.564 ms respectively. This proves basic
same-subnet reachability and clears the latency threshold for those directions;
it does not establish TCP throughput, reverse reachability, or NCCL scaling.

For K42, K51, and K53, each private-IP SSH ED25519 key was read once and
matched to that node's already-trusted public gateway alias fingerprint
`SHA256:BAmpBVvhM0/ENUl5xYNNYSvGfSCM2qc3PUpfTjOtGdg`. One bounded BatchMode
login then succeeded directly over each private IP using `HostKeyAlias`, with
no new trust enrollment. All future node administration must use this verified
private path, not a public gateway hairpin.

## Selected topology

- K39: Ray head, JAX coordinator, 8 training GPUs, NFS checkpoint server.
- K42: 8 training GPUs.
- K51: GPUs 0-7, 8 training GPUs, pending a new live eight-device audit.
- K53: GPUs 0-7, 8 training GPUs.
- One Ray actor and one JAX process per GPU.
- Pure data parallelism over 32 ranks; no FSDP or tensor parallelism for 130M.
- Private interface only for Ray, JAX coordination, NCCL, NFS, and cache copy.
- Public SSH/Clash remains management access only and is never a collective
  data plane.
- Audited nodes currently share hostname `n1`; the manifest explicitly allows
  this cloned-image fact and keys placement by unique private IP and Ray
  resource instead of requiring a system hostname change.

The topology is accepted for production only if every private IP is mutually
routable, MTUs agree, median RTT is at most 2 ms, and measured throughput is at
least 20 Gbit/s. An 8-20 Gbit/s result is a conditional configuration that may
run but is expected to scale poorly; the 32-rank JAX collective benchmark is
the final performance authority.

## Driver phase (sequential, one node at a time)

1. Record Secure Boot state, kernel, headers, `lspci`, loaded modules, and the
   exact candidate shown by `apt-cache policy nvidia-driver-550-server`.
2. Require the same proprietary data-center driver package version on all four
   nodes. The rollout derives and pins the corresponding exact `nvidia-smi`
   runtime version (for example package `550.163.01-...` means runtime
   `550.163.01`) in the final manifest. Volta does not use NVIDIA's open GPU
   kernel modules.
3. On one node only, install the approved proprietary driver, disable Nouveau,
   rebuild initramfs, and reboot. Verify every UUID, 32 GiB memory size,
   compute capability 7.0, PCIe topology, persistence mode, and an empty error
   log before proceeding to the next node.
4. Keep the previous kernel bootable. The rollback is to remove only the
   newly approved NVIDIA package, remove its Nouveau blacklist, rebuild
   initramfs, and reboot to the recorded kernel.

The host supplies the driver only. Do not install a separate system CUDA
toolkit or export an `LD_LIBRARY_PATH` that shadows the frozen CUDA wheels.
Nouveau disabling uses the separately reviewed
`/etc/modprobe.d/marin-v100-disable-nouveau.conf`; rollback removes only that
file after confirming its content still matches the rollout artifact.

## Frozen user environment

Each node uses a node-local `/root/marin`; do not run Python or import source
from NFS. Before bootstrapping, replicate the immutable
`code/marin-97cfef3590679c41908f5b9432d853b0228aac8c`, its `-runtime` source
tree, the checked-in uv wheel, and the `training` tools over an approved
private transport. Verify the source commit plus `uv.lock`, `pyproject.toml`,
uv-wheel SHA-256, and
`training/manifests/V100_RUNTIME_TREE_MANIFEST.json` before installing
anything. The runtime manifest binds all 1,380 regular source files (currently
29,770,320 bytes) to one tree SHA-256 and rejects symlinks or incomplete-file
suffixes. Copy one node at a time and never copy `envs/` between hosts.

After the driver gate, run `training/tools/bootstrap_v100_environment.sh
--node-alias zju-kXX --expected-driver-version x.y.z --plan`, then replace
`--plan` with `--execute` after approval. Execution requires one of the four explicit aliases so cloned
hostname `n1` values cannot overwrite each other's provenance. It verifies the repository hashes,
extracts the pinned uv 0.12.3 standalone binary from the checked-in wheel,
installs uv-managed CPython 3.12.13, and syncs the immutable Marin lock with
the `cuda12` and `tokenize-train` extras. A failed sync may be resumed only
when the existing environment identifies as Python 3.12.13; incompatible
directories are never overwritten.

Run the bootstrap sequentially on all four nodes. Retain each
`provenance/env_status/v100/<zju-alias>.json` and require all package/hash
fields to match; each record also retains the actual hostname. The launcher
independently rechecks the environment from inside every one-GPU actor. Every
actor checks the runtime-manifest hash and `PINNED_COMMIT`; exactly one actor
per selected node performs the complete runtime-tree scan, avoiding 32
redundant scans while still proving all participating nodes. Every actor and
the K39 attention benchmark must also report the manifest's exact NVIDIA
runtime version; merely sharing driver major 550 is insufficient.

## Tokenized data: local replicas

The strict verifier currently records DCLM READY at 256/256 pinned files and
ProofPile-2 READY at 8/8; only StarCoderData remains NOT_READY at 0/12. The
official StarCoderData repository is gated. The owner must sign in to Hugging
Face, review and accept The Stack terms for `bigcode/starcoderdata`, and expose
an authorized read token only as `HF_TOKEN` in the interactive shell. Never
place that token in a command argument, file, tmux command, or chat. The
guarded resume entry point is:

```bash
training/tools/resume_official_data_download.sh --plan
training/tools/resume_official_data_download.sh \
  --execute --confirm-starcoder-terms-accepted
```

The execute path refuses a live downloader, a held system download lock, a
missing environment token, or a missing terms confirmation. It retries the
exact pinned components in order and runs the strict subset verifier; 401/403
responses fail immediately rather than being retried.

Training reads from the node-local path
`/root/marin/data/tokenized/official_1p2b_1x_subset_v1` on every node. Once K39
tokenization is complete:

1. Generate `data/manifests/V100_TOKENIZED_CACHE_MANIFEST.json` on K39 with
   `training/tools/verify_v100_tokenized_replica.py --create`.
2. Temporarily expose the completed cache read-only on the private network, or
   copy it using another administrator-approved private transport. Do not use
   the public SSH proxy for the bulk copy.
3. Copy to each node sequentially and run the same tool with `--verify`.
   Write its node-local signed status to
   `/root/marin/provenance/v100/TOKENIZED_REPLICA_READY.json` using
   `--status-out --node-alias zju-kXX`; it records the explicit node alias,
   hostname, path, byte count, and manifest SHA-256. The alias is mandatory
   because every audited VM currently reports hostname `n1`.
4. The Ray training preflight verifies that status against the local hostname,
   cache path, and reference manifest. Exactly one `local_slot=0` actor per
   selected node then rehashes the complete live cache; the other actors reuse
   the same manifest/count evidence. This catches post-READY mutation without
   hashing the cache 32 times.
5. Remove the temporary read-only distribution export after all four replicas
   are READY.

The launcher sets Marin's `include_raw_paths=False` when constructing the
Levanter data sources. Raw URLs are useful for logging but are not needed to
read a complete cache, so only K39 keeps the raw subset. Before Ray allocation,
the head also rejects stale READY JSON unless the actual cache directories,
manifest/status hashes, counts, byte totals, and writable checkpoint root all
agree.

## Checkpoints: NFSv4 on K39

Use a dedicated K39 export source such as
`/srv/marin-checkpoints-export` and mount it on **all four nodes, including
K39**, at `/mnt/marin-checkpoints`. Mounting K39 through its own export keeps
UID/root-squash behavior identical to workers. Restrict the export to the four
audited private IP addresses rather than the whole subnet.

Initial mount contract:

- NFSv4.2 over TCP, port 2049 on the private interface only;
- `hard,timeo=600,retrans=2,rsize=1048576,wsize=1048576,noatime`;
- root squashing retained, with a dedicated export owner/anonymous UID that
  can write the checkpoint tree;
- identical `/mnt/marin-checkpoints` path everywhere;
- no raw/tokenized training reads from this mount during production.

Before training, the launcher's `checkpoint_io` stage makes one concurrent
fsync write per selected rank, atomically renames them, verifies every hash
from every selected rank, and cleans only its own probe directory. Run it at
the staged scopes below, ending with all 32 writers. `smoke10` then exercises
the actual TensorStore checkpoint. `smoke100` must restore the matching
scope's `smoke10/step-10` before it is accepted.

Each stage directory contains an immutable `RUN_CONTRACT.json`. Resume is
allowed only when topology/manifest, cache evidence, global batch, precision,
attention backend/block size, and all other training fields match exactly.
`smoke100` additionally verifies the corresponding `smoke10` contract. The
launcher refuses incomplete `step-*` directories or steps beyond the target,
and treats an existing final checkpoint as an idempotent completed stage
without allocating Ray actors. For an interrupted stage it explicitly selects
the numerically greatest verified `step-N` directory as Levanter's
`load_checkpoint_path`; it does not rely on timestamp ordering. With no
checkpoint, `load_checkpoint=False` is explicit. `smoke100` uses `smoke10` only
as its step-zero initialization, then resumes from its own stage checkpoints.

K39's virtual disk has adequate capacity for the initial run but no demonstrated
redundancy. Permanent checkpoints should later be mirrored to approved object
storage or a second durable system; that copy is outside the critical training
path.

## Ray and NCCL

Generate exact commands from the resolved manifest with
`training/tools/render_v100_ray_commands.py`. Ray advertises custom resources
`zju_k39=8`, `zju_k42=8`, `zju_k51=8`, and `zju_k53=8` and binds
only to private IPs. The fixed private port contract is included in the
rendered JSON. Do not expose Ray ports publicly.

NCCL also opens TCP sockets from the kernel ephemeral port range; the fixed Ray
and JAX ports alone are insufficient. The preferred security rule is all TCP
**only among the four exact audited private IPs on the training interface**,
with no equivalent public-interface rule. NVIDIA documents a host-wide
`net.ipv4.ip_local_port_range` restriction as an alternative, but changing it
can affect unrelated applications and therefore requires separate approval and
testing; this runbook does not apply it automatically.

Until an audit proves RDMA exists on every node, use `NCCL_IB_DISABLE=1` and
`NCCL_SOCKET_IFNAME=eth0`. The launcher has these bounded scopes:

| Scope | GPUs | Nodes |
| --- | ---: | --- |
| `k39-1gpu` | 1 | K39 |
| `k39-8gpu` | 8 | K39 |
| `k39-k42-2gpu` | 2 | K39 + K42, one each |
| `k39-k42-16gpu` | 16 | K39 + K42, eight each |
| `all-32gpu` | 32 | K39 + K42 + K51 + K53 |

Run, in order:

1. render the exact K39-to-worker matrix with
   `training/tools/render_v100_network_commands.py`; run its six
   forward/reverse `ping`/`iperf3` pairs strictly one at a time;
2. Ray `preflight` at each scope, smallest to largest;
3. Ray `collective` with a 256 MiB payload per rank at each scope;
4. Ray `checkpoint_io` first on the two-node scopes and then `all-32gpu`;
5. On an idle K39 GPU, run the 1-GPU attention benchmark. It records vanilla
   plus JAX Flash block sizes 256/512/1024, rejects non-finite or numerically
   divergent candidates, and selects the fastest accepted implementation;
   then run `k39-1gpu` 130M `smoke10`;
6. `k39-8gpu` `smoke10`;
7. `k39-k42-2gpu` and `k39-k42-16gpu` `smoke10`, followed by the selected
   two-node `smoke100` restore test;
8. `all-32gpu` `smoke10`, checkpoint restore into `smoke100`, then the full
   run with its separate explicit confirmation.

Every non-production scope writes only below
`checkpoint_root/validation/<scope>/...`. Dense process ranks are recomputed
for each scope, while provenance retains the immutable global GPU slot. The
launcher refuses `--stage full` unless `--scope all-32gpu`.

The order is enforced, not merely documented. `collective` requires the latest
matching successful `preflight` provenance; `checkpoint_io` requires both; and
training requires those same-scope records (plus `checkpoint_io` for every
cross-node scope). Smoke stages require the completed checkpoint/contract from
the preceding 1→8→2→16→32 GPU scope. The full run additionally verifies every
listed smoke checkpoint, including both 16- and 32-GPU `smoke100`. A newer
failed retry supersedes an older success until that stage is rerun successfully.

Smoke scopes keep the production per-GPU workload constant instead of keeping
the global batch constant: effective global batch is `4 * selected_GPU_count`,
and `per_device_parallelism=1` yields four gradient-accumulation microsteps at
every size. This makes the small tests bounded while the 32-GPU scope naturally
uses the official global batch 128.
The exact locked Levanter 1.2.dev1437 implementation was inspected: it computes
the global microbatch as `per_device_parallelism * data_axis_size`, so this is
32 examples at full scale and `128 / 32 = 4` accumulation steps—not a generic
framework assumption.

After the real manifest passes strict validation, render the exact sequence
without executing it:

```bash
/root/marin/envs/marin-v100-jax052/bin/python \
  /root/marin/training/tools/render_v100_acceptance_commands.py \
  /root/marin/training/configs/V100_32GPU_CLUSTER.json
```

The renderer deliberately leaves the final command unusable until
`--confirm-full-run` is added after the final human gate. Each earlier command
writes a provenance JSON record and must exit successfully before proceeding.
Training commands default to `--attention-backend auto`; the launcher resolves
that value from `provenance/v100/V100_ATTENTION_BENCHMARK.json` and binds its
SHA-256 plus the effective backend into `RUN_CONTRACT.json`. An explicitly
requested Flash block that did not pass the benchmark is rejected.

Any failed stage stops progression. Do not compensate for a failed private
route by tunneling 32-rank NCCL through Clash or public SSH.
Each client atomically writes manifest/IP/interface/MTU-bound evidence below
`provenance/network/v100`. Every cross-node stage rechecks both directions for
each participating worker and requires at least 20 Gbit/s receiver throughput
with median RTT at most 2 ms. The diagnostic 8–20 Gbit/s conditional state is
useful for explaining poor scaling but does not satisfy the efficient-training
gate.
The next `collective` layer is independently performance-gated: every selected
multi-GPU scope must report at least 8 Gbit/s conservative ring bus bandwidth.
TCP can therefore pass while a bad NCCL/JAX configuration still blocks
checkpoint and training progression.
