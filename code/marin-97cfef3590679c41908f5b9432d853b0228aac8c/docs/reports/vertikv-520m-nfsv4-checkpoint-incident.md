# VertiKV 520M 多机 NFSv4 checkpoint 故障复盘

## 摘要

2026-09-02，VertiKV 520M 在 4 台服务器、32 张 V100 上训练时，周期性地在 checkpoint
提交阶段失败。TensorStore 报 `fsync` 的 `EIO`，训练守护进程虽然会自动重启，但每次仍会遇到
相同的存储故障。与此同时，恢复脚本错误地把已经完整提交、但带有
`"is_temporary": true` 的 checkpoint 当成半成品隔离，导致部分重启从 step 0 开始。

故障包含两个相互放大的问题：

1. 四台克隆节点使用相同 hostname `n1`，且 Linux NFS 客户端的
   `nfs4_unique_id` 为空。它们访问同一个 NFSv4 export 时发生客户端身份冲突，NFS open/lock
   state 被反复回收，最终在 checkpoint 的 `fsync` 提交阶段返回 I/O error。
2. 恢复工具误解了 Levanter checkpoint 元数据中的 `is_temporary`：它表示保留策略，不表示
   checkpoint 尚未写完。误判使本可恢复的 checkpoint 被移出 live 目录。

修复后，训练从已验证的 `step-272` 继续，并成功提交了 `step-285`、`step-301` 和
`step-317`。截至 2026-09-02 21:24 CST，训练已到 `step-320`；随后按用户要求将 checkpoint
策略调整为每 500 step，并从 `step-317` 重启。期间未再出现 NFS reclaim 或 I/O 错误。
重启后的 32 个 JAX process 均成功加载该 checkpoint；22:06 CST 已重新跑到 `step-320`，
`loss=4.83`，`step-318` 到 `step-320` 实测约 56.5 秒/step，恢复到变更前的正常吞吐。

## 影响

- 工作负载：VertiKV 520M，bf16，32 × V100。
- checkpoint 存储：`192.0.2.10:/srv/marin-checkpoints-export`，NFSv4.2。
- 直接影响：训练在 checkpoint 周期反复失败，守护进程累计进行了多次无效重启。
- 数据影响：没有发现已提交 checkpoint 损坏；未完成的目录被移到隔离区，可追溯且可恢复。
- 进度影响：有效的临时 checkpoint 曾被误隔离，因此若只依赖 live 目录，训练会从 step 0
  重新开始。

## 故障特征

训练在普通计算阶段表现正常，loss 持续下降；错误只在异步 checkpoint 等待完成时出现：

```text
ValueError: UNKNOWN: Error writing local file ".../step-174/.../weight/0.0.0":
Failed to fsync file [OS error 5: Input/output error]
```

NFS 服务端在相同时间窗口出现：

```text
NFS: __nfs4_reclaim_open_state: Lock reclaim failed!
```

几个容易误导排查的现象：

- 普通文件读取和大部分写入可以成功，只有最终 `fsync` 暴露问题。
- NFS 服务进程、export 和底层 ext4 文件系统均在线。
- 服务端磁盘容量约使用 60%，inode 使用率约 1%，没有块设备或 ext4 错误。
- 训练 loss 正常，因此这不是模型数值不稳定或 GPU 故障。
- 自动重启不能修复 NFS 客户端身份冲突，只会在下一个 checkpoint 再次失败。

## 根因分析

### NFSv4 客户端身份冲突

四个节点来自同一镜像，inventory 名称和地址不同，但操作系统 hostname 都是 `n1`：

| 节点 | 地址 | 修复后的 `nfs4_unique_id` |
| --- | --- | --- |
| zju_k39 | `192.0.2.10` | `marin-nfs-zju-k39` |
| zju_k42 | `192.0.2.11` | `marin-nfs-zju-k42` |
| zju_k51 | `192.0.2.12` | `marin-nfs-zju-k51` |
| zju_k53 | `192.0.2.13` | `marin-nfs-zju-k53` |

Linux NFSv4 使用稳定的 client owner identity 与服务端建立 stateful 会话。在
`nfs4_unique_id` 为空、hostname 又完全相同时，克隆节点可能向服务端声明冲突的身份。服务端
观测到的表现是客户端不断 attach/detach，已有 open/lock state 进入 reclaim；TensorStore 在
分片写入后的 durability barrier 调用 `fsync` 时收到 `EIO`。

临时把四台机器改成不同 hostname 后，NFS 客户端冲突消失，但训练 manifest 要求 hostname
为 `n1`，因此改 hostname 不是这个集群的最终方案。最终保留 hostname `n1`，只为 NFS 模块
配置每节点唯一的 `nfs4_unique_id`。

### checkpoint 恢复语义误判

旧恢复逻辑把任何 `is_temporary != false` 的目录都视为无效 checkpoint。这与 Levanter 的实际
语义不符：

- `is_temporary` 是 retention-policy 标记。按时间间隔生成的 checkpoint 可以在下一次成功
  保存后被替换，所以会标为 `true`。
- `metadata.json` 由异步保存完成回调写入；只有所有 TensorStore 分片提交完成后才会出现。
- 因此，带有合法 `metadata.json` 且 `is_temporary: true` 的目录是有效恢复点，不是半写目录。

这个误判解释了为什么训练即使曾经成功保存 checkpoint，重启后仍可能从零开始。

## 修复过程

### 1. 停止写入者

在修改 NFS 客户端身份和重新挂载前，先停止训练 tmux、外层 sequence 和 Ray workers，并确认
32 张 GPU 已释放。不要在有进程持有 mount 下文件描述符时强制卸载。

### 2. 为每个节点设置唯一 NFSv4 identity

节点运行时配置：

```bash
node_nfs_id=marin-nfs-zju-k39  # 每台机器必须使用不同值
printf '%s' "$node_nfs_id" | sudo tee /sys/module/nfs/parameters/nfs4_unique_id
```

持久化到 `/etc/modprobe.d/marin-nfs-client-id.conf`：

```text
options nfs nfs4_unique_id=marin-nfs-zju-k39
```

每个节点都要使用与 inventory 对应的唯一值。配置后卸载并重新挂载 checkpoint export，使新
client identity 建立新的 NFSv4 会话。若 NFS 模块在 initramfs 中提前加载，还应按发行版要求
更新 initramfs；本集群的 NFS 挂载发生在本地根文件系统启动之后，modprobe 配置即可生效。

### 3. 验证服务端看到四个独立客户端

在 NFS 服务端检查：

```bash
for client_dir in /proc/fs/nfsd/clients/*; do
  awk -F': ' '/^(name|status):/ { print }' "$client_dir/info"
done
```

修复后应同时看到四个 `status: confirmed` 客户端，例如：

```text
Linux NFSv4.2 marin-nfs-zju-k39/n1
Linux NFSv4.2 marin-nfs-zju-k42/n1
Linux NFSv4.2 marin-nfs-zju-k51/n1
Linux NFSv4.2 marin-nfs-zju-k53/n1
```

### 4. 修正 checkpoint 恢复判断

`training/tools/recover_incomplete_checkpoint.py` 的判断改为：

- `metadata.json` 缺失、不可解析时才视为未完成。
- metadata 中的 step 必须与 `step-N` 目录名一致。
- timestamp 必须是合法 ISO 时间。
- `is_temporary` 必须是 boolean，但 `true` 和 `false` 都是有效值。
- relaunch 前先在 checkpoint 根目录执行小文件 write + `fsync` 探针；探针失败就不启动训练。
- 无效目录通过同一文件系统内的原子 rename 移到隔离区，并追加审计日志，而不是删除。

对应单元测试覆盖：完整永久 checkpoint、完整临时 checkpoint、缺 metadata、step 不匹配和
非 boolean retention flag。

### 5. 恢复最高有效 step 并重新启动

对隔离区中的 checkpoint 检查 metadata、Zarr 数组定义、分片数量和文件大小后，选择最高的
完整恢复点 `step-272` 原子移回 live 目录。训练程序随后明确记录：

```text
Discovered latest checkpoint .../step-272
Loading checkpoint .../step-272
Resuming training from step 272
```

外层 sequence 继续由 tmux 守护；未来进程退出时，恢复器先做存储探针和 checkpoint 筛选，
然后从最新有效 step 重新启动。

## 验证结果

### 多节点 checkpoint I/O 压测

使用正式 32-rank checkpoint I/O stage：每个 rank 写 16 MiB、`fsync`、原子 rename，并由每个
rank 读取和校验全部 32 个文件。

- 32/32 rank 写入成功。
- 每个 rank 验证 512 MiB 数据。
- 缺失文件：0。
- hash mismatch：0。
- 清理成功。
- provenance：
  `/root/marin/provenance/training/V100_ALL_32GPU_CHECKPOINT_IO_1788350908.json`。

### 真实训练 checkpoint

| checkpoint | 提交时间（CST） | Zarr 数组 | 数据分片 | 分片字节 | 结果 |
| --- | --- | ---: | ---: | ---: | --- |
| `step-285` | 20:48:29 | 72 | 72 | 8,778,362,682 | 成功 |
| `step-301` | 21:04:27 | 72 | 72 | 8,780,170,574 | 成功 |
| `step-317` | 21:20:01 | 72 | 72 | 约 8.78 GB | 成功 |

两次 checkpoint 都有 145 个文件、无零长度文件、无缺失数组分片。恢复器复检返回
`checkpoint_recovery_noop`。第二次保存后训练继续推进到 `step-308`，证明保存完成后计算和
collective 通信仍正常。

### NFS 与集群状态

- 服务端持续看到四个独立、confirmed 的 NFSv4 client。
- 修复后的内核日志没有新的 `Lock reclaim failed`、`I/O error` 或 `fsync` 错误。
- Ray 四个节点均 active，无 recent failure。
- 32/32 GPU 被 placement group 正常占用。

## 完成时间估算

截至 2026-09-02 21:11 CST，进度为 `step-308 / 10240`。使用修复后
`step-275 → step-308` 的实际墙钟时间计算：

```text
平均耗时 = 60.7 秒/step（已包含周期 checkpoint 开销）
剩余步数 = 10240 - 308 = 9932
预计剩余时间 = 9932 × 60.7 秒 ≈ 167.4 小时 ≈ 6 天 23 小时
```

无额外故障时，预计在 **2026-09-09 20:30 CST 左右**完成。运维排期应预留节点抖动、Ray
重启和吞吐波动，建议使用 **2026-09-10** 作为保守完成日期。该估算应随实际长期吞吐滚动
更新。

### 后续 checkpoint 策略调整

上述 ETA 使用故障验证期间的 15 分钟 checkpoint 周期。2026-09-02 21:24 CST，在连续三次
checkpoint 成功后，full 阶段策略按用户要求改为：

```text
time-based save interval: disabled
step-based checkpoint interval: 500 completed optimizer updates
forced final checkpoint: step 10240
```

按约 56 秒/step 计算，正常情况下约每 7.8 小时保存一次；下一次 checkpoint 是 `step-500`，
随后是 1000、1500 等 500 的倍数。最坏情况下，节点故障会回滚接近 500 step。全程约产生
20 个 step checkpoint，每个约 8.2 GiB，预计新增约 164 GiB；调整时 NFS 剩余约 392 GiB，
容量足够。

策略变更需要重启，因为 CheckpointerConfig 在进程启动时构造，不能热更新。变更前先停止外层
sequence 防止旧配置自动重启，确认 `step-317` 已完整提交，再同步更新 launcher 和
`RUN_CONTRACT.json`，最后重新启动。四个节点部署后的 launcher SHA-256 均为
`f96426a1f565ba83eb2abd834c6c9a05c3541afd47e043bba32dcfc45eb89d71`，配置值一致为
`save_interval=None`、`every=500`。

线上验证显示，JAX 成功初始化 32 devices / 32 processes，Levanter 明确记录
`Resuming training from step 317`，随后重新计算并完成 `step-318` 到 `step-320`；四台服务器的
32 张 V100 均达到 100% utilization。由于停机发生在 `step-320`、最近一次完整 checkpoint 是
`step-317`，恢复后重复计算 3 step 属于预期行为。

## 快速诊断手册

客户端检查：

```bash
hostname
cat /sys/module/nfs/parameters/nfs4_unique_id
findmnt -t nfs,nfs4
```

服务端检查：

```bash
find /proc/fs/nfsd/clients -mindepth 1 -maxdepth 1 -type d | wc -l
for client_dir in /proc/fs/nfsd/clients/*; do
  cat "$client_dir/info"
done
journalctl -k --since '-30 min' | grep -E \
  'NFS: __nfs4_reclaim_open_state|I/O error|nfs.*error'
```

checkpoint 完整性最低检查项：

1. `metadata.json` 存在且 JSON 可解析。
2. metadata step 与目录名一致。
3. `is_temporary` 是 boolean；不要把 `true` 当成未完成。
4. 所有 `.zarray` 对应目录至少存在一个数据分片。
5. 没有意外的零长度文件。
6. 保存日志出现 `Saved checkpoint`，而不仅是 `Saving checkpoint`。
7. 保存后至少再完成一个训练 step。

## 防复发建议

1. 镜像克隆或裸机初始化时，根据稳定 inventory ID 生成唯一 `nfs4_unique_id`，不要依赖
   hostname 唯一性。
2. 多机训练 preflight 应查询 NFS 服务端，确认客户端数量等于预期节点数且全部 confirmed。
3. 正式长跑前执行与真实并发度相同的多 rank write/fsync/rename/read/hash 测试。
4. 把 `metadata.json` 作为提交完成标记；恢复逻辑必须与 checkpoint 库的 retention 语义一致。
5. 新 checkpoint 完整提交前保留旧恢复点；只在新 metadata 落盘后清理旧 checkpoint。
6. 监控 NFS reclaim、client attach/detach 和 checkpoint latency，并在首次异常时阻止自动重启
   风暴。
7. 在恢复器测试中固定保留 `is_temporary: true` 的回归用例。

## 结论

这次故障不是 NFS 容量不足、磁盘损坏或模型异常，而是克隆节点共享 NFSv4 identity，叠加
checkpoint 恢复工具对 retention flag 的语义误判。唯一化 NFS client identity 解决了底层
`fsync EIO`；修正恢复判断保证已提交 checkpoint 不再丢失。验证必须同时覆盖存储并发、真实
checkpoint 提交、恢复器判定以及保存后的训练推进，单独的 mount/read 测试不足以证明问题已
解决。
