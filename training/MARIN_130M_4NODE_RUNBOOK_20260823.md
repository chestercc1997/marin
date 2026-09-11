# Marin baseline 130M：K39/K42/K51/K53 四机 32×V100 运行手册

更新时间：2026-08-23（Asia/Shanghai）

## 2026-08-23 最终验收状态

**四机 32×V100 已通过真实 Marin baseline 130M 训练 smoke 和断点续训验收，
可以启动正式训练；正式 5,120-step run 尚未启动。**

- `smoke10/all-32gpu`：2026-08-23 15:10:11 完成，状态
  `TRAIN_RETURNED_SUCCESS`；32 个 rank 固定分布为 K39/K42/K51/K53 各 8 个；
- `smoke100/all-32gpu`：从同一配置的 step 10 checkpoint 恢复，完成到
  step 100，2026-08-23 15:30:30 返回成功；
- step 10 checkpoint：
  `/mnt/marin-checkpoints/official_1x_v100_fp16/130m/smoke10/step-10`，metadata
  SHA-256 为
  `752d66caff28195cb0d4383c015efc4ba2d4140afdc1a4c7d8a1e6b6ac6e6de1`；
- step 100 checkpoint：
  `/mnt/marin-checkpoints/official_1x_v100_fp16/130m/smoke100/step-100`，metadata
  SHA-256 为
  `0ceebc0d56a65a17b92c3e426f47821938e77d3bcb34646436e3d52ed4d0cdc2`；
- 完成后 Ray 仍有四个 active node，无 pending/failure，资源已全部释放：
  `0/32 GPU` in use，四个节点标签各 `0/8` in use；
- K39 完整日志：
  `/root/marin/training/audits/acceptance_20260823/training_sequence_completed_update_checkpoint.log`；
- K39 最终 provenance：
  `/root/marin/provenance/training/V100_ALL_32GPU_SMOKE10_1787468337.json` 和
  `/root/marin/provenance/training/V100_ALL_32GPU_SMOKE100_1787469011.json`。

验收脚本的最终输出为：

```text
PASS stage=smoke10 scope=all-32gpu
PASS stage=smoke100 scope=all-32gpu
V100_32GPU_ACCEPTANCE_READY_FULL_RUN_NOT_STARTED
```

## 结论

这组机器不部署 Slurm。当前四台都没有 `slurmd`、`srun` 或 Munge，而 Marin
已经有固定拓扑的 Ray placement-group launcher。实际执行链路是：

`Ray 调度 32 个单 GPU actor -> JAX 多进程 -> NCCL/TCP eth0 梯度通信`

固定分配如下：

| 节点 | 私网 IP | GPU | 角色 |
| --- | --- | ---: | --- |
| `zju-k39` | `192.0.2.10` | 8×V100 | Ray head / JAX coordinator |
| `zju-k42` | `192.0.2.11` | 8×V100 | Ray worker |
| `zju-k51` | `192.0.2.12` | 8×V100 | Ray worker |
| `zju-k53` | `192.0.2.13` | 8×V100 | Ray worker |

四台实时审计均为 NVIDIA driver `580.173.02`、Python `3.12.13`、JAX
`0.5.2`、Ray `2.45.0`，严格 manifest world size 为 32。

## 已测出的网络边界

K39 到另外三台的六项双向私网测试全部连通，RTT 中位数为
`0.313–0.554 ms`，TCP 吞吐为 `8.415–9.018 Gbit/s`。这是一组 10GbE
级别链路：功能上可以训练，但 32 卡扩展效率可能受限。launcher 允许
`>=8 Gbit/s` 的 functional 链路进入下一关；真实 JAX/NCCL all-reduce 的
functional 门禁为该链路下限的 50%，即保守 ring bus bandwidth
`>=4 Gbit/s`。最终验收轮实测为：8 卡单机 `20.89`、2 卡跨机 `4.61`、
16 卡跨机 `8.64`、32 卡四机 `5.01 Gbit/s`，全部达到门槛。

## 数据与 checkpoint

- tokenized 数据契约：`2024 files / 152,429,746,282 bytes`；
- manifest SHA-256：`f1a9803a25d6eb245a867184cbcf504ab4be4280d43e46856ccea4b6921aa691`；
- 数据必须位于每台本地
  `/root/marin/data/tokenized/official_1p2b_1x_subset_v1`；
- 本地 tokenizer 位于 `/root/marin/data/tokenizer/llama3_1_8b`；四台的
  `tokenizer.json` SHA-256 均为
  `76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa`；
- checkpoint 由 K39 通过私网 NFSv4.2 导出；四台统一挂载到
  `/mnt/marin-checkpoints`；
- NFS 只监听 `192.0.2.10:2049`，rpcbind 只监听 `127.0.0.1:111`；
- 8MiB 四节点写读探针的 SHA-256 在四台完全一致，探针随后已清理。

## 启动 Ray

以下命令使用私网，不能把 `cluster.example.invalid` 的公网端口作为 Ray/NCCL 地址。

K39：

```bash
env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 \
  /root/marin/envs/marin-v100-jax052/bin/ray start --head --port=6379 \
  --include-dashboard=false --node-ip-address=192.0.2.10 --num-gpus=8 \
  '--resources={"zju_k39":8}' --object-manager-port=8076 \
  --node-manager-port=8077 --runtime-env-agent-port=8078 \
  --dashboard-agent-grpc-port=8079 --dashboard-agent-listen-port=52365 \
  --metrics-export-port=8080 --min-worker-port=20000 --max-worker-port=20127 \
  --disable-usage-stats
```

K42/K51/K53 分别把下面的 `NODE_IP` 和 `RESOURCE` 替换为
`192.0.2.11/zju_k42`、`192.0.2.12/zju_k51`、
`192.0.2.13/zju_k53`：

```bash
env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 \
  /root/marin/envs/marin-v100-jax052/bin/ray start --address=192.0.2.10:6379 \
  --node-ip-address=NODE_IP --num-gpus=8 '--resources={"RESOURCE":8}' \
  --object-manager-port=8076 --node-manager-port=8077 \
  --runtime-env-agent-port=8078 --dashboard-agent-grpc-port=8079 \
  --dashboard-agent-listen-port=52365 --metrics-export-port=8080 \
  --min-worker-port=20000 --max-worker-port=20127 --disable-usage-stats
```

## 运行严格验收

在 K39 上执行：

```bash
cd /root/marin
bash training/tools/run_v100_32gpu_acceptance_sequence.sh
```

脚本严格串行执行 1/8/2/16/32 GPU preflight、collective、共享 checkpoint
I/O，以及 1/8/2/16/32 GPU 的 smoke10/smoke100 与恢复链。任何一步非零退出
都会停止。脚本故意不启动正式 5,120-step run。

网络、collective 和 checkpoint I/O 已经通过、只需恢复训练 smoke 链时，
可在 K39 执行：

```bash
cd /root/marin
bash training/tools/run_v100_32gpu_training_sequence.sh
```

launcher 会在每个训练阶段重新核验最新门禁证据，不能用这个脚本绕过失败项。

## 已修复的 smoke 启动问题

- Levanter 的 Llama 转换器原先会隐式访问 gated 的
  `meta-llama/Llama-2-7b-hf`。V100 launcher 现在固定使用上述本地 tokenizer，
  清空未使用的 reference checkpoint，并设置 `HF_HUB_OFFLINE=1`、
  `TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`；
- 官方 130M warmup 为 2,000 步，不能直接用于 10/100 步 smoke。smoke 的有效
  warmup 被严格限制为总步数的一半（5/50）；正式 5,120 步仍使用官方 2,000，
  有效值同时写入 `RUN_CONTRACT.json`，不允许静默改变后恢复；
- JAX 平台列表固定为 `cuda,cpu`：默认训练设备仍是 CUDA，同时保留 Levanter
  输入分片所需的 CPU backend；
- 修正 Levanter checkpoint 回调的 completed-step 语义，并在每次 checkpoint
  后显式等待异步写入完成。验收现在只接受非临时 metadata、正确 step 编号和
  32 个 rank 一致的 SHA-256，不会把“训练函数已返回但 checkpoint 未写完”误判
  为成功。

## 验收通过后启动正式训练

只在验收脚本打印
`V100_32GPU_ACCEPTANCE_READY_FULL_RUN_NOT_STARTED` 后，在 K39 执行：

```bash
cd /root/marin
mkdir -p training/audits/full_130m_20260823
nohup /root/marin/envs/marin-v100-jax052/bin/python \
  training/tools/run_official_1x_v100_ray32.py \
  --manifest training/configs/V100_32GPU_CLUSTER.json \
  --ray-address 192.0.2.10:6379 --scope all-32gpu --stage full \
  --execute --confirm-full-run \
  > training/audits/full_130m_20260823/launcher.log 2>&1 </dev/null &
```

查看状态：

```bash
/root/marin/envs/marin-v100-jax052/bin/ray status --address=192.0.2.10:6379
tail -f /root/marin/training/audits/full_130m_20260823/launcher.log
find /mnt/marin-checkpoints/official_1x_v100_fp16/130m -maxdepth 3 -name metadata.json -print
```

同一条 full 命令可在中断后重新运行；launcher 会核对 `RUN_CONTRACT.json`，
拒绝不兼容的配置，并从最新完整 `step-*` checkpoint 恢复。所有脚本和文档
都不保存 SSH 密码。
