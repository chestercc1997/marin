# VertiKV 复现入口

所有本地训练、评测和分析入口均从脚本位置定位仓库。克隆目录可更名、移动或包含空格；无需创建原作者的目录结构。下列命令在仓库根目录执行，也可以用脚本的实际位置从其他工作目录调用。

## CPU：重建校准图与技术报告

需要 Python 3.11+（验证环境为 Python 3.12.13）及标准 `venv` 支持。

```bash
python3 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.lock.txt
.venv-analysis/bin/python workspace.py scaling --install
.venv-analysis/bin/python workspace.py verify
```

这会重建 Figures 03、05–11、历史横轴兼容图、对应 CSV/JSON，以及内嵌公式与图的离线 HTML。所需的小型输入已在仓库中，分析不需要 GPU、Ray、模型权重、原始训练数据或原作者的 Python 环境，也不联网获取文献。

原下游 Figures 01、02、04 及已完成评测记录保留。历史四图入口位于 `training/analysis/downstream_crosscheck/*/rebuild.sh`；其默认分数文件也指向仓库中归档的评测 CSV。

只校验发布副本、不生成文件：

```bash
python3 provenance/releases/20260911/verify_publication.py
sha256sum --check --quiet CURRENT_FILE_MANIFEST.sha256
```

完整文件清单校验对应提交时的产物；主动重建图表或运行 `workspace.py check` 会更新产物、时间戳及部分哈希，此后用 `workspace.py verify` 检查重新生成的分析。

## 训练：固定环境、数据与集群

V100 实验使用四节点、每节点 8 张 32GB V100，Python 3.12.13、JAX 0.5.2 / jaxlib 0.5.1，以及仓库中固定的源码和 lock。重新训练需要实际 GPU、数据下载权限及共享 checkpoint 存储。

1. 编辑 `training/configs/V100_32GPU_CLUSTER.json` 的节点 IP、主机和驱动信息；路径字段保留相对路径。`zju-k39` 等名称是实验拓扑中的逻辑别名，可映射到自己的机器。
2. 用 `training/tools/bootstrap_v100_environment.sh --plan --node-alias zju-k39 --expected-driver-version VERSION` 检查环境准备命令；按实际驱动填写 `VERSION`。准备好后用 `--execute` 安装固定依赖。每个节点都使用相同的仓库布局。可选的本地 lm-eval Git 缓存不存在时，安装器按 lock 中的上游 URL 和 commit 获取依赖。
3. 使用 `training/tools/download_current_training_subset.sh`、`run_native_tokenization.py` 及相应 `verify_*` 入口准备和验证数据；原 baseline 流程及数据说明见 [baseline 复现文档](REPRODUCE_130M_520M_CURRENT_ZH.md)。受限数据集的访问令牌通过环境变量提供。
4. 按 [训练入口索引](../training/tools/README.md) 完成节点、数据、通信和 checkpoint 检查后，再执行训练阶段。历史 READY 记录不替代当前机器的现场检查。

以下命令只生成 520M 计划，不分配 GPU 或启动训练：

```bash
python3 training/tools/run_vertikv_ours_v100_ray32.py \
  --model 520m --scope all-32gpu --stage smoke10
```

## 路径与连接配置

| 变量 | 默认值 / 用途 |
|---|---|
| `MARIN_ROOT` | 从脚本位置找到的仓库根目录；通常无需设置 |
| `MARIN_CHECKPOINT_ROOT` | `checkpoints/`；可设置为共享存储的实际位置 |
| `MARIN_CLUSTER_CONFIG` | `training/configs/V100_32GPU_CLUSTER.json`，用于读取节点信息 |
| `MARIN_ENV` | `envs/marin-v100-jax052`，用于 shell 训练入口 |
| `MARIN_PYTHON` | 当前 Python，控制 `workspace.py` 的分析子进程 |
| `MARIN_SUPPLEMENTARY_ROOT` | `provenance/scaling_inputs/vertikv-supplementary`，默认读取仓库内 OLMo 输入 |
| `MARIN_REMOTE_ROOT` | SSH 远端仓库位置，默认与当前仓库路径一致 |
| `MARIN_SSH_KEY` | SSH 基础设施工具需要的身份文件，由运行者提供 |
| `MARIN_SSH_HOST_FINGERPRINT` | 四节点 SSH 审计使用的可信主机指纹 |

相对配置路径以仓库为基准。系统管理脚本中的 `/etc`、`/proc`、`/sys` 等路径属于操作系统接口；修改 NFS 或驱动仍需要对应的系统权限。此次只做了 CPU 重建、路径迁移和合同测试，没有重新执行 GPU 训练。
