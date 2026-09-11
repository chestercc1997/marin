# 训练与评测工具导航

这里保留原脚本路径，因为启动链、合同、已有日志和远端运行会引用它们。逐文件分类见 [代码索引](../maintenance/CODE_INDEX.md)。本说明不改变既有训练授权；不要批量执行这些脚本。

| 工作 | 主要入口 | 使用提示 |
|---|---|---|
| 当前 scaling、采样与预算分析 | `../../workspace.py scaling --install` | CPU离线重算；不启动模型训练或评测 |
| 校准图/公式验证 | `../../workspace.py verify` | 检查输入、公式、图和文档链接 |
| VertiKV V100训练 | `run_vertikv_ours_v100_ray32.py` | 当前130/300/520M多机入口；原有gate/合同继续生效 |
| Baseline V100训练 | `run_official_1x_v100_ray32.py` | 与VertiKV共享的数据构造/基础设施；不要误当成官方已发布权重的原始训练 |
| 历史H800 / GPU4 / GPU8适配 | `run_official_1x_gpu4_train.py`、`run_official_1x_gpu8_train.py` | 历史路径保留；不是V100默认入口 |
| Paper-family下游评测 | `run_vertikv_downstream_ray.py`、`run_vertikv_downstream_family.py` | 与CORE评测协议不同；复用前检查模型尺寸、checkpoint和输出目录 |
| Marin CORE评测 | `run_vertikv_marin_core_ray.py` | 原始任务结果保存在checkpoint配套评测目录 |
| Paloma评测 | `eval_vertikv_paloma_c4_en.py` | 固定tokenizer、cache与全量评测口径 |
| 分数汇总 | `aggregate_vertikv_downstream.py`、`aggregate_vertikv_marin_core.py` | 汇总已有结果，不等同于重新评测 |
| 520M收尾 | `finalize_vertikv_520m_evaluation.py` | 检测到校准标记后只刷新新图并校验，不再覆盖旧评测记录或恢复旧compute轴 |
| 数据下载/固定子集/tokenization | `plan_official_1p2b_subset.py`、`run_native_tokenization.py`、`verify_native_tokenization.py` | 修改采样清单会改变数据流；不能以同seed宣称与官方full-pool等价 |
| CPU合同测试 | `test_vertikv_v100_contracts.py`、`test_v100_32gpu_contracts.py` | 先看测试说明，勿以语法检查通过替代完整数值测试 |

`sequence_*`、`bootstrap_*`、`recover_*`、Ray/network等脚本属于编排或基础设施；历史脚本并不等于可以安全删除的死代码。当前工作区没有单一打包入口，优先通过根目录导航定位。
