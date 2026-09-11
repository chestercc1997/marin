# VertiKV：Marin / OLMo 指数审计与 Dynamic Convolution 对照

2026-09-11。本报告使用已完成的模型与归档日志重新计算，没有启动新的训练。主图为 [校准版 PDF](vertikv_scaling_audit/03_loss_scaling_plus_candidate.pdf)，另提供 [历史横轴拟合版](vertikv_scaling_audit/03_legacy_axis_fitted.pdf)、[OLMo 同风格重绘](vertikv_scaling_audit/05_olmo_paper_scaling_refit.pdf)、[诊断图](vertikv_scaling_audit/06_marin_olmo_diagnostics.pdf)、[逐点数据](vertikv_scaling_audit/calibrated_points.csv) 和 [完整计算结果](vertikv_scaling_audit/audit.json)。

阅读建议：如果 Markdown 中的公式没有正常显示，请打开 [离线排版阅读版](VERTIKV_SCALING_TECHNICAL_REPORT.html)。该版本内嵌公式与图，不需要联网或安装公式插件。只看分析结论可读第0节；计算细节集中在第2节。

## 0. 本次重点：OLMo baseline 的 compute–loss 指数为什么偏离 Dynamic Conv / Marin？

**这里分析的是曲线斜率，不是 baseline 的绝对高度，也不以下游平均分替代这个问题。** 先固定符号：L 是验证 loss，C 是训练计算量；幂律写为：

$$
L(C)=a\,C^{-\alpha}
$$

a 控制曲线高度，α 是本次关心的下降指数。**OLMo 的 α 偏大，表示曲线更陡，不是随 compute 增长下降得更慢。** 这一区分决定了后面如何排查训练问题。

**继续核查后的归纳：目前不能把差异归结为“OLMo没配置好，而Marin天然更好”。** 已经分离出验证域聚合和compute计数对指数的直接影响；Marin复现曲线仍缺独立原始eval端点；OLMo训练轨迹只弱支持小尺度优化不足，不能证明它是剩余差异的主因。下面按“已核实 → 尚不能归因”展开，不把配置差异清单当作因果结论。没有重新训练。

### 0.1 先把 Dynamic Convolution Fig.3 的“常数”算清楚

对照的是 Sieberling 等人的 *Dynamic Short Convolutions Improve Transformers*，Fig.3、Appendix C/D。其图例把 baseline 与 QKV Dynamic Conv 的指数都显示为0.054。为避免拿舍入值当精确公式，本次从官方SVG的刻度、散点中心及曲线路径分别恢复数值；两种恢复结果相互吻合。这是**公开图形的数值重建，不是获得了原始训练日志**。[论文与原图](https://arxiv.org/html/2606.03825v1#S3.F3)

| Fig.3 曲线 | 恢复的 a（约） | 恢复的 α（约） | 原图箭头的重算结果 |
|---|---:|---:|---:|
| Transformer baseline | 2.826301 | **0.054464** | 参考曲线 |
| Dynamic Conv，QKV | 2.777509 | **0.053672** | **1.3348×**，目标loss约2.477882 |
| Dynamic Conv，all-linear | 2.745624 | **0.052834** | **1.5967×**，目标loss约2.453240 |

把恢复的散点做自由 log–log 最小二乘，得到的系数与原图曲线路径一致。因此原图与**自由拟合指数**一致，并不是先强制设置一个共同的0.054。本次约0.054464的结果，才是对应baseline的具体经验值。

只用图例的2.826、2.778和两个0.054，会算出约1.3733×；使用未舍入的恢复参数与原图目标loss，才得到1.3348×。这说明**原图的1.33×是合理的，显示精度不能代替计算精度**。两个placement的箭头目标还不完全相同，不应把它们解释成严格相同目标上的对照。

![Dynamic Conv Fig.3 的矢量点重建与精细系数](vertikv_scaling_audit/10_dynamic_conv_fig3_reconstruction.png)

图A：重绘自上述论文Fig.3，保留各面板自己的目标loss，增加系数显示精度。原作 Sieberling et al.，2026，CC BY 4.0；这里没有运行Dynamic Conv训练。

### 0.2 OLMo 的“偏离”里，哪些已经能直接量化？

| 固定哪些量，只改什么 | baseline α | 直接说明什么 |
|---|---:|---|
| OLMo，原paper横轴＋11域平均CE | **0.063747** | 用户原图中的偏离确实存在 |
| 同一批OLMo checkpoint、同一横轴，仅改为C4-en CE | **0.057601** | 域聚合使斜率增加约0.00615，不只是改变高度 |
| 同一OLMo macro loss，补齐attention/head解析成本 | **0.071994** | 修正compute后更陡，不能靠补FLOPs把它“修回0.054” |
| 同一OLMo C4-en loss，使用完整解析成本 | **0.065058** | 换单域也不能消除全部差异 |
| Marin复现baseline，原历史横轴 | **0.050000** | 历史端点与既有0.050拟合几乎重合，见0.4节 |
| Marin复现baseline，完整解析成本 | **0.051620** | 当前主图结果，仍采用用户指定的复现baseline |

**关键证据：同一组OLMo模型并没有唯一的“框架指数”。** 在同一个完整compute轴上，Reddit域约0.05398，S2ORC约0.05450，C4-en约0.06506，Stack约0.10952。前两个域本身就接近参考0.054，而11域macro约0.07199。这里没有更换训练代码、模型权重或训练集，只改变对已有checkpoint的观察指标。

这不是用“指标不同”回避问题：把每个域的曲线写成幂律，**平均loss的局部斜率是各域局部斜率的loss加权组合**，并不要求每个域或它们的平均都具有同一个指数。完整域表和逐点loss见 [指数审计数据](vertikv_scaling_audit/exponent_reference_audit.json)。

![同一批OLMo checkpoint的分域指数与固定指数残差](vertikv_scaling_audit/09_olmo_domain_slope_diagnostics.png)

图B：左图使用完全相同的OLMo完整compute轴；右图强制指数为0.054、但仍允许最优截距，检查剩余误差。因此显示的是**斜率失配**，不是随意选择曲线高度造成的误差。没有置信区间或多seed因果结论。

### 0.3 与 Dynamic Conv 使用更接近的 compute 定义后，差距还在吗？

在。不能因为两边都把横轴叫作“full compute”，就认为计算项完全一致。Dynamic Conv Appendix D 使用：

$$
C_{\mathrm{DC}}=\frac{6N_{\mathrm{ne}}D+12n_{\mathrm{layer}}dSD}{86{,}400\times10^{15}}
$$

第一项按其non-embedding参数计矩阵成本，第二项为无参数attention成本。我们的Levanter轴还明确计入输出词表投影与mask。因此另做一组**统一core参数＋attention、排除词表head**的敏感性检查；它是诊断轴，不替换用户主图。[原文compute约定](https://arxiv.org/html/2606.03825v1#A4)

| 曲线 | α |
|---|---:|
| Dynamic Conv baseline，保留其原图约定 | 0.054464 |
| OLMo macro，统一core＋attention | 0.069693 |
| OLMo C4-en，统一core＋attention | 0.062980 |
| Marin复现C4-en，统一core＋attention | 0.050183 |

这一步仍不是同语料、同预算的配对训练，但能排除“只是双方full一词定义不同”的简单解释。**compute口径和验证域解释了数值变化，却没有解释完剩余的训练曲线形状差异。**

![去掉高度后的baseline曲线和指数分解](vertikv_scaling_audit/08_baseline_exponent_reference.png)

图C：左图把每组首点的compute与loss都归一为1，去掉绝对高度，只看随compute增长的相对下降；右图逐项改变轴或指标。OLMo/Marin左图采用core＋attention轴；Dynamic Conv仍保留其公开计数约定，不能宣称已完全计数对齐。

还发现一个参考论文自身的计数边界：其Appendix C写untied embeddings，但按Table 7的150M结构算得core约84.935M，单个词表矩阵约77.070M；二者之和已约162.005M，与Table 8的total 162.0M一致。如果输入输出确实各有独立矩阵，实际total应再多一个词表矩阵。300M也有同类现象。**这是本次算术核对发现的文稿/计数口径疑点，不是已证明作者代码实际使用了tied embedding。** 在没有原始完整训练配置前，0.054464应作为该论文约定下的参考值，而不是框架验收常数。

进一步保持Dynamic Conv原图的baseline loss不变，按Table 7步数和Table 8舍入参数重算compute，指数约0.054743；**如果按Table 8中non-embedding数值接近core的口径，再显式补上输出词表投影，指数约变为0.058084。** 后者是条件性的计数敏感性检查，不是替作者更正已发布结果，却直接说明：同一篇参考实验也会因为计入哪些计算项而改变指数，无需更换框架或loss。

**继续追源码后的边界：** 已查看论文引用的lm-engine，并固定公开commit `a5c65ed15e67f6ab5471744d16ccc97e2d481acf`。其 `calculate_num_parameters()` 在没有缓存metadata时遍历全部 `model.parameters()` 累加元素数，这段循环没有显式排除输出head。因此，没有找到可以直接用来解释Table 8的“该框架默认少计一个head”规则。但是论文没有在已查材料中给出对应的完整训练commit/config，当前实现也不能证明历史实验究竟是否共享词表矩阵；该疑点仍未闭合，不把条件性的0.058084当作论文更正值。[固定版本的计数实现](https://github.com/open-lm-engine/lm-engine/blob/a5c65ed15e67f6ab5471744d16ccc97e2d481acf/lm_engine/training/model_wrapper/base.py#L277)

### 0.4 为什么 Marin 看起来更接近？必须先排除循环验证

当前Marin复现baseline来自历史转录JSON，其中同时保存了系数3.023、指数0.050。三个loss与这条既有曲线的差仅约：

| 尺寸 | 历史loss减去既有公式的预测 |
|---|---:|
| 130M | +0.00000335 |
| 300M | −0.00000255 |
| 520M | +0.00000008 |

差值远小于端点保存的四位小数精度。**现有转录值无法区分“来自独立原始eval”与“由历史拟合曲线取值”。** 这不证明数据有误，也不授权换成官方baseline；主图继续使用用户复现值。但不能用这些点恰好贴合0.050，再独立证明“Marin训练符合普适常数”。

所以“OLMo原始归档loss的自由拟合”与“Marin历史转录曲线的自由拟合”并不是同等强度的证据。补齐Marin原始baseline eval，是判断其指数稳定性的必要步骤，而不是讨论绝对水平。

**继续查到的原始训练证据：三个baseline确实完成过对应预算，但不能由此补出验证loss。** `official_1x_adamw_subset_v1` 的日志和三份完成标记互相吻合：

| Marin baseline | 完成更新数 | 处理tokens | 日志末尾train/loss（不是验证loss） |
|---|---:|---:|---:|
| 130M | 5,120 | 2,684,354,560 | 3.20731 |
| 300M | 11,520 | 6,039,797,760 | 3.01446 |
| 520M | 10,240 | 10,737,418,240 | 2.86606 |

三份标记均为训练executor成功返回、`model_evaluation_run=false`；日志同时提示三个训练数据组件没有可用validation源。这证明这些训练日志**不包含所需的Paloma终点评测**，不证明别处从未做过单独评测。日志中的checkpoint位于旧机器路径 `/lpai/marin/...`，当前环境没有这个目录；本地可见的OptimizerStudy官方权重也不能替代用户复现权重。

还直接检查了[历史原始PNG](downstream_crosscheck/906778B2-D516-42CD-BF2E-F99FF2D1A73C.png)：图例确实写的是“Our reconstruction”，图中标有终点差值，但没有打印三个独立loss。现有JSON与图形相容，仍不能判定它们是原始eval值还是拟合曲线取值。**本轮不替换主图baseline，也不把训练loss填进验证曲线。** 日志路径、完成标记和哈希见[训练证据审计](vertikv_scaling_audit/training_trajectory_audit.json)。

### 0.5 若仍怀疑 OLMo baseline 的训练设置，应该查哪个方向？

**如果怀疑优化问题，方向上应检查小尺度端，而不是笼统说“大OLMo训练差”；但继续检查训练轨迹后，这仍只有弱证据。** 理由很具体：OLMo的曲线比参考更陡；如果小模型loss偏高、而大模型相对优化得更充分，正会制造这种陡化。反过来，只有大模型训练更差，通常会把曲线压平，与当前偏大的α方向相反。

把误差写成相对损失惩罚ε，可清楚看到这个方向：

$$
L_{\mathrm{obs}}(C)=L_{\mathrm{ref}}(C)\,[1+\varepsilon(C)]
$$

$$
\alpha_{\mathrm{obs}}=\alpha_{\mathrm{ref}}-\frac{d\log(1+\varepsilon)}{d\log C}
$$

读法：如果优化惩罚随compute增长而减小，观测指数就会大于参考指数。这只是诊断模型，不代表已经测出了ε。

固定OLMo 700M的真实端点，并假设指数为0.054，完整compute轴上的150M预测loss约3.39993；实际为3.57064，差约**0.17071 CE**。这给出一个可检验的量级：若仅靠改善小模型优化来解释偏离，需要消除多大差距。它**不是**预言调参一定能取得0.17071改善。

训练设置对这一方向提供了线索，但没有因果证明：

| 项目 | 本地OLMo | Dynamic Conv参考 | 对指数排查的意义 |
|---|---|---|---|
| 150M / 300M更新次数 | 1,750 / 3,500 | 8,000 / 15,000 | 小尺度端的优化历程相差很大 |
| 150M / 300M nominal token预算 | 约3B / 6B | 约8B / 15B | 不能把不同训练阶段当同一个缩放前沿 |
| Backbone峰值LR | 0.0005 / 0.0004，之后随尺寸下降 | 各尺寸0.0003 | **“OLMo LR比Marin小”本身不足以解释异常**，参考论文也用小LR |
| 尺度扩展 | 12层后固定16层，主要增宽；FFN为4d | 深度与宽度一起增长；FFN约2.7d | 不是沿同一架构族路径扩大模型 |
| 完整退火终点 | cosine终点为peak的10% | cosine到0 | 不同尺度对剩余LR可能有不同敏感性 |

以上参考设置取自原文Appendix C / Table 7；预算和参数拆分另存于审计JSON。[参考训练设置](https://arxiv.org/html/2606.03825v1#A3)

原paper横轴下，OLMo相邻段指数约0.06593、0.06115、0.06358；删掉任意一点后仍为0.06185–0.06408。**它不是一个孤立坏点把0.054拉偏，也仍然很好地符合自由幂律形状。** 完整compute轴下最后一段约0.05539，但只有两个点，不能据此宣布已恢复“正确常数”。

**训练轨迹的反向检查：小模型只是没跑完，或者仍处于明显更早阶段吗？** 四个baseline history的最后step都达到各自配置的 `max_duration`，末尾token计数也与预算相符。没有发现“拿未完成小模型对比已完成大模型”的错误。将验证曲线按各自预算比例对齐，得到：

| 原训练预算进度 | OLMo macro baseline α（原paper轴） |
|---|---:|
| 25% | 0.09860 |
| 50% | 0.07000 |
| 75% | 0.06491 |
| 90% | 0.06424 |
| 100% | 0.06375 |

最后25%预算内，150/300/500/700M的macro CE分别下降约0.06814/0.05327/0.04827/0.04380，相对各自最终loss约1.91%/1.65%/1.60%/1.51%。小尺度后期改善稍多，方向与假设一致；但最后四分之一预算只让指数下降约**0.00116**，终点仍比Dynamic Conv的0.054464大约0.00928。**因此应下调“小模型没训够就是主因”的判断，不能从这几段曲线外推继续训练就会回到0.054。** 所有尺度仍下降也不是某一尺度优化失败的充分证据。

这里用了7/13/12/11个归档eval点；没有恰好落在25%、50%等位置的loss采用相邻点线性插值，不外推。CSV逐项记录左右step和权重。中间checkpoint仍沿用原完整训练的LR schedule，**不是重新为更短预算退火得到的终点，也不是compute-optimal前沿**。配置可推出最终LR为峰值的10%，但精简history没有运行时LR、梯度范数或masked-instance计数，不能验证这些运行时细节。

![OLMo验证曲线和训练阶段对指数的影响](vertikv_scaling_audit/11_olmo_training_trajectory.png)

图D：左侧只画原始归档eval点，相对各模型自己的终点去除高度；右侧才使用预算比例插值。数据和插值区间见[验证轨迹CSV](vertikv_scaling_audit/olmo_fraction_aligned_validation.csv)。该检查说明训练阶段能改变斜率，但没有识别LR、batch、架构或数据各自的因果贡献。

### 0.6 对 VertiKV 与 Dynamic Conv 效果比较的影响，以及下一步

Dynamic Conv也呈现**方法指数略小于baseline**：QKV差约0.000792，all-linear差约0.001630；因此“方法斜率略平、相对优势可能随compute缩小”并不是VertiKV独有的失败征兆。OLMo差约0.004814更明显，Marin完整轴约0.000582更小，需要解释的是**差值大小与稳定性**。不能要求所有方法共享固定α后，再用截距比决定优劣。

原图散点也支持这个区分：Dynamic Conv的QKV相对CE收益从150M约2.20%到2B约1.67%，all-linear从约3.71%到2.72%，中间点并非严格单调。它们仍有正收益和合理的等loss compute优势。上述百分比是各自同尺寸baseline比较，不是跨任务质量排名。

**本次原因排序：**

1. **已证实的数值来源：验证域的缩放速度不同、compute定义不同，以及Marin转录baseline并非独立原始端点证据。** 这些直接作用于指数或其证据强度，不是对绝对高度的解释。
2. **剩余差异尚不能排序为某一个训练原因。** 架构/预算路径确实不同；小尺度优化欠账是值得消融的方向，但新轨迹证据仅弱支持，且排除了“配置预算未跑完”这一简单版本。先针对baseline做等协议、等退火终点的验证，不把低LR直接写成根因。
3. **尚不支持：因为不是0.054就判定OLMo实现错、单凭小LR断言baseline坏、用数据耗尽或随机换数据池解释全部现象。** 第3节保留具体配置和采样证据。

建议顺序：先补齐Marin原始baseline loss，并固定共同验证文本/分域指标；再对OLMo小尺度baseline做完整短预算LR–batch–schedule sweep，同时保留一个大尺度锚点；最后用相同调参预算训练配对VertiKV，检查两条曲线的指数差是否缩小。跨tokenizer使用相同文本的byte-normalized NLL；拟合同时报告自由指数、固定参考指数的残差、留一点结果。**不以“强制调到0.054”为优化目标。**

本次没有启动这些新训练或评测。关于下游任务集合、深窄主干与跨层复用互补性的分析仍有价值，但它们不是这次baseline指数偏离的主结论。

## 1. 校正后的主比较与拟合结论

**主横截面采用用户复现的 Marin baseline，而不是官方曲线。** 重新计算三点的解析训练 FLOPs，baseline沿用复现表中的loss，VertiKV使用原始评测loss。

以下用 L 表示 loss，用 C 表示训练计算量，单位为 PFLOP-days；下标 B 专指复现 baseline，下标 KV 指 VertiKV。拟合得到两条曲线：

复现 baseline：

$$
L_{\mathrm{B}}(C)=3.045712\,C^{-0.0516196}
$$

VertiKV：

$$
L_{\mathrm{KV}}(C)=3.013520\,C^{-0.0510374}
$$

读法：投入的计算量 C 越大，预测 loss 越低；指数表示下降速度。两条公式的 C 必须使用同一单位，系数才有可比意义。

在共同插值范围内取目标 loss＝3.15，复现 baseline 与 VertiKV 的拟合计算量分别为 **0.520885、0.419846 PFLOP-days**，比例为 **1.24066×**，相当于 **19.398% 的估算计算量节省**。这不是实测训练时间加速。官方曲线仍展示为灰色参考，不作为箭头端点。

![Marin 校准曲线与等 loss 横向算力比例](vertikv_scaling_audit/03_loss_scaling_plus_candidate.png)

图 1：左侧全尺度曲线，右侧使用独立、明确截断的局部坐标轴；箭头连接紫色复现baseline与红色VertiKV在同一loss的交点。拟合计算不再额外舍入输入值；baseline来源仍是历史复现表，数据证据边界见下文。

**现有数据并不支持“OLMo 中的方法效果明显不如 Marin”的笼统判断。** OLMo 四个归档点的验证 loss 减少 0.1003、0.0801、0.0499、0.0385；Marin 相对复现 Baseline 减少 **0.0447、0.0338、0.0358**。两者 loss 的 tokenizer、验证集、平均方式不同，绝对降幅不能直接排名。按 paper 自己的四点拟合、目标 2.92，OLMo 的 compute advantage 为 **1.27972×**，与 Marin 的 **1.24066×** 同量级，但两者目标 loss 和 compute 口径不同，也不能把这两个数当成严格的优劣比较。

![OLMo paper 可追溯四点的相同风格重绘](vertikv_scaling_audit/05_olmo_paper_scaling_refit.png)

图 2：与图 1 使用同一绘图函数；这里保留 paper 的 non-embedding 6ND 与 11 域 macro CE，不把它们伪装成同一种测量。OLMo 的拟合参数如下；公式形式相同，但评测指标和计算量口径不同，两幅图只支持各自设置内的比较。

| OLMo 曲线 | 幅度系数 a | 下降指数 α（正数） |
|---|---:|---:|
| Baseline | 2.807869 | 0.0637474 |
| VertiKV | 2.775545 | 0.0589339 |

对应的通用公式：

$$
L(C)=a\,C^{-\alpha}
$$

**`−0.054` 不是必须拟合出来的常数。** 原始 scaling-law 论文区分固定 batch 的计算量指数约 0.057 与有效计算量前沿约 0.050，并注明其数据和 tokenization 依赖性。本次的 0.045–0.072 随口径变化，不能据此诊断 OLMo 框架错误。[Kaplan et al., §1.2 与 Tables 4–5](https://arxiv.org/html/2001.08361v1)

## 2. 计算公式与图的校准

### 2.1 之前的图实际在做什么

旧图的 baseline compute 点为0.04758、0.22650、0.56879，取自历史图的转录。旧算法的含义是：**把 baseline 的全部计算量，按新增门控参数的比例一起放大。**

$$
C_{\mathrm{old,KV}}=C_{\mathrm{old,B}}\left(1+\frac{\Delta P}{N_{\mathrm{core}}}\right)
$$

其中，ΔP 是新增门控参数，N 的下标 core 表示主干参数。这个公式只是按参数比例估算：如果旧 baseline 横轴已包含 attention 和输出词表计算，它会把这两项本来没有改变的成本也一起放大，不能直接当成完整 FLOPs。

保留旧横轴重新拟合，得到下表。旧图官方标注的系数约为3.024、指数约为0.051，与表中官方参考行接近；这些参数仅用于旧横轴对照，不能直接移到新横轴。

| 旧横轴上的曲线 | 幅度系数 a | 下降指数 α（正数） |
|---|---:|---:|
| 用户复现 baseline | 3.022998 | 0.0500005 |
| VertiKV | 2.991723 | 0.0494088 |
| 官方 baseline（仅参考） | 3.023150 | 0.0509243 |

转录 reproduction 的三个 loss 与它的幂律曲线几乎精确重合，RMSE 仅约 1.75×10⁻⁶；这不证明其数值有误，但它不足以替代三次独立原始评测的证据。**主比较仍按用户要求采用复现baseline**，该溯源限制单独披露，不以替换成官方baseline来改变研究问题。

### 2.2 新图：沿用 Levanter 的解析计算量定义

这一节只做三步：**数主干参数 → 算每个 token 的前向成本 → 换算整次训练成本。** 为避免同一个字母兼任两种含义，L 只表示 loss，层数单独使用带 layer 下标的 n。

| 符号 | 含义 | 本次 Marin 的取值或单位 |
|---|---|---|
| $n_{\mathrm{layer}}$ | Transformer 层数 | 32 |
| d | 隐藏层宽度 | 512 / 768 / 1,024；FFN 中间宽度为4d |
| H | attention 头数 | 8 / 12 / 16 |
| S | 序列长度 | 4,096 tokens |
| $n_{\mathrm{vocab}}$ | 词表大小 | 128,256 |
| D | 实际处理过的训练 token 总数 | tokens；不等同于去重或未屏蔽的 targets |
| $N_{\mathrm{core}}$ | 主干投影与 FFN 的参数量 | 不含词表矩阵 |
| ΔP | VertiKV 新增门控参数量 | parameters |
| $F_{\mathrm{fwd}}$ | 单个 token 的前向计算量 | FLOPs/token |
| C | 整次训练的计算量 | PFLOP-days |

**第一步：计算主干参数。** 当前 MHA/SwiGLU 配置下：

$$
N_{\mathrm{core}}=16\,n_{\mathrm{layer}}\,d^2
$$

**第二步：计算每个 token 的前向成本。** 固定版本 Levanter 的 `lm_flops_per_token()` 分为三项：

$$
F_{\mathrm{fwd}}=2N_{\mathrm{core}}+n_{\mathrm{layer}}(4Sd+3SH)+2d\,n_{\mathrm{vocab}}
$$

| 公式中的项 | 对应的计算 |
|---|---|
| $2N_{\mathrm{core}}$ | 主干投影与 FFN |
| $n_{\mathrm{layer}}(4Sd+3SH)$ | attention 矩阵运算与 mask，按完整 attention map 计数 |
| $2d\,n_{\mathrm{vocab}}$ | 输出词表投影，即 LM head |

**第三步：换算整次训练成本。** `train_lm.py` 用前向成本的3倍估算前向加反向；再乘训练 token 总数。分母把 FLOPs 换成 PFLOP-days：1天为86,400秒，1 PFLOP/s 为每秒10¹⁵次浮点运算。

复现 baseline 的成本：

$$
C_{\mathrm{B}}=\frac{3F_{\mathrm{fwd}}D}{86{,}400\times10^{15}}
$$

VertiKV 的成本＝baseline 成本＋新增门控成本：

$$
C_{\mathrm{KV}}=C_{\mathrm{B}}+\frac{6\Delta P\,D}{86{,}400\times10^{15}}
$$

这种写法与原来的合并公式完全等价，但明确区分了**不变的主干成本**和**新增的门控成本**。

**这是解析 FLOPs 估算，不是 profiler。** 它没有逐项计入门控 sigmoid、状态更新、RMSNorm、实际 causal kernel 对三角区域的节省、activation rematerialization 或通信。`6ΔP` 将新增参数近似视为矩阵工作，bias/scalar 成本也只是 proxy。这里只声称口径可复算且 baseline/VertiKV 一致，不声称精确硬件 FLOPs。

| 尺寸 | 实际 tokens | 旧 baseline C | 新 baseline C | 新 VertiKV C | 门控引入的解析 C 增量 |
|---|---:|---:|---:|---:|---:|
| 130M | 2,684,354,560 | 0.047580 | 0.06257443 | 0.06267237 | +0.1565% |
| 300M | 6,039,797,760 | 0.226500 | 0.25340994 | 0.25390539 | +0.1955% |
| 520M | 10,737,418,240 | 0.568790 | 0.70075541 | 0.70232074 | +0.2234% |

表中所有 C 的单位均为 PFLOP-days。修改计算量后，必须同步重拟合 baseline；不能把旧图系数直接画到新的 C 轴上。新增参数占 core 参数仍约0.391%，但包含 attention/head 的计算量分母更大，因此这里的计算量增幅更小。

### 2.3 拟合、反解与横向箭头

箭头回答的是：**达到同一个 loss，baseline 和 VertiKV 各需要多少计算量？** 它不比较同尺寸两个训练点的横坐标。计算过程分四步。

**① 拟合曲线。** 严格沿用 paper Appendix C 的 log–log 最小二乘：

$$
\log L=\log a-\alpha\log C
$$

这里 a 是幅度系数，α 是正的下降指数；log 表示自然对数。对两组数据分别拟合，就得到第1节的两条曲线。

**② 固定目标 loss，反解计算量。** 星号表示选定的目标：

$$
C(L_*)=\left(\frac{a}{L_*}\right)^{1/\alpha}
$$

这等价于脚本中的对数反解，但更容易直接看出各符号的关系。分别代入两条曲线的 a、α，就得到两个箭头端点。

**③ 计算 baseline 需要多少倍 compute。**

$$
R(L_*)=\frac{C_{\mathrm{B}}(L_*)}{C_{\mathrm{KV}}(L_*)}
$$

R 大于1，表示 VertiKV 达到目标 loss 所需的 compute 更少。

**④ 计算相对 baseline 节省的百分比。**

$$
\mathrm{Saving}(L_*)=\left(1-\frac{1}{R(L_*)}\right)\times100\%
$$

**主图的实际算例：目标 loss 为3.15。** 以下使用展示精度的端点，完整精度保留在审计JSON中。

$$
R(3.15)\approx\frac{0.520885}{0.419846}\approx1.24066
$$

$$
\mathrm{Saving}(3.15)\approx\left(1-\frac{1}{1.24066}\right)\times100\%\approx19.398\%
$$

这里的B明确指复现baseline。因此 **1.241×** 意味着复现baseline要用约24.1%更多compute，或VertiKV少用约 **19.4%**；二者分母不同，不能写成“节省24.1%”。图右面板明确注明局部放大、坐标轴截断，箭头端点均处于两组观测compute范围内。

| 目标 Paloma loss | 复现 baseline C / VertiKV C | VertiKV 节省比例 |
|---|---:|---:|
| 3.40 | 1.2618× | 20.75% |
| 3.30 | 1.2535× | 20.22% |
| 3.20 | 1.2450× | 19.68% |
| **3.15（主图）** | **1.2407×** | **19.40%** |
| 3.12 | 1.2380× | 19.23% |

选择3.15是为了接近大模型端、且保证两边都在插值范围；不是沿用不适合Marin loss范围的paper 2.92。所有主目标敏感性结果以复现baseline计算，保存在 `audit.json`。官方参考对应的1.25919×另存于 `vs_official_315`，不作为主结论。

### 2.4 横轴本身会改变指数

| 实验与 C 定义 | Baseline α | VertiKV α |
|---|---:|---:|
| Marin复现baseline，旧图横轴 | 0.050000 | 0.049409 |
| Marin复现baseline，统一 core 6ND | 0.044964 | 0.044465 |
| Marin复现baseline，含 attention/head 的解析 FLOPs | **0.051620** | **0.051037** |
| OLMo，paper 的 non-embedding 6ND | 0.063747 | 0.058934 |
| OLMo，统一 core 6ND | 0.064849 | 0.059956 |
| OLMo，同类完整 attention/head 解析 FLOPs | 0.071994 | 0.066532 |

这里 loss 完全没变，变化来自横轴。小模型的 attention/LM-head 占比与大模型不同，横轴变换不是统一乘一个常数，会改变斜率。统一的单位变换只改变幅度系数 a，不改变下降指数 α；因此幅度系数3.024、2.808也不能作为跨任务质量排名。

OLMo 的 paper 6ND 对 tied embedding 模型扣除唯一词表矩阵，对 untied 500M 却保留输出 head，因此 head 计算的排除规则随尺度改变。就参数统计定义而言，这是其所声明的 non-embedding 计数；就计算 FLOPs 而言，tied head 仍然要执行矩阵乘，不能因权重共享而免费。本报告另算 uniform-core 与 full 两种敏感性结果，显示这会扰动指数，但**不能单独解释全部 OLMo/Marin 差异**。

Marin三点仅有一个残差自由度。删去任意一点后，复现baseline的α在 **0.04526–0.05578**，VertiKV在 **0.04639–0.05408**。这不是统计置信区间，只是点选择敏感性。另一个独立参考检查是：官方曲线对不参与拟合的官方1.2B点预测loss 2.8730，而归档值为2.9054，误差−0.0324；它不是复现baseline的holdout结果。不能据三点高R²宣称已经得到稳定的外推定律。

## 3. 模型、训练与评测设置究竟差在哪里

### 3.1 同样的尺寸名不代表同样的容量

| 设置 | Paper OLMo | Marin |
|---|---|---|
| 尺寸名口径 | 约含 embedding 的总参数 | 核心投影/FFN 参数标签 |
| 层数 | 150M：12；300M/500M/700M：16 | 三个尺寸均 32 |
| 宽度 | 768 / 1,024 / 1,280 / 1,536 | 512 / 768 / 1,024 |
| FFN 实际中间宽度 | 4d；OLMo `mlp_ratio=8` 经 SwiGLU 分支解释 | 4d |
| Q/K/V heads | 12 / 16 / 16 / 24；500M 每头 80 维 | 8 / 12 / 16，每头 64 维 |
| Vocabulary / tokenizer | GPT-NeoX/OLMo Dolma v1.5；embedding 50,304 | Llama 3.1；128,256 |
| Embedding tying | 150/300/700 tied；500 untied | 全部 untied |
| 数据 | 固定抽样的约 14.2B-token Dolma17 池 | DCLM + StarCoderData + ProofPile 2 |
| 验证指标 | 11 域 CE 等权 macro | Paloma C4-en 单域 CE |
| 验证量 | 配置为 `eval_subset_num_batches=50`，各域 | 全量固定 C4-en cache（236 个 4096-token 序列） |

按配置计数，Marin baseline 的总参数约为 **265.585M / 499.041M / 799.606M**；paper baseline 为 **151.899M / 319.981M / 548.251M / 681.297M**。新增 gate 为独立小增量，不能把这两套标签强行一一匹配。

**针对“方法收益”的结构假设：深度与宽度的互补性。** VertiKV沿层深提供显式K/V通道，32层可能给它更多复用机会；较宽的12–16层baseline可能较少需要此通道。但这既未被深宽交叉实验确证，**也不能直接解释为何未加VertiKV的baseline指数偏离参考值**。后一个问题按第0节优先核查baseline的域指标、预算和优化路径。

归档代码的方程基本一致，均使用独立 write/read gate、learned retention 和非仿射 RMSNorm。细节仍有差异：Marin state norm ε＝1e−5，OLMo snapshot 沿配置 ε＝1e−6；normal 初始化的采样/截断实现也不同。没有数值对齐测试支持“逐位相同”，也没有证据证明这些数值细节主导了收益差异。

**状态更新式怎么读？** 以 V 通道为例，省略 token/head 索引：

$$
s_l=(1-w_l\rho_l)s_{l-1}+w_l v_l
$$

| 符号或项 | 含义 |
|---|---|
| $s_{l-1}$ / $s_l$ | 进入本层前 / 更新后的记忆状态 |
| $v_l$ | 当前层新产生的 V |
| $w_l$ | 本层的写入门 |
| $\rho_l$ | 学习到的保留调节参数，代码中对应经过 sigmoid 的 `alpha_v`；与 scaling 指数 α 无关 |
| $(1-w_l\rho_l)s_{l-1}$ | 保留下来的旧记忆 |
| $w_l v_l$ | 本层写入的新信息 |

一句话：**新记忆＝保留下来的旧记忆＋本层写入的信息。** 这里把代码中的 retention alpha 改记为ρ，只为避免与 scaling 指数重名，没有修改模型方程。

### 3.2 OLMo baseline 最应该先检查的是训练配方

| 项目 | OLMo 150/300/500/700M | Marin 130/300/520M |
|---|---|---|
| Backbone 峰值 LR | 5e−4 / 4e−4 / 3.5e−4 / 3e−4 | 8e−3 / 8e−3 / 4e−3 |
| Gate LR multiplier | 配方 10×；可见 optimizer 代码按参数名分组 | 1×，完整参数树统一 AdamW |
| Retention LR | OLMo group 关键字不含 `ema_logit`，随 base group | 1× base |
| Adam β₂ | 0.95 | 0.98 |
| ε | 1e−8 | 按规模固定官方合同（130M 1e−20，其余 1e−10） |
| Weight decay | 0.1 | 0.1 / 0.1 / 0.2 |
| Cosine 最终 LR / peak | 0.1 | 0 |
| Warmup 占预算 | 约 10% | 39.1% / 17.4% / 9.8% |
| 每次更新 tokens | 416×4096＝1,703,936 | 524,288 / 524,288 / 1,048,576 |
| 更新步数 | 1,750 / 3,500 / 5,860 / 8,166 | 5,120 / 11,520 / 10,240 |

两个框架的“都是 AdamW”远不足以保证优化条件一致。固定 token 数下，大 batch 减少了参数更新次数；LR、warmup、weight decay 和 β₂ 的效果又依赖更新次数与 token 时钟。归档 OLMo 的 scheduler 明确用每个 group 的 `initial_lr` 更新学习率，没有看到把 gate 的 10× LR 每步误重置成 base LR 的代码问题。但小尺寸 Gate-F 的独立 config/history 不在当前归档中，不能由其他变体或 throughput snapshot 证明其所有实际训练细节。

**官方小模型配方确实提供了“当前 OLMo LR 可能偏保守”的证据。** Ai2 DataDecide 发布的 150M/300M LR 为 0.0042/0.0033，大约是本地 0.0005/0.0004 的 8 倍。不过该设置训练到 100 tokens/名义参数，使用不同 sequence length 与配置，不能照抄后便称公平。[官方模型卡](https://huggingface.co/allenai/DataDecide-dolma1_7-150M)

更接近本地上下文长度的当前 OLMo-ladder 源码，在序列长4,096时采用下面的峰值学习率规则。N 在这里使用尺寸标签对应的参数数量，108M 表示108,000,000：

$$
\eta_{\mathrm{peak}}=\frac{0.0047}{4}\left(\frac{N}{108\times10^6}\right)^{-1/3}
$$

代入150/300/500/700M，约为 **0.001053 / 0.000836 / 0.000705 / 0.000630**，仍是本地约2.1/2.1/2.0/2.1倍。这是合理的 sweep 起点，不是本地数据上的最优性证明。[官方 ladder 源码](https://github.com/allenai/OLMo-ladder/blob/main/src/ladder/ladder.py)

低 backbone LR 加 10× gate LR 可能让 gate 补偿 backbone 优化不足，从而夸大小尺寸相对收益；而小模型的更新预算更短，也可能使收益更集中于小尺度。这些是待检验的优化假设，不是已识别的首要根因；第0.5节的新增验证轨迹只提供弱支持。官方LR量级只能用于选取sweep范围。

### 3.3 官方原始 sweep 证明 baseline 对设置敏感，但不能跨框架移植结论

Marin 固定代码版本的 520M 官方结果表中：

| 官方 520M 对照项 | Paloma loss |
|---|---:|
| Baseline | 3.109556 |
| Weight decay 0.1（baseline 为 0.2） | 3.134851 |
| Warmup 500（baseline 为 1000） | 3.164884 |
| Batch 512（baseline 为 256） | 3.169343 |
| Batch 1024 | 3.301568 |
| LR 0.008（baseline 为 0.004） | 7.836711 |

这是同一代码库提供的单变量敏感性证据，显示随意提高 LR 或套用另一个尺寸的 batch 可以显著损害 baseline；它不支持将 Marin 的 LR 直接用于 OLMo。相应研究也强调相同调参预算及完整训练终点，避免用未退火的中间 checkpoint 比较。[官方研究](https://arxiv.org/abs/2509.02046)；[固定版本原始 520M 结果](https://github.com/marin-community/marin/blob/97cfef3590679c41908f5b9432d853b0228aac8c/experiments/optimizer_sweep/Analysis/Results/adamw/520m/1/result.json)

本图的 official 取固定的 `result.Baseline`，不是从表中事后挑选更低的 `min_loss`。300M raw Baseline＝3.2635057，旧图经转录反推为 3.2640；520M raw Baseline＝3.1095562，旧图反推为 3.1100。此次已消除这部分转录误差。

### 3.4 评测域、tokenizer 和预算比框架名字更重要

OLMo 的训练池与 Marin 混合数据的组成、过滤和样本顺序均不相同；不同 tokenizer 的 nats/token 无法直接比较。即使都叫 C4-en，OLMo 的切片与 Marin 的固定 Paloma cache 也不是同一组 token。跨框架公平 LM 比较应先固定原始文本，并报告 bits/byte 或 byte-normalized NLL；仅统一 benchmark 名称仍不够。

**主比较与官方参考的证据边界不同，不能混写。** 当前主横截面是本地复现baseline与本地VertiKV，约1.241×；可见本地训练入口支持同数据构造/seed，但baseline loss目前来自历史转录表，尚需找到或重评对应checkpoint，才有未舍入的原始端点及更强的实际数据流配对证据。灰色official曲线则来自上游发布结果：本地配方明确写着 `official pinned subset adaptation; not full-pool bitwise data order`，本地训练使用子集、从随机初始化开始，不能声称与上游逐token、初始化和硬件轨迹匹配。仅针对这条灰色参考曲线计算的1.259×保存在附加字段中，**既不是主箭头，也不能全部归因于VertiKV**。

OLMo 700M 最终 C4-en 为 baseline 3.175、VertiKV 3.140（下降 0.035），11 域 macro 为 2.907818、2.869273（下降 0.038545）。这一检查说明“平均域选择”会改变数值，但不能从一个尺度推出 C4-en 能消除全部差异。

官方 DataDecide 发布了多数据配方、多个尺寸和 seed 的公开评测记录，可用来设计数据/架构对照。其主要训练预算是 100 tokens/参数，官方评测为 OLMES，故不能把公开最终 checkpoint 分数直接当成本地 20 tokens/名义参数、paper-family 协议的 baseline。[公开评测表](https://huggingface.co/datasets/allenai/DataDecide-eval-results)

本地四个 OLMo baseline 的可见训练 CE 均有限，最终 eval step 均与配置终点一致，没有显示“整体训练崩溃”。最后两个 200-log 窗口的平均 CE 分别为 3.4516→3.4262、3.0992→3.0901、2.8966→2.8957、2.7925→2.7986：大尺寸出现平台/波动，但这些窗口没有多 seed 方差，不能诊断已收敛、欠训练或实现缺陷。

### 3.5 专项复核：数据采样是不是一致，还是随机的？

**“随机打乱”和“不可复现”不是一回事。** 两个实现都使用带固定 seed 的伪随机过程。同配置可以有确定的数据顺序；但同 seed 不足以保证跨数据池、跨 tokenizer、跨采样器的样本一致。

| 比较对象 | 固定子集与来源 | 训练时顺序 | 当前结论 |
|---|---|---|---|
| Marin 本地 baseline 入口 vs 本地 VertiKV 入口 | 相同三源缓存与权重 | 都设 `shuffle=True`，未覆盖 trainer seed，代码默认 0；data_seed 默认 None | **配置级对齐**；同缓存字节/顺序、同代码、同起点才对应同一数据流。历史图的 reproduction 分数没有原始 batch 指纹支持 |
| Marin 官方已发布 Baseline vs 本地 VertiKV | 官方完整池 vs 本地锁定子集 | 相同 seed 也不能使不同长度的 permutation 相同 | **不是已证实的逐样本配对**，不能说采样完全一致 |
| OLMo 700M baseline vs Gate-F | 有序 242 个路径完全相同 | model/data seed 都为6198；数据 RNG 独立于模型初始化 | **配置级配对证据较强**；仍缺实际 batch token 指纹，Gate-F tokens 又有微小超出 |
| OLMo 150/300/500M baseline vs Gate-F | baseline 数据清单可核对；Gate-F 独立配置缺档 | 不能由别的 gate 变体推定缺档 Gate-F 的实际运行 | **保留未知**，不能宣布全部历史运行逐 batch 相同 |

**Marin 的两层采样。** 第一层是原始文件子集：选择 seed 为字符串 `marin-official-1p2b-subset-v1`，按 SHA-256 排序锁定 DCLM 256、StarCoderData 12、ProofPile 2 共8个文件。特别是 DCLM 的候选域限于锁定时已下载完整的官方文件，并非对全库所有文档等概率抽样；StarCoderData/ProofPile 的少量整 shard 也可能改变内部语言/子域比例。hash 固定只保证可复现，不保证对完整官方数据池无偏。

第二层是训练序列 shuffle/mix：当前 Levanter 先从 trainer seed 分出独立 data key，再分出 mix/shuffle key；各组件独立 permutation 后混合。本次安装版本在未指定 permutation_type 时使用 **linear permutation**，520M 实际日志也出现相应提示。权重 `3.8:0.25:0.055` 通过2048序列的稳定混合块实现，按当前代码取整后的组成是 **1897 DCLM、124 StarCoderData、27 ProofPile**，不是每一条都做独立、有放回的随机抽签。完整块比例约为92.627% /6.055% /1.318%，取整误差小且对相同配置共同存在。不能由“linear”一词直接断言算法有 bug。[Levanter 设计说明](https://levanter.readthedocs.io/en/latest/design/Data-Loader-Design/)

缓存核验记录可用 token 数约为 DCLM **33.353B**、StarCoderData **2.844B**、ProofPile **0.956B**。520M 的计划消费占各缓存约 **29.82%、22.86%、14.81%**，三个规模都不足以耗尽任何组件；所以虽然 sampler 支持耗尽后 restart，**现有预算不支持“520M 因反复刷完小数据池而变差”的解释**。这不排除原文重复、子域偏置或过滤差异。另一个需保持透明的配方差异是 ProofPile 缓存记录 `allow_test_in_train=true`，所选 shard 包含其自身 test/validation 路径；它不是证明 Paloma 或下游题目泄漏的证据，但不能声称严格只用了上游 train split。

**OLMo 的两层采样。** 首先按17个源的原始 token 占比分配固定 **14,200,000,512 tokens**，通过 seed6198 的 hash 选择242段不重叠、4096-token 对齐的连续窗口。源配额相对目标的最大误差仅 **0.143 ppm**，所以没有发现“配源比例被明显配错”。但一个大源最多16段连续窗口，不等于从整个源随机抽取同样多的独立文档：仍可能存在窗口聚类、覆盖不足和子域质量偏置。

训练时本地 `IterableDataset._build_global_indices()` 使用 `PCG64(seed+epoch)` 对所有序列做全局 permutation，每个 epoch 内不放回，再分配给 rank/worker。数据 RNG 是新建的 NumPy Generator，所以新增 gate 多消耗模型初始化随机数，不会自动改变数据顺序。本次检查 **58 份归档 YAML**（含不同设备副本和部分 resume 配置）：它们的有序242路径均与清单一致，data seed 均6198。这里不包含缺档的小尺度 Gate-F。

用**归档采样函数本身**重建索引（未加载训练 token），四个 baseline 分别消费固定池的 **21.00%、42.00%、70.32%、97.99%**；前缀17域比例相对全池的最大偏差只有 **0.0831、0.0413、0.0186、0.0052 个百分点**。因此“大模型抽到完全不同的域比例”在这个配置级重建里没有得到支持；也不能据此排除域内文本质量差异。前缀可视为同一 shuffle 的不同长度，而非每个尺度重新抽一个独立14.2B池。证据与可复算指纹见 [sampling_audit.json](vertikv_scaling_audit/sampling_audit.json)。这些是重建结果，不是历史训练实际已消费 batch 的指纹。

**Resume 与有效 tokens。** Levanter 使用 `iter_from_step(state.step)` 接续确定数据流；OLMo 的 `restore_dataloader=True` 恢复 epoch 和已见 example 偏移，检查到的 resume 配置未显式要求重置。没有看到“每次恢复都从头抽”的设置错误，但缺 checkpoint 内完整数据游标，不能作历史轨迹的全量证明。OLMo 还启用了重复片段 `instance_filter`：被屏蔽的整条样本仍参加计算和吞吐 token 计数，但不贡献有效 CE target；归档精简 history 不含 masked-instance 列，所以以下 D 是**处理过的 tokens**，不是去重后的 unique tokens 或有效训练 targets。这是跨框架 tokens 口径需额外审计的因素，尚不能量化其影响。

### 3.6 每个尺度到底训练了多少 tokens / parameter？

**每参数 token 数＝训练处理过的 token 总数÷选定口径的参数量。**

$$
\mathrm{TokensPerParameter}=\frac{D}{N}
$$

这里最重要的不是除法，而是分母 N 的定义：total 包括词表矩阵；non-embedding 只扣输入 embedding；core 只含主干投影/FFN。三者不可混用。

下表先列 baseline；VertiKV 的新增参数和实际 D 见 [完整预算 CSV](vertikv_scaling_audit/token_parameter_budgets.csv)。B 表示十亿，M 表示百万；最后三列的单位都是 tokens/parameter。

| 实验/尺寸 | 训练 tokens（B） | 总参数（M） | core 参数（M） | 每总参数 tokens | 每非 embedding 参数 tokens | 每 core 参数 tokens |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 150M | 2.981888 | 151.899 | 113.246 | 19.631 | 26.327 | 26.331 |
| OLMo 300M | 5.963776 | 319.981 | 268.435 | 18.638 | 22.214 | 22.217 |
| OLMo 500M | 9.985065 | 548.251 | 419.430 | 18.213 | 20.636 | 23.806 |
| OLMo 700M | 13.914341 | 681.297 | 603.980 | 20.423 | 23.036 | 23.038 |
| Marin 130M | 2.684355 | 265.585 | 134.218 | 10.107 | 13.427 | **20.000** |
| Marin 300M | 6.039798 | 499.041 | 301.990 | 12.103 | 15.079 | **20.000** |
| Marin 520M | 10.737418 | 799.606 | 536.871 | 13.428 | 16.067 | **20.000** |

例如 Marin 300M：6.039798B tokens ÷ 301.989888M core 参数＝20 tokens/core 参数；若改用499.041024M总参数作分母，则约为12.103 tokens/总参数。上表显示值经过舍入，完整计算使用CSV中的整数。

OLMo 的 token 总数近似按尺寸标签×20设定，再取完整更新步；不是所有尺度都严格维持每 core 参数20 tokens。Marin 则严格按 core×20，本地 tokenizer 的大词表带来额外参数，所以每总参数的 token 数显著低于20。**不能据这个表说 Marin 必然欠训练、或 OLMo 必然更公平：应先选定同一个参数定义与 tokenizer，再比较预算。** 相反，它说明两套实验采用了不同的参数量—训练量配比，拟合指数不同并不奇怪。

同规模 VertiKV 与 baseline 通常维持同 D，增加的 gate 参数意味着 D/实际参数略降；只有OLMo 700M Gate-F的记录 D＝13.927449B，而baseline＝13.914341B。这个差额保留在 FLOPs 计算中，不能从不同 token total 推断已证明重采样或重复训练。

![Token 每参数预算与数据域前缀偏差](vertikv_scaling_audit/07_sampling_budget_diagnostics.png)

图 4：同一绘图入口生成。左图揭示参数定义造成的预算差异；右图是 seed6198 的配置级索引重建诊断，不是模型训练结果。

### 3.7 对照官方复现经验，再检查原因优先级

- **Marin 官方明确区分“来源目录”和“某次训练的数据流”。** 复现需要该 run 的 commit、实际 mixture 与处理配置，仅知道同一个数据源名字不够。这与本地 full-pool/subset 差别一致。[Marin 复现说明](https://marin.readthedocs.io/en/latest/reproducibility/pretraining-source-pool/)
- **OLMo 官方把数据顺序视作要控制的变量。** 官方 OLMo2 stage2 发布了不同 data-order seeds 的训练/配置，并对部分尺度做模型平均；这说明顺序需要记录，不证明它足以解释本地 CE 的0.04–0.10差距。[官方复现入口与 seeds](https://github.com/allenai/OLMo)
- **DataDecide 更接近本题的实证基准。** 它固定 model ladder、改变数据配方并引入多 seed，以区分初始化/顺序方差和数据分布效应；1B做三个完整训练，其它尺度额外seed只做到25%预算。不能把它误读成所有尺度三次完整训练，也不能把100 tokens/参数的结果直接当本地20-token预算的标答。[DataDecide §2.1](https://arxiv.org/html/2504.11393v2)
- **Marin optimizer 复现实验把调参公平性和完整退火终点放在核心。** 当前应做完整短预算 sweep，而不是只把 LR 提高后取早期 checkpoint。原文也报告不同预算下赢家会变化；“收益随规模收缩”不自动意味着实现错误。[官方实验记录 #1290](https://github.com/marin-community/marin/issues/1290)

本次以第0.6节为执行优先级：**先分析baseline指数，再分析加入VertiKV后的指数差。** 官方配方提供LR sweep起点，但Dynamic Conv也用较小LR，不能凭跨框架LR倍数直接诊断。OLMo 300/500/700M本来都16层，深度本身也不能解释其内部收益下降；真正的结构假设涉及增宽后baseline与通道的互补性，仍需配对实验。

还有一个应与本题隔离的历史问题：[8月25日 V100 漂移诊断](../V100_BASELINE_LOSS_DRIFT_DIAGNOSIS_20260825.md)记录过将BF16改为无loss-scaling的FP16后，小梯度下溢、loss上升的问题，并通过恢复BF16前缀测试验证了改善。本次Marin三条完成训练合同均是BF16；可核查的OLMo配置也是 `amp_bf16`。**不能把已经修正的早期V100 FP16问题搬来解释当前OLMo的scaling趋势。** 这也提示维护旧脚本时必须保留失败/修正记录，而不是把失败日志当垃圾清理。

## 4. 为什么会出现“规模越大，收益越小”

| 尺寸 | OLMo baseline CE | OLMo VertiKV CE | CE 减少 | 相对减少 |
|---|---:|---:|---:|---:|
| 150M | 3.570636 | 3.470364 | 0.100273 | 2.808% |
| 300M | 3.222455 | 3.142364 | 0.080091 | 2.485% |
| 500M | 3.012000 | 2.962091 | 0.049909 | 1.657% |
| 700M | 2.907818 | 2.869273 | 0.038545 | 1.326% |

Marin相对复现Baseline的CE相对减少约为 **1.270%、1.037%、1.152%**，其中300M到520M回升，**不是单调缩小**；OLMo的四点下降趋势更明确。下游average是另一种指标，并非单调函数：Shared-10的+1.77/+1.93/+1.32 pp也不显示收益随尺寸单调增加。

![两边的相对收益与不同 compute 定义下的指数](vertikv_scaling_audit/06_marin_olmo_diagnostics.png)

图3：左图仅展示各自协议内的相对CE减少趋势，Marin分母为复现baseline，横轴为不同口径的尺寸标签；不表示同容量、同任务的直接对战。右图的Marin baseline也采用复现曲线，展示固定loss数据、只改变compute公式后指数如何变化。

数学上，如果 baseline 曲线下降得更快，即其下降指数大于 VertiKV，那么在**相同 compute** 下，两者 loss 的比值为：

$$
\frac{L_{\mathrm{B}}(C)}{L_{\mathrm{KV}}(C)}=\frac{a_{\mathrm{B}}}{a_{\mathrm{KV}}}\,C^{-(\alpha_{\mathrm{B}}-\alpha_{\mathrm{KV}})}
$$

注意：这里比较的是**相同 compute 下的 loss 比**；第2.3节的箭头比较的是**相同 loss 下的 compute 比**，两者不是同一个比值。只要两条曲线尚未交叉，baseline 下降更快就意味着它在追近 VertiKV。

该拟合比值随C增大下降。OLMo的指数差约0.004814；Marin复现baseline校准后仅约 **0.000582**，对应更接近平行的曲线；不能据拟合宣称其三个实测收益单调缩小。这是趋势的数学描述，**不是原因定位**。原因排序、反证和最小验证方案见第0节，后续不将配置差异逐项等同于因果。

**为什么指数不必固定为0.054？** 如果 loss 有一个不可继续降低的底值 E，可以写成：

$$
L(C)=E+A\,C^{-\beta}
$$

E 是不可约 loss，A 是幅度系数，β 是可降低部分的下降指数。此时我们在 log–log 图上看到的局部下降速度为：

$$
\alpha_{\mathrm{eff}}=-\frac{d\log L}{d\log C}=\beta\,\frac{L-E}{L}
$$

读法：loss 越接近底值 E，仍可降低的部分占比越小，观测到的曲线就越平。因此，局部拟合指数不等于一个普适常数。

Chinchilla 进一步把模型参数量 N 与训练 token 总数 D 分开：

$$
L(N,D)=E+\frac{A_N}{N^{\alpha_N}}+\frac{A_D}{D^{\beta_D}}
$$

三项分别表示不可约部分、有限模型容量带来的部分、有限训练数据带来的部分。这里的参数/数据指数与本报告直接拟合 compute 得到的 α **不是同一个量**。三四个点不够稳定估计底值与这些指数，不应为得到“标准−0.054”而固定 E 或挑选目标。[Chinchilla，§3.3、Appendices B/D/E](https://arxiv.org/html/2203.15556v1)

### 4.1 paper 中还有需要单独校对的记录问题

1. 当前 Overleaf Appendix C 描述五点（含 200M）拟合；补充包明确未保存 200M 的运行证据。四个可复算点给出 1.27972×，不是强行补一个 200M 点去逼近 1.30×。
2. 归档脚本和 `scaling_fits_6nd.csv` 的 gate_a / gate_c 显示名，与 `scaling_points_6nd.csv` 的参数维度及 paper 的 Dyn-Head / Static-Head 对应关系有交换迹象。gate_a 新增 442,944 个参数，符合动态 head，而 gate_c 仅 576 个，符合静态 head；当前 plot 脚本反着命名。它不影响 gate_f/VertiKV 的拟合，但会影响消融解释。
3. 150/300/500M 缺少独立 Gate-F config/history，本次 VertiKV 使用 canonical scaling 表的对应行；只有 700M 可进一步核对独立 Gate-F 历史。不能把 canonical 表行当作完整原始训练轨迹。
4. 700M VertiKV 记录 tokens 比 baseline 多 13,107,200（约 0.0942%）。本次计算保留实际 tokens；仅凭这个微小差别无法解释整个下降趋势。
5. 本地 OLMo 配置 `eos_token_id=0`，公开 DataDecide 配置为 50279。代码中 EOS 用于生成与可选 document-length 构建；若标准 packed CE 不启用相应分支，这未必影响预训练 loss。需要核对实际 tokenizer ID 与数据路径，不能直接把它宣判为已证实的 baseline bug。

这些问题应在 paper 发布前处理；本次没有改写 Overleaf 原论文或原始实验数据。

## 5. 当前判断与最小因果验证方案

| 判断 | 证据强度 | 当前能说到哪里 |
|---|---|---|
| 旧横轴不等于已校准 full FLOPs | 已证实 | 已重建并提供 legacy/core/full 敏感性分析 |
| OLMo 与 Marin 架构、计数、loss 不同 | 已证实 | 不能以图的绝对高度判断框架好坏 |
| Marin official 与本地 VertiKV 的训练数据顺序未严格配对 | 已证实存在证据缺口 | 灰色曲线仅为参考，不用于主横截面 |
| Marin复现baseline原始loss端点尚未完整溯源 | 已证实存在证据缺口 | 主图采用用户指定的复现值；必须披露其历史转录来源 |
| OLMo收益收缩、Marin复现基线下收益较平稳且非单调 | 当前观测支持 | 需要解释趋势形状，不应改写为OLMo失效 |
| 本地 OLMo baseline LR 没充分调优 | 尚待消融，轨迹仅弱支持 | 预算已完成，后期仍改善不等于LR有误；缺少本地同预算 sweep |
| 32 层带来更稳定的 VertiKV 收益 | 机制上合理的假设 | 必须固定数据与参数做深宽对照 |
| OLMo 软件天然导致 baseline 差 | 不支持 | 框架名不是可分离的因果变量 |

执行顺序以第0.6节为准，baseline指数是本次主问题。下面是对应实验的技术条件；每次配对均使用相同总token、完整匹配的退火horizon、相同验证文本，并对baseline/VertiKV分配相同调参预算：

1. **先做不训练的对齐。** 固定权重与输入，检查 tokenizer/EOS、SwiGLU 维度、tying、RoPE、RMSNorm ε、forward loss 和单步梯度。修正文稿 gate_a/gate_c 标签；补齐 Gate-F 原始证据；查找并用同一 Paloma cache 重评本地同数据 baseline，区分官方参考与真正的配对基线。
2. **小尺度baseline配方sweep与大尺度锚点。** 在固定结构和本地OLMo数据上，300M可比较原LR 0.0004、0.0008、0.0016，batch 416与128序列；150M做对应完整短预算检查。网格以本地值和官方ladder量级为锚点，不是已知最优。保持完整退火终点，保留大尺度对照，检查是否确实是小尺度受益更多、使baseline斜率变平；不以贴合0.054选配方。
3. **优化配方与VertiKV配对。** 对每个选中backbone配方，比较gate multiplier＝1与10；保留retention的LR分组记录。若baseline调优后收益显著收缩，优化补偿假设得到支持；若仍稳定，不能把收益归因于弱baseline。增益扩大则说明原配方也可能限制方法自身，需要同时看两条loss及其指数。
4. **方法机制与深宽交叉。** 在baseline检查之后，再对checkpoint禁用read、去掉历史状态，记录loss变化与有效跨度，并做等core参数的16层宽/32层窄模型配对。该步骤检验方法与主干的互补性，不替代baseline指数诊断。
5. **预算和统计。** 扩展至少两个更大尺寸或增加 D/N 档位，并做多 seed；拟合报告目标敏感性与 held-out 点误差。跨 tokenizer 比较用相同文本的 byte-normalized NLL，跨架构报告 core、total 与 analytical-full 三套参数/compute 定义。

本次结论针对**斜率**：Dynamic Conv的参考指数与原图计算已核实；OLMo的偏大指数有明确的域聚合和compute口径影响，但仍有剩余差异。若要归因训练配置，应该检验小尺度端是否有更大的优化欠账；Marin接近参考值则必须用原始baseline端点确认，不能用转录拟合点循环验证。当前没有证据把剩余差异唯一归因于OLMo实现或某一个超参数。方法收益、结构互补性与数据采样的证据边界保留在本报告中，不再以它们替代baseline指数问题。

## 6. 文件与复算方式

所有图使用 [同一个脚本](vertikv_scaling_audit/rebuild_scaling.py) 重算；图、数据和公开来源快照均放在本报告旁的 `vertikv_scaling_audit/`，无需联网即可重新绘图。

阅读版由 [文档排版脚本](vertikv_scaling_audit/render_report.py) 从本Markdown生成。脚本只负责排版，不修改拟合数据、图或训练结果：

```bash
/root/marin/envs/marin-v100-jax052/bin/python /root/marin/training/analysis/vertikv_scaling_audit/render_report.py
```

```bash
/root/marin/envs/marin-v100-jax052/bin/python /root/marin/training/analysis/vertikv_scaling_audit/rebuild_scaling.py --install
/root/marin/envs/marin-v100-jax052/bin/python /root/marin/training/analysis/vertikv_scaling_audit/verify_scaling.py
```

- 不加 `--install` 时仅重算本报告的图、CSV、JSON；加上后先备份，再更新指定的 `vertikv_520m_incremental/figures/` 中第三张 PNG/PDF，并复制 legacy、OLMo 重绘和诊断图。原先第 01、02、04 张下游指标图不涉及本次 scaling 公式，保持不变；下游原始分数没有被修改。
- 最初版本保存在 `figures/before_scaling_calibration_20260911/`；本次修正前使用官方横截面的版本另存于 `figures/before_reproduced_baseline_reference_20260911/`。本次没有改写原始评测或训练数据，也没有修改 Overleaf 论文。
- [audit.json](vertikv_scaling_audit/audit.json) 保存未额外舍入的系数、目标反解、留一点敏感性、holdout误差、两边配置与归档终点；`downstream_context`保留附加的下游协议内分数和150M机制证据边界，不把它们当作baseline指数分析的证据。
- [source_manifest.json](vertikv_scaling_audit/source_manifest.json) 保存本地输入的 SHA-256；[公开来源快照](vertikv_scaling_audit/public_sources/manifest.json) 记录 URL、下载时间与校验。已保存官方两份 ladder 源码、DataDecide 配置、模型卡和公开评测表的少量预览行；未声称重新运行官方完整训练，也没有将预览行当作本地协议的评测结果。
- [图像版本校验](vertikv_scaling_audit/figure_artifact_manifest.json) 独立保存本次新图、脚本、数据的校验值；此前 `completion_audit.json` 是评测完成时的历史记录，其图哈希对应备份图，而非此次新图。
- [验证脚本](vertikv_scaling_audit/verify_scaling.py) 独立核对 Levanter 纯算术函数、最小二乘拟合、单位不变性、等 loss 反解、插值范围、输入/图哈希与文档内链接，不使用 GPU。
- 统一绘图脚本还调用 [采样审计模块](vertikv_scaling_audit/audit_sampling.py)，重建 OLMo 索引、预算表和第07张图；[采样源清单](vertikv_scaling_audit/sampling_source_manifest.json) 单独记录58份配置、数据清单和采样器源码的校验。
- 新增 [指数专项脚本](vertikv_scaling_audit/audit_exponent_reference.py)，生成第08–10张图；[专项审计](vertikv_scaling_audit/exponent_reference_audit.json)、[Dynamic Conv矢量点CSV](vertikv_scaling_audit/dynamic_conv_fig3_vector_points.csv) 与 [来源校验](vertikv_scaling_audit/exponent_reference_sources.json) 区分图形提取、历史转录和原始归档值。提取数字的小数位不等于原始实验测量精度。
- [训练轨迹与baseline溯源脚本](vertikv_scaling_audit/audit_training_trajectory.py)生成第11张图、插值CSV和[本轮证据审计](vertikv_scaling_audit/training_trajectory_audit.json)；[输入校验](vertikv_scaling_audit/training_trajectory_sources.json)覆盖四份OLMo history、三组Marin训练日志/完成标记、历史PNG及固定版本lm-engine计数源码。只新增分析产物，不读取大模型权重或启动评测。

维护后的统一入口为 `python3 /root/marin/workspace.py scaling --install`；[工作区导航](../../README.md) 与 [代码分类索引](../maintenance/CODE_INDEX.md)列出保留的模型、训练/评测工具、历史代码和官方快照。维护不修改本报告的原始实验数据。

关键本地来源：Marin 固定 commit `97cfef3590679c41908f5b9432d853b0228aac8c`；环境中 `levanter/utils/flop_utils.py`、`levanter/main/train_lm.py`；各尺寸 `RUN_CONTRACT.json`；OLMo `scaling_points_6nd.csv`、baseline YAML/CSV、Gate-F snapshot，以及最新下载的 Overleaf Appendix A/C。完整路径见输入清单；当前代码快照不等于已证明所有历史运行的源码逐字一致。
