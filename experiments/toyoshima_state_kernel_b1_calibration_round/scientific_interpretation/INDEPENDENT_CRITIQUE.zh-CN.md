# Toyoshima B1 合成校准：独立科学批判

_首轮独立判读与解释边界；回顾性分析备忘录，不是外部预注册，也不自动选择或评分科学假设。_

---

## 📋 判读范围与冻结观测

本批判针对已完成的 B1-CAL-1/2 合成方法校准，不重跑模型、不做新模拟或重评分。执行记录显示 2,400/2,400 个完整数据集任务成功：CAL-1 800 个、CAL-2 1,600 个；实验的独立重复单位是完整合成数据集，不是帧、重叠 origin、周期或动物。[运行清单](../runs/full_calibration_001/manifest.json) · [进度](../runs/full_calibration_001/progress.json) 设计把四个 `record × outer fold` 拟合核当作模板，而不是四只动物；CAL-1 是 29 条交错的 `h=29` 宏步链，不是 native-frame AR(2)。其“闭合真值”限定在声明的 `h/2h` 受驱转移、局部 `S_t` 与完整已知输入路径下：origin `t=r+29k` 的 native 过去仅涉及宏创新索引 `≤k`，目标 h 与下一宏步分别用索引 `k+1`、`k+2` 的创新，均独立于这些过去。因此 `S_t` 对声明的 h/2h 目标仍可屏蔽完整 native 过去；`K_AR095` 的同一宏索引跨 residue 相关不推翻 oracle CK。它可能让同一 29 帧块中较早 residue 的 native 样本携带关于较晚 residue 样本的信息，所以这些结果不证明 native 一帧 Markov 性或 native-time stationarity。[设计协议](../../toyoshima_state_kernel_b1_calibration_design/protocol.json) · [实验卡](../../toyoshima_state_kernel_b1_calibration_design/EXPERIMENT_CARDS.zh-CN.md)

现阶段冻结如下观测，作为后续解释的锚点，而不是统计显著性结论：

| 卡片 | 当前可见结果 | 适当的描述 |
|---|---|---|
| CAL-1：已知 `h/2h` 宏步闭合 DGM | 八个有限选择 block 的 `ΔNLL = composed − direct` 均值约为 −0.0055 至 −0.0294 nats；八个 replicate 经验 2.5%–97.5% 分位区间均跨 0。`K_AR095` 的 replicate SD 约 0.050–0.088，明显宽于 `K_I` 约 0.0048–0.0088。[CAL-1 分布](../runs/full_calibration_001/B1-CAL-1_block_replicate_distributions.json) | 在声明宏步与信息集下的真闭合 DGM 中，有限样本评分差不等于 oracle 零；相关性括号下分布更宽。均值为负不反驳 h/2h 闭合，但也不外推为 native 一帧或任意时间步 Markov 闭合。 |
| CAL-2：隐藏旧滞后 DGM | `λ=0` 均值接近 0；`λ=.5` 的 `g` 在 `K_I` 下约 0.4253–0.4324，独立臂 MCSE 约 0.002–0.0039；在 `K_AR095` 下约 0.2997–0.3359，MCSE 约 0.012–0.017。部分 `K_AR095, λ=.5` 的 replicate 经验下分位仍跨 0。[CAL-2 分布与 g](../runs/full_calibration_001/B1-CAL-2_arm_replicate_distributions_and_g.json) | 本合成负对照的平均效应在 `K_I` 下接近解析值 `0.431523…`，相关括号下较弱且不确定性更大；即使多数相关臂 replicate 符号符合预期，这也不等同于已冻结并验证的逐数据集判别规则，更不是生物效应估计。 |
| CAL-1：population K1 子分析 | 固定 `η=.05` 的 population moments 中，`ΔNLL` 在四模板里 `T=1` 依序为 −0.00198416、−0.00113781、−0.00059121、−0.00062549；native expected `T` grid 后依序为 −0.00481859、−0.00547082、−0.00484187、−0.00437233。[既有 population analysis](../verification/verify_20261113T151552Z_f4ffc4d468/population_analysis.json) | 这些是固定 population-moment 对照而非 finite replicate 的随机误差：组成优势非零，且 `T` 校准改变其大小，不能笼统归为“纯估计方差/更多数据会消失”。expected-`T` 校准后两 law 的 true-excess 仍正，约 0.0401–0.0710；例如 `4_2` 的 `state_h`/`state_direct_2h` 温度分别为 `.749894`/`.794328`。`T` 只缩放协方差，条件均值映射不变。 |

运行使用了既有名义输入路径，但没有解码神经 payload；合成观测是无噪声、逐帧、秩 3 可逆的潜状态映射，并不复现真实观测噪声、时间混合或隐藏过滤状态。[运行清单](../runs/full_calibration_001/manifest.json) 因此，本稿的结论范围是“冻结程序在这些已声明 DGM/模板下如何表现”，不是“神经系统真实是什么”。

## 🔍 哪些主张可说、哪些不能说

| 主张 | 独立判读 | 证据边界 |
|---|---|---|
| 对 CAL-1 所定义的仿射 Gaussian 宏步 DGM，真 composed `h` law 与真 direct `2h` law 一致 | **支持，限于声明的宏步、输入路径与条件集** | oracle 等式对应同一 residue 链的 `h/2h` 受驱目标；在该时点，`S_t` 也屏蔽完整 native 过去。此不证明 native 一帧 Markov 性、native-time stationarity 或任意非 `h` 倍数的闭合。 |
| 固定 `η`/温度规则可在 `h` 宏步真闭合的合成过程下产生非零评分 excess；population-moment `ΔNLL` 也可非零 | **支持** | 固定 K1 子分析显示非零 expected excess 和 composed−direct risk gap；这不是 finite replicate 抽样噪声。有限 K1/K2 选择的 replicate 差异仍不是“纯方差”或可辨识的加法 bias–variance decomposition。温度只缩放协方差，不校正条件均值；mean-KL 分量随协方差精度权重改变，不表示预测均值映射改变。 |
| CAL-2 流程在某些设置下能平均识别被声明的旧滞后 | **有条件支持** | `K_I` 下的 `g` 与解析状态平均 oracle contrast 接近；`K_AR095` 下响应较弱、分布更宽。此为所选有限程序和合成条件下的敏感度，不是对任一真实滞后结构的通用检验能力。 |
| 某次负的 `ΔNLL` 代表 composition 已正确，或正的 `ΔNLL` 代表状态不闭合 | **不支持** | 样本 log-score 差可在真闭合下为正或负；应看预先定义的总体量、replicate 分布和目标 estimand，不能把符号作为逐数据集门槛。 |
| CAL-2 的相关括号较弱，证明真实噪声来源是跨残差相关 | **不支持** | `K` 只是宏索引上的有限样本依赖敏感度；它也改变估计器有效信息与抽样波动，不能识别真实噪声源。 |
| 真实 B1 的状态 `S` 是 Markov 充分状态、没有旧历史效应，或可长期生成 | **不支持** | 单一 `h/2h` 合成条件检验不建立一般 Markov 性质；秩 3 无噪声 observer、固定输入、四个拟合模板、两条记录的历史结果都限制外推。 |
| 这些结果可代表动物间总体或“4 个模板”的生物重复 | **不支持** | 四模板是两条记录各自的两个 outer-fold 来源；折与周期不是动物重复。不得跨记录合并作总体动物推断。 |

既有真实结果的 primary `state_composed_2h − state_direct_2h` 比较中，两种 law 都使用 `S_t=(x_t,x_(t−29))`，所以它不是历史消融；旧的 `state_plus_Y` 与 `fullY` 对照也没有给出稳定的历史净收益。[既有 B1 结果](../../toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md) 这不证明“历史不重要”，只说明当前主对比无法识别该命题。

## 🧠 理论盲点：有限 horizon CK 一致不蕴含 Markov 充分性

以下是代数反例，不是新实验、运行结果或神经机制主张；令已知输入路径 `D` 固定且不作用于残差递推。令 `r_k ∈ R^d`、`0 < |a| < 1`，创新 `ε_k iid ~ N(0,I_d)`；取四个独立平稳初始块 `r_{−3}, r_{−2}, r_{−1}, r_0 iid ~ N(0,I_d)`，并按

`r_{k+1} = a r_{k−3} + sqrt(1−a²) ε_{k+1}`

递推。该过程等价于四个互相独立、各自平稳的 lag-4 交错 AR(1) 子链。令候选状态 `S_k=(r_k,r_{k−1})`，即只保留最近两个宏步残差。

- `r_{k+1}` 取决于 `r_{k−3}`；四个 residue 子链独立，因此 `r_{k−3}` 与 `S_k` 独立。故对仅以 `S_k` 为条件的投影一步核，`p_1(r_{k+1}|S_k)=N(0,I_d)`。
- `r_{k+2}` 取决于 `r_{k−2}`，该 residue 与 `S_k` 及 `r_{k+1}` 独立。因此真实两步目标 `(r_{k+2},r_{k+1})|S_k` 是两个独立 `N(0,I_d)` 的乘积；与重复应用上述投影 `p_1` 得到的 composition 完全一致。此处 `p_1`、`p_2` 的 oracle 结果确实 CK 一致。
- 但 `r_{k+3}=a r_{k−1}+sqrt(1−a²)ε_{k+3}`，其中 `r_{k−1}` 是原始 `S_k` 的已知分量。真实三步 law 条件于 `S_k` 时，第三步均值为 `a r_{k−1}`、协方差为 `(1−a²)I_d`；三次投影 `p_1` composition 则把它预测为独立 `N(0,I_d)`，因为中间状态 `(r_{k+2},r_{k+1})` 丢掉了 `r_{k−1}`。

所以，一般而言，即使真核 `h` 和 `2h` 在投影状态上完全组合一致，也不能仅凭这两个 horizon 推出所有更长 horizon 的 CK 半群关系，更不能推出任意时间步的 Markov 性或长期生成闭合。此 lag-4 反例不推翻 CAL-1：CAL-1 的声明 DGM 在指定 `h=29` 宏步上仍屏蔽完整 native 过去，且冻结的 `h/2h` oracle CK 仍成立；它只说明不能把有限 horizon 的结论泛化到别的过程或非 `h` 倍数时间步。该反例也不提供任何 Toyoshima 真实神经记录出现 lag-4 机制的证据。

## ⚠️ 统计与解释陷阱

- `R=100` 是每个合成 block/arm 的完整数据集数；origin 和周期在单条数据集内部重叠、相关。经验 2.5%/97.5% 分位数是 replicate 结果分布的尾部摘要，不是均值置信区间、假设检验或生物总体区间。`SD` 描述 replicate spread，`SD/√R` 才是该 arm 均值的 Monte Carlo SE；二者不可互换。
- CAL-2 的 `λ=0` 与 `.5` 数据生成臂使用独立随机流，`g` 应使用独立臂 MCSE，不能按配对数据计算。不要用 sign count、经验分位跨零或 MCSE 构造个体记录“通过/失败”分类器。
- 报告中每个模板、相关括号与记录/折需分开。绝对 NLL 不跨独立 PCA chart 合并；同臂 `ΔNLL`/excess 的共同 Jacobian 抵消，但 `ES/ED` 非仿射不变，不能拿跨臂绝对值复判。
- `λ=.5` 同时重配高阶时间依赖；`g` 是指定 arm 下的整体有限流程敏感度，不是隔离“生物记忆”的单一因果效应。四个 template、100 replicates 或七个周期都不提升动物样本量。
- CAL-1 的 population K1 子分析与 finite selected K1/K2 管线不是同一 estimand。正的 population excess 证明特定固定 K1 拟合规则存在期望误差，不给出有限选择均值中“偏差占多少、方差占多少”的唯一分解。温度改变协方差后，`meanKL_component` 可因精度加权而改变，即使预测均值映射完全不变；不要把其增减解读为均值预测本身改善或恶化。

## 🎯 建议的下一步边界

当前不应据此直接升级到 GNN、rSLDS、SDE，不应立即加 lag、重估 `λ` 或另开训练。较稳妥的序列是：

1. **先做现有结果的描述性对照。** 把真实 B1 每个 record/fold 的 primary `ΔNLL` 与同一模板的 CAL-1 replicate 分布并列，分别报告实际折/周期和合成数据集分布，不做 p 值、假装可交换抽样的检验或七周期 pooling。该比较只对照声明的 h/2h 宏步 estimand；CAL-1 不评估 native 一帧 Markov 性，也不能为真实机制背书。
2. **收窄命题。** 现有正面结论最多是特定状态、特定 `h/2h` 受驱 law、输入路径、observer 和模型管线下的局部校准结果；若要称“一般 Markov 充分性”、native-time stationarity 或“长程生成闭合”，须另行提出超出已测 `2h` 的目标与判别证据。
3. **若后续获批检验历史充分性，预先定义可区分的条件比较。** 可考虑在同一目标、完整已知 `D`、完整当前响应 `Y_{t+h}` 与适当当前状态 `x_t` 均保留于两模型的前提下，比较加入/不加入旧 lag 的条件 law；另将 `3h` 或更长 horizon 作为独立验证，而不是把低维 PCA-only 阳性结果解释成生物记忆。观察到的 `x_{t+h}` 可用于回顾性的条件充分性问题，但不是在线 `2h` 预测时可用的输入。此为方案建议，不授权新的真实数据解码、拟合或模拟。

每个延伸都应保留真正不同的竞争解释和不确定结局，不以一次命中自动选定唯一机制。冻结卡片不需修改，本文件只补充理论解释边界。
