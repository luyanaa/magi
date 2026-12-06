# B1 状态核协议设计（审议稿）

_状态：`MODEL_SPEC_DEFINED_NO_EXECUTION_RELEASE`。本稿定义科学对象与比较；模型规范见[模型规格](MODEL_SPEC.zh-CN.md)和[规范性 JSON](model_protocol.json)。执行发布为 `false`，训练为 `HOLD`；本稿不是可执行冻结卡。_

---

> ⚠️ **执行门禁：** 当前没有执行发布，训练维持 `HOLD`。科学模型规范已定义，但 `model_protocol.json` 是规范而非可执行程序；runner、模型实现及合成数值验证均不存在/未完成。A 协方差诊断未执行。本稿不授权真实神经数值解码、NPZ 读取、训练或新诊断计算。

## 📋 问题与可证伪范围

B1 提出一个固定、可递推的候选状态，比较其一阶 `h` 转移的两步组成分布与独立拟合的直接 `2h` 分布，并在完全相同的未来状态目标上保留强预测参考。它是对既有 processed rows 的回顾性设计；所有候选声明均限于冻结的记录、名义输入支持、时间分辨率及估计家族，不把统计预测性等同于生物机制。

| 分开的科学问题 | B1 可评估的对象 | 不能由该比较推出 |
|---|---|---|
| 候选状态是否够用 | `s_t=(x_t,x_{t-h})` 对指定未来目标的 held-out 预测，相对 clock-only、全通道参考 | 整个过去的充分性、物理神经元状态、任意输入下的因果充分性 |
| 局部递推一致性 | 相同起点与驱动下 `q_{2h}` 与 `K_first K_later` 的预测分布差异（行核乘积定义见下文） | 所有时间尺度上的 Markov 性、真实过程闭合或生物学非闭合 |
| 受驱动短程生成 | 从观测起始状态出发、只用已知名义驱动、自由采样至 `h` 与 `2h` 的预测分布 | 零输入外推、长程生成、内禀吸引子或自主动力学 |

**候选局部命题。** 在同一延迟状态和已知名义驱动下，真过程的局部 CK/cocycle 分解意味着

`X_(t+2h) ⟂ X_(t-h) | (X_(t+h), X_t, D_(t,2h))`，

亦即真两步联合条件律可按一个 `h` 核分解为 `p(x1|x0,x−,D_first) p(x2|x1,x0,D_later)`。这里 `x−=x_(t−h)`、`x1=x_(t+h)`、`x2=x_(t+2h)`，并约定行核乘积按“先 first、后 later”解释：`(K_first K_later)(A|s)=∫K_later(A|s')K_first(ds'|s)`。该命题要求 direct 与 composed 条件化于同一已声明驱动路径，且第一段核只依赖初始状态和 `D_first`（不依赖后续 `D_later`），第二段只依赖中点状态和 `D_later`；固定名义周期路径按同一 stored sequence 切片可满足此描述约定。独立随机外源扰动可以边缘化进相应转移核；与过去状态相关而未观测/未条件化的外部驱动则是可能削弱该候选条件独立的竞争解释，而非 CK 代数关系要求“完全没有外扰”。它只针对所选 `h`、上述局部条件集和观测驱动支持，不是对任意过去、所有尺度 Markov 性或物理闭合的命题。有限拟合模型的 log-score gap **不等于**总体条件互信息；误差还可来自有限估计、函数族错设、校准与时变漂移。

| 候选解释 | 可区分的预测模式 | 解释边界 |
|---|---|---|
| 局部状态递推近似可用 | composed 与 direct 的 held-out 联合分布表现相容，且 calibration 没有相反证据 | 小差异不证明真实 CK；本稿不设任意等价界值 |
| 候选解释：PC3 可能压缩掉预测信息 | 若同一目标上的 `S+全Y` 或 `全Y` 直接参考优于 `S`，与此解释相容 | 差异并非压缩损失的唯一证据，也可能来自有限估计或模型容量 |
| 名义时钟足以解释预测 | clock-only 可与状态模型相当；它可以不使用神经状态仍满足 CK | CK 成立不是状态充分或状态被使用的证据 |
| 模型错设、估计误差或时变漂移 | direct/composed gap、跨周期校准/分布出现差异 | 与状态不足并列，不可事后择一归因 |

既有项目已包含两类不同工作：[mode-transition 报告](../toyoshima_mode_transition_round/REPORT.zh-CN.md)在 17 animals/19 units/1176 rows 上，对 RIMR/RMED 连续 10 秒窗口均值估计 GMM 条件密度并比较 `M_t`、clock 背景 `M_b` 与 source-fitted persistence `P`（`M_t` 优于 `M_b` 但逊于 `P`）；Card A 则比较过 83D 原生帧的直接 `q₂` 与组成 `q₁` 联合链式评分。前者不是 older-history/CK，后者也非首次一切转移密度；B1 的区别是统一训练前缀 PCA3 endpoint-delay state 与 29 帧宏步下的两步分布比较。[Card A 结果与限制](../toyoshima_closure_pilot_round/RESULTS_A.zh-CN.md)指出模型不匹配不能单独证伪真实状态闭合。

## ⏱️ 记录、步长与驱动

| 记录 | 原生通道 × 帧 | 精确采样率（Hz） | `h` / `2h`（帧） | 名义设计分辨率 |
|---|---:|---:|---:|---|
| sample6 | 83 × 6000 | 5.708529939465131 | 29 / 58 | 约 5 / 10 秒 |
| sample4 | 58 × 6000 | 5.7136388215399005 | 29 / 58 | 约 5 / 10 秒 |

固定规则为 `h=floor(5.0×exact_fps+0.5)=29` 帧，两步固定 `2h=58` 帧；不搜索时域。约 5 秒是预先选定的设计分辨率，不是旧 H10 未来窗口、经验最优值或生理时间常数。每条记录保留全部原生通道并独立拟合；不做通道对齐、跨记录参数迁移或合并得分。零基行号 `t` 的 `t/fps` 仅为名义行时钟，不是每帧实测采集时间。

条件对象是完整的名义驱动路径，而非“4 个谐波已代表完整物理输入”。令

`D_(t,m) = { (u_nom(r), sin φ(r), cos φ(r)) : r∈[t,t+m)∩Z }`，

其中每个整数行 `r` 表示作用于帧区间 `[r,r+1)` 的存储输入，`u_nom` 原样使用，`frac(z)=z−floor(z)`，`φ(r)=2π frac((r−f_round)/(2p_round))∈[0,2π)`。canonical row 只输入 `(u_nom(r),sinφ(r),cosφ(r))`，所有 direct、composed 与 control 模型共用此圆周表示，不输入 raw angle、unwrapped elapsed-cycle 值或 cycle ID。沿用既有分析相位字段：sample6 的 `(f_round,p_round)=(171.256,171.256)`，sample4 为 `(171.409,171.409)`。驱动路径严格拼接：`D_(t,2h)=D_(t,h) || D_(t+h,h)`，两段分别作用于 `t→t+h` 与 `t+h→t+2h`，无重复端点；后续编码方式不得删改某模型可用的信息或按测试结果选择。若将相位增广进状态，它只能按公式确定性推进，不拟合随机相位密度。

周期边缘/资格使用既有 preflight 约定：名义分析相位的舍入字段与按精确 rate × manifest 秒数重建的资格时钟分开保存；sample4 的 half-cycle 索引 20/21 在两种时钟下有一帧差异，但 full-cycle edges 相同。不得据分析相位重建或改写 `u_nom`。输入是名义安排，并非实测刺激递送或浓度；未知混杂驱动会削弱上述条件独立解释。存储比值上游曾经 median fill/filter、detrend 和逐 trace 标准化，时间支持未知，因此“因果”只相对于这些已存行，不代表物理在线因果性。未来驱动可作为已知条件输入；未来神经坐标不可作为预测特征。

## 🧭 坐标、状态与转移分布

每个记录、每个训练阶段单独拟合坐标图。只用系数拟合周期对应帧块 `[edge_0,edge_k)` 拟合逐通道均值与 population SD（`ddof=0`）；通道 SD `<1e−6` 时沿用既有规则置为 1 并保留通道。对标准化数据用 population covariance（`ddof=0`）取前三 PCA 向量 `V₃` 和特征值 `Λ₃`；至少 3 个非恒定训练通道且前三特征值均须 `>1e−12`。每个向量以最大绝对 loading 元素为正（并列取首元素）；保留实际带符号 `V₃`，不拒绝或规范化特征值并列，因其子空间可旋转且不代表跨折同一生物模式。预先选用固定白化坐标

`x_t = (((Y_t−μ_fit)/σ_fit) V₃) Λ₃^(−1/2) ∈ R³`，

其中均值、通道尺度、`V₃`、`Λ₃` 只由该阶段 fit block 得到。单一拟合阶段内所有模型与 `h/2h` 共用同一坐标图；inner selection 后按对应 final fit block 重拟合。Fold 1、Fold 2 的 inner/final 阶段均各自重拟 PCA，读出子空间可以改变；“同一坐标”不跨阶段或跨折成立，因此不宣称跨折同一物理模式或单一固定转移算子。没有逐时域目标归一化，也不把输出压成旧的窗口均值/SD。白化变换须使用拟合块正特征值；若既有 rank 条件失败则该阶段不具备此候选图，不临时降维或加值。

最小可递推候选状态为

`S_t=(X_t,X_(t−h))=(x_t,x_(t−h)) ∈ R⁶`。

在一阶核下 `S_(t+h)=(x_(t+h),x_t)`：新随机量只有三维 `x_(t+h)`，第二块是确定性复制。故将一阶核写成概率测度

`K_h(dS'|S_t,D_(t,h)) = k_h(dx1|x0,x−,D_(t,h)) · δ_(x0)(dx'_lag)`。

一阶预测的 log score 只评 3 个新坐标 `x1`；绝不把含 Dirac 复制项的一阶核伪装成非奇异 6D Lebesgue 密度，也不以 jitter 修补这个确定性奇异性。
**一步核的输入契约。** 同一拟合阶段内 `K_h` 只能依赖已声明的 `S_t` 与对应名义驱动段 `D_(t,h)`；算子不接收额外时间/周期 ID，任何时间变化只能经此驱动段表达。不得暗中携带跨步 RNN hidden state、未入状态的持久 rSLDS/离散 mode 或 observer memory、额外神经历史或其他未声明变量。若保留持久 latent mode/memory，必须显式扩大并重新定义状态，不能仍称为当前 6D 核。组成时每一步都从固定 `K_h` 按预测状态重采样；一步核的噪声与混合权重属于该核。直接 `q₂` 只能由其独立 6D 观测目标训练，不用 CK 正则或 `K_h` rollout 伪标签制造一致性。

两步直接目标明确保留中点：`S_(t+2h)=(x2,x1)`。直接 `q_(2h)` 独立拟合这个 6D 联合标签，**不是**把 `k_h` 乘积当作直接模型定义。组成核依序为 `K_h(·|S_t,D_first)` 后接 `K_h(·|S_(t+h),D_later)`；在观测到的 `(x2,x1)` 上，其合法联合密度为

`p_comp(x2,x1|x0,x−,D_(t,2h)) = k_h(x1|x0,x−,D_first) · k_h(x2|x1,x0,D_later)`。

这是链式法则下对**联合观测目标**的密度评价；代入真实 `x1` 评价联合密度不等于把真实中点喂回一个 free-run 预测。生成时必须先从 `k_h` 抽出 `x1`，再将预测状态 `(x1,x0)` 与后半段已知驱动送入下一核；路径和预测矩不得用观测 `x1` 回灌。直接 `q₂` 与 composed law 必须在同一 6D 状态、同一测度坐标下比较。保留中点是本设计选择；不可将目标改成边际 `x2` 后仍暗中条件化于真实 `x1`。

同一受驱动核函数在不同名义路径段 `D` 下给出不同转移律；真 time-varying Markov law 在路径已知且切分一致时满足 CK/cocycle 关系，B1 不把它误称时间齐次半群。只有显式增广相位且另加时间齐次性假设，才可讨论增广状态上的半群。跨周期非平稳或漂移与状态不足、估计误差并列为竞争解释。Direct/composed 的有限联合 log-score gap 也可能来自直接模型对首个未来端点 `x1` 边际拟合不同，不能单独归因为第二步“忘记旧 lag”。


## 🗓️ 时间切分与合法起点

沿用已冻结的 cycle-level expanding chronology；周期区间为半开索引。PCA、坐标图和预测参数只在 coefficient-fit block 拟合；pre-stimulus 行不拟合坐标，但只要是过去行，可为合法起点提供状态历史。inner calibration 只用于预先声明的概率校准，inner validation 用于预声明选择；outer test 不参与选择。inner 选择完成后，final fit 依表扩展并重拟合坐标。

| 外折 | Inner fit / calibration / validation | Final fit / calibration / test |
|---|---|---|
| 1 | `[0,6)` / `[6,8)` / `[8,10)` | `[0,8)` / `[8,10)` / `[10,12)` |
| 2 | `[0,8)` / `[8,10)` / `[10,12)` | `[0,10)` / `[10,12)` / `[12,17)` |

对某阶段帧块 `[a,b)`，所有对比使用同一合法起点集合：整数 `t≥max(a,h)`、`t∈[a,b)`，且 `t+2h<b`；中点和终点都必须落在指定 fit/calibration/validation/test 块内。past context 可早于区块起点，不得从 `a−1` 添入起点。若后续另加最大回看 171 帧的控制，也须所有对比共用 `t≥max(a,171)`；本数据 cycle edge 起点已晚于该回看长度。起点归属按 `edge_c≤t<edge_(c+1)`；跨周期终点只作边界支持描述，不重拟合，也不把 within-cycle 子集当无偏复制。

仅有两只已暴露动物，每只一条记录；逐帧窗口重叠，周期串行相关。保留每个 outer fold、记录与周期的状态、支持数和方向；七个预定周期的**配对风险差**可按下述等周期程序在每个记录内汇总，但周期不是独立动物。Fold 间只汇总预先定义的逐周期 paired risk differences；不得把不同 PCA 图下的 raw NLL、轨迹或轴拼接成同一状态。不得跨记录池化成总体分数，不做 iid 帧/周期显著性检验、bootstrap 或总体置信区间。既往分析已暴露这些数据，时间切分不构成盲法动物验证。

## 📊 主要对比、参考与解释

**首要 estimand** 是每个记录 × 外折测试起点上的 6D 联合负对数密度差：`d_t = −log p_comp(x2,x1|S_t,D) − [−log q_2h(x2,x1|S_t,D)]`，即 `NLL_comp − NLL_direct`，单位为每个六维状态目标的 nats；负值表示 composed 的 held-out log score 较低。先在同折、同坐标、同目标上逐起点配对，再算每个起点所属周期的 `mean(d_t)`；按每个记录的七个预定测试周期等周期平均，并列周期均值中位数、逐周期/逐折方向、实际周期数与起点支持。可跨折汇总的仅是这些预定逐周期 paired risk differences；不同折坐标下的绝对 raw NLL、轨迹或 PCA 轴不可拼接。后续外折中既有周期可能已用于较早/inner 阶段的拟合或校准，故这些周期均值不可当独立重复。

Direct 与 composition 必须使用相同的输入信息、起点、阶段坐标、未来 `D` 路径与 6D 观测标签。首要评分使用归一化的一阶 `k_h` 与直接 `q₂` 密度；direct 原生 6D 模型可按预先声明的独立校准规则处理。composed `2h` 则严格由已固定的 `K_h∘K_h` 产生，保留每一步原有噪声与混合权重；若一步校准被纳入 `K_h`，须先冻结后再组成。禁止为 composed law 另估 6D 残差 `Σ₆`、作高斯矩匹配或另作 `2h` 校准后再打 NLL，因为那已不是 `K_h∘K_h`。报告适合所选概率律的 held-out calibration；若模型能采样，energy score 可作互补 proper score。另以两种 6D 预测分布的 energy distance 描述模型间分布差异：`2E||A−B||−E||A−A'||−E||B−B'||`，其中 A/A' 来自 composed law、B/B' 来自 direct law；该距离只量模型分歧，不是拟合优度。其采样数、Monte Carlo 误差处理和 calibration 读数须与模型家族一同预先冻结。组成律不必为高斯，不套用自动的 `χ²₆` 覆盖率判据。数值重放浮点容差不是科学等价界值；不设事后阈值，也不以均值迭代或模型彼此接近宣称 closure。

| 参考/控制 | 相同目标与用途 | 限制 |
|---|---|---|
| `S + D` 状态模型 | 主要递推候选 | 不把其有限家族当真实过程 |
| `全当前Y + D` 直接参考 | 预测同一 `(x2,x1)`，保留所有原生通道，评估 PC 压缩参照 | 是直接预测器，不自动成为可递推模型 |
| `S+全Y` 科学信息集（无重复输入 `[Y_t,x_(t−h)] + D`） | 同一 2h 目标的嵌套直接预测，保留所有当前 `Y` 与较早读出 | `x_t` 是 `Y_t` 的确定读出，不重复拼入；若选 Ridge，重复投影方向会改变有效惩罚。输入、缩放、正则须预先声明；差异也可能来自有限估计与容量。不是递推核；禁止在 `t+h` 偷用真实 fullY |
| clock-only / state-independent IID 核 | 只看 `D` 的状态无关核；其逐段组成按构造满足 CK/cocycle | CK 可平凡成立但完全不使用内部状态，不构成状态充分性证据 |
| persistence 点参考（若列出） | 仅作点误差描述 | 不伪造高斯密度，不纳入 NLL/概率校准比较 |

因此必须分开报告**状态是否有预测用途**、**两步分布是否可组合**、**已知名义驱动下是否能生成短程分布**。状态与 fullY/clock 参考的分数不是 CK 命题；clock-only 核可满足 CK 也不说明内部状态有用。对任一 direct fullY 参考，仅凭当前 `Y_t` 的预测结果不允许递归 claim；如另建 fullY 状态模型，生成阶段必须带出采样得到的中点 fullY，不能用实际中点替换。joint gap 还包含直接模型对 `x1` 边际与 composed 首步分布的差异，不是第二步旧 lag 条件独立性的单独估计；小 gap、非显著 gap、有限家族不匹配均不能证明生物过程 Markov 或非 Markov。

## 🔒 释放条件与范围

本稿继续定义科学问题、对象与比较，不是执行卡。主家族已定为 cycle-weighted shrinkage joint GMM，经解析条件化得到 conditional GMM，`K∈{1,2}`；并保留 full-Y/nested 同族 GMM 直接参考和 full-Y Gaussian Ridge 锚。具体密度、超参数与选择、校准、驱动编码、采样、误差和失败规则见[模型规格](MODEL_SPEC.zh-CN.md)及[规范性 JSON](model_protocol.json)；该 JSON 不是可执行程序，也不表示已实现或执行。当前没有 runner、模型实现或合成数值验证，执行发布为 `false`、训练 `HOLD`。任何后续执行仍须先实现并验证这些规则、通过独立复核与预先规定的合成数值验证，再另行取得执行 release；若规范密度不可用，首要 estimand 不可估，不得改用条件均值分数冒充。

 B1 只覆盖已观察名义驱动支持上的因果状态候选与 `h/2h` 预测分布一致性；不包含 B2 长程生成/吸引子几何、零输入 OOD rollout、物理机制或跨动物转移，不要求新采集。A 协方差诊断仍未执行且不属于本稿的验收门。本轮未读取神经数值、NPZ 或新结果，也未创建运行代码、测试或依赖；模型规范 JSON 是规范文本而非 machine-executable protocol，当前无 runner/模型实现/合成数值验证，训练保持 `HOLD`、执行发布为 `false`。

### 本地溯源

- 既有窗口问题与处理边界：[实验卡](../toyoshima_pattern_window_round/EXPERIMENT_CARD.md)、[结果与限制](../toyoshima_pattern_window_round/RESULTS.zh-CN.md)、[旧协议](../toyoshima_pattern_window_round/protocol.json)
- 只含 metadata/header/labels/hash 的既有预检：[sample6](../toyoshima_pattern_window_round/preflight_record6.json)、[sample4](../toyoshima_pattern_window_round/preflight_record4.json)
- 既有两帧直接联合与组成评分语境：[Card A 结果](../toyoshima_closure_pilot_round/RESULTS_A.zh-CN.md)
- 既有 mode-transition 窗口密度比较：[REPORT.zh-CN.md](../toyoshima_mode_transition_round/REPORT.zh-CN.md)
- 目录惯例参考：[mode-transition README](../toyoshima_mode_transition_design/README.zh-CN.md)
- 当前模型规范及证据：[MODEL_SPEC.zh-CN.md](MODEL_SPEC.zh-CN.md)、[规范性 JSON](model_protocol.json)、[规范一致性回执](model_spec_check.json)；JSON 不是可执行程序。
- 规范审查与预检：[模型规范审查/修订处置](review/MODEL_SPEC_REVIEW.zh-CN.md)、[MODEL_PRECHECK](review/MODEL_PRECHECK.zh-CN.md)。
