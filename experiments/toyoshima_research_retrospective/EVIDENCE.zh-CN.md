# Toyoshima 控制动力学：已完成实验的证据清单（仅证据，不做新实验）

_2026-11-02。范围：`experiments/` 下 19 个已发现的实验家族，逐个记录其问题、数据血缘、观测/分析单位、对照、中心结果、负结果、推断上限、已测控制与复用关系。本文不做数学批判、不写 NEXT 卡、不重跑模型、不重选指标、不删除动物。_

---

## 0. 阅读与证据边界

**实际阅读（本文件与 `evidence_inventory.json` 的依据）**：19 个家族各自的 RESULTS / ANALYSIS / DESIGN 报告；`toyoshima_signal_plausibility_history/conditional_results.json` 的 `.contrasts` / `.cohort` / `.coverage_check` 三个键；目录清单。**未读**：原始 YFP/CFP 电影、38 MB 级 `results.json` 的完整内容（仅报告与窄字段）、脚本源码全文、逐卡注册 JSON、逐图 PNG、任何图像/来源字节复核。**未做**：拟合、重跑、重采样、新掩码、删动物、网络检索、Drive 设置操作。

**三个必须分开的判断**

| 判断 | 含义 | 本仓库现状 |
|---|---|---|
| 技术可复现 | 保存数组/预测能被独立代码重算，或封存实现能回放 | 多数家族有独立数值审计或 replay；**这不等于**科学复现 |
| 独立数据复制 | 新动物/新记录/新实验室/新刺激时序 | **没有任何一个家族具备** |
| 独立方法确认 | 同一数据上换实现/换公式 | 多个家族有（见各族“复现”栏），仍属同队列 |

**单位与权重不能横比**：窗口均值 MSE（normalized-Y²）、Brier 平方误差和、KL/步、NRMSE、相关 ρ 是不同目标、不同权重、不同版本的分母。下表中的数字只用于标识“该家族当时算出什么”，**不得**跨行排序、相加或换算成统一效应量。`evidence_inventory.json` 对每条结果显式带 `scope` 与 `comparable_effect_size=false`。

---

## 1. 主矩阵（按发育阶段分组）

### P0 — 合成机制与识别边界（无动物数据）

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `control_id_20261029` | 6 卡多轮（11 次成功运行）+ C05 第 3 轮口径更正；**合成** | 固定模板命令、重复调度、投影初始化、观测级联、局部编号、反馈估计是否会破坏控制识别 | 全新合成夹具；种子面板是确定性压力案例，不是生物样本量 | 实际命令 vs onset 模板；同调度 1/8 路径 vs 富输入；原初始化 vs 相位完整均值；极点交换；局部编号直并 vs 给定映射；OLS vs IV | C01 留出脉宽 NRMSE：模板 0.8377/0.8564/0.8819，实际命令 ~1e-15；C02 冻结频网最坏 NRMSE 1.0336 vs 富输入 0.00482；C03 同频新相位 0.4515→0.00228；C04 交换极点观测差 1.67e-16、内部 RMS 差 ≥0.22498；C05 直并 0.4117 vs 对齐 0.00089；C06 KL/步 OLS 0.0536 vs IV 0.000575。**负/未决**：C02 原“每个未见族都失败”未获支持并保留未决；C01/C05 真实全量审计超时，物理等效与真实身份映射暂停 | 只证明声明合成域内的机制反例；不证明真实 21 维 plant、真实神经增益或真实数据缺失 | 与 Toyoshima 队列**无任何数据复用**；对照：D-only 负控、公共置换负控、无反馈/白噪声、已知校准 b |

### P1 — 真实数据的第一次受控预测（同队列起点）

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `toyoshima_control_20261029` | 已执行（within + transfer），含证据恢复 | 名义盐输入是否提升钙比值的条件预测；能否优于固定 60 s 时钟；同麻醉跨动物模型能否接近个体内模型 | 本地 `cleandata_smoothened2/*_ratio.csv`；24 记录/21 动物；主集排除 3、8、16、21 后 **20 记录/17 动物**；AN0 12/11、AN1 8/8；动物 15、17 跨层 | AR（钙历史）vs AR_level（名义输入+τ 滤波）vs AR_shape vs AR_clock（相位）；个体内 vs 留动物共享模型 | 感觉组 H1：AN0 个体内 0.26769（10/11）、跨动物 0.28912（8/11）；AN1 0.27348（8/8）、0.35154（7/8）。全命名 AN0 跨动物 0.02115（7/11）**未达 5% 阈值**。**H2 四个单元全部未通过**（中位对比为负）。H3 AR_level 四单元过三，但**仅钙历史 AR 在四单元全部达标**，麻醉 0 感觉组 AR 过而 AR_level 不过 | 名义命令不是实测浓度；固定 60 s 协议使输入与相位共线，H2 不能判“时钟解释”或“盐无因果”；处理后信号非在线因果；标签身份未独立核验；11+8 不是 19 只独立动物 | 后续所有真实数据家族共用此队列/窗口体系；对照：AR、phase、shape、共享供体、all24 行时钟敏感性 |

### P2 — 增益核与校准时距

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `toyoshima_gain_kernel_20261030` | 已执行 | early 校准的输入增益在 near/far 是否优于 offset、drift、phase；recent 校准是否改变 far | 同一批 processed YC2.60；primary20 = 20 记录/17 动物（AN0 11、AN1 8）；all24 = 24/21 仅敏感性；44 个计算案例 | input_gain vs offset_only（含固定 K）；vs drift；vs phase 模板；vs 五系数柔性参考；early vs recent 配对 | 感觉组 gain−offset：AN0 early→near **+36.0015%**（10/11）、early→far +9.0321%（7/11）、recent→far +28.7238%（9/11）；AN1 +35.4779%（7/8）、+3.8756%（4/8）、+21.4711%（7/8）。全命名 AN0 early→far **−7.4546%**（2/11）。gain−phase：AN0 near +14.7119%、AN1 near **−3.0154%**、recent AN0 +1.6607%、AN1 **−0.4999%**。五系数参考在 near 反而更好（−6.0853%、−1.8539%）。**recency 同时改善 offset 与 phase**（gain 中位带符号差 AN0 −0.5535、AN1 −0.7348），不能归因于 gain | early/recent 差异至少与起始瞬态、持续非平稳、递送/处理瞬态三者相容；固定滤字典与有限相位基不是机制；非独立队列 | 与 `toyoshima_control_20261029` 同记录；near 窗位于旧个体模型训练期，far 窗被旧 transfer 覆盖——**无盲法**；对照：offset、drift、phase、五系数、recent 校准 |

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `toyoshima_state_recency_design` | **设计稿，未执行神经拟合** | E5：同一 late 目标上校准新鲜度是否改变同时间预测效用；E6：新因果测量下时序迁移 | primary20 = 20/17；每记录 11 个 cell，共 **220 cells / 141 校准块 / 60 目标窗**（几何核验） | gain/offset/phase/drift/五系数；ell=1/3/5；E6 periodic/A/B | 无神经结果。几何：20/20 记录有效、220 cells；合成 N=13 接受、N=12 拒绝；E6 滤波算术 f(1)=−0.22119921692859512 | 设计不是结果；E6 `animal_N=null`、未 collection-ready；4 周期 warm-up 是操作性边界，非估计的 settling time | 设计直接派生自 gain_kernel 的窗口与臂 |
| `toyoshima_e5_execution` | 已执行（含验证重复） | 同上 E5 | 20 记录/220 cells；17 动物/19 animal×AN；processed ratio + nominal row clock | late R=(L5−L1)/L5；U=1−Lgain/Loffset；P=1−Lphase/Loffset；D=(U1−U5)−(P1−P5) | R 中位 AN0 **0.318666**（9/11 为正）、AN1 **0.382601**（7/8）；D 中位 AN0 **0.000653**（6/11）、AN1 **−0.009710**（3/8）。U1/P1 均正。**负结果**：D 近零且方向混合 → gain 特异的“校准年龄”证据弱；`H_stationary_colored_residual`、`H_latent_initial_state` 未解决 | 同队列 row-clock 同时间预测；不是因果、不是 10 s 预测、不是新生物重复；原始 full 逐记录文件已缺失，当前证据来自同冻结实现的 verification repeat | 与 gain_kernel 同队列；`ell=1` 等同旧 recent→far、`ell=5` 等同 old early→far；对照：offset、phase、drift、五系数、legacy bridge |
| `toyoshima_recency_error_decomposition` | 已执行（事后精确核算） | late ℓ1 vs ℓ5 的 MSE 差由均值项还是中心化项构成 | E5 冻结预测向量；20 记录/60 record-arm cases/19 animal-stratum 行 | input_gain vs phase 的 ΔL=C_mean+C_center；M=C_mean−C_center；B=centered_gain−centered_phase | ΔL 中位 AN0 gain 0.425140（9 正/2 负）、AN1 1.20255（7/1）；C_mean 绝对占优 AN0 6/9、AN1 7/7（仅改善动物内计数）；配对 B：AN0 **−0.005785**（2 正/9 负）、AN1 +0.001736（4/4） | 精确代数核算，不是 bias–variance、不是噪声方差；不能据此说总体收益“主要来自均值”；不替代 E6 | 复用 E5 预测向量与掩码，**零新拟合**；桥接掩码在该批记录恰等于主掩码 |

### P3 — 可观测性、方向状态与历史条件

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `toyoshima_observable_state` | 已执行 | 过去窗口能否预测 late 窗口均值；是否优于“延续”与“供体均值” | 当前配置 `calcium/{id}.npy` float32 `Y[channel,frame]` + literal IDs；20/17/19 | affine_window_mean vs persistence；vs donor_weighted_mean | `D_persistence` AN0 lag5 +0.126539（9/11）、lag1 −0.008926（5/6）；`D_donor_mean` AN0 lag5 +0.004100（6/11）、AN1 lag1 −0.063296（2/8）。**异质、无单一胜者** | 不是状态转移、不是 F/gain；stored Y 已经过全序列 detrend 与全序列 mean/std，较早窗口存在确定的未来样本依赖 | 同队列；对照：persistence、donor mean；样本 1 当前 50 个 literal rows vs 旧 E5 78 个 canonical rows——**不是同一列空间** |
| `toyoshima_past_trajectory` | 已执行 | 加最近周期偏离 z 是否有额外历史收益 | 同上 20/17/19；130 supported features、30 missing label | history(a,c,b) vs level；vs recent_only；vs donor_target_mean；vs persistence | `recent_only_minus_history` 中位 AN0 lag1 **−0.014094**（3 正/8 负）、lag5 +0.003356（6/5）；AN1 lag1 **+0.129749**（5/3）、lag5 +0.078534（5/3）。方向随 AN/lag 变，**无稳定历史优势** | 3 参数模型的复杂度风险；不识别 neural memory/F；AN 与 lag 不得合并 | 同队列；旧实验只提供队列/几何与 baseline 核对（390/390 可比项匹配） |
| `toyoshima_dynamics_identifiability` | 分析/设计 + 窄只读矩检查 | 全序列仿射去趋势与正尺度标准化下，哪些量可辨识；历史增益是否可能只是投影几何 | 20 记录 40 个 C/R/T 组合；65 个 record×neuron 对（130 折半） | 解析 H(A,B) 投影几何 vs 观察到的 history 增量；全 trace 矩核对 | 理想化 R²_m 中位 AN0 lag1 0.092426、history 0.092737（增量 +0.000171）；65 对身份与 SHA 全部匹配；SD 0.99991584–0.99991727、归一化均值矩 ~1e-7。**这是存在性反例，不是实际噪声估计** | 理想化 Q 不是已核验的上游实现；不能把几何增量归因于 z 的生理信息；− 不证明观测模型 | 复用 observable_state manifest 与冻结 window_plan；不打开信号拟合 |
| `toyoshima_invariant_direction` | 已执行 | 三周期均值的一维仿射不变符号能否预测未来符号 | 20/17/19；16 strata；160 feature rows（130 ok / 30 missing）；124 animal-stratum rows scored、28 unsupported | conditional（过去符号）vs source-only prior；Brier 平方误差和 | BAGR 四个 stratum 中位 Δ 全负；ASER 四个全正（AN0 5/18；AN1 16/225）；BAGL gap1 正、gap5 负；AN1×ASEL 为 constant-future 零损失 ceiling。**跨层方向不一致** | 只压缩三周期均值的符号；不是完整轨迹不变量、不是状态充分性、不是记忆；Brier 不可与旧 MSE 比较 | 同队列；direction_consistency 直接复用其 `feature_rows` |
| `toyoshima_direction_consistency` | 已执行 | 早期核能否搬到晚期；K01K12 与 K02、K12² 与 K02 的描述性一致度 | 8 strata；76 units（62 supported/14 unsupported）；80 triple rows（65/15） | time_transport；stage_composition；late_square；TV | 三个 primary ΔBS 中位范围分别为 −0.2778…+0.8889、−0.2778…+0.2518、−0.2778…+0.1250。AN0×BAGR time_transport +0.7222 且 h-TV 0.5182（early 核不可搬）；AN1×ASEL 因 S2 全为 +1 而 TV/ΔBS=0 | K02=K01K12 只是可观测 Markov 的**必要**条件；单类别 source q2 是组成退化；0 类行 undefined，不称 full kernel | 同队列；输入仅为 invariant_direction 的缓存 feature rows |
| `toyoshima_conditional_history` | 已执行 | 固定 S1 后再加 S0 是否降低 S2 的 Brier | 76 units（62 supported）；51 primary paired；684 个 (S0,S1) 覆盖行（274 defined / 410 undefined） | P(S2\|S1,S0) vs P(S2\|S1)；vs future prior | primary mean ΔBS：AN0/ASEL **−2/15**、AN0/BAGR **−49153/1341648**、AN1/ASEL **0**；其余五层为正（如 AN1/BAGL +3/10）。**无跨层一致 history 增益**；AN0/ASER 与 AN1/BAGL 的均值被单个大恶化拉正 | 不是二阶齐次 Markov 识别；pair 可携带静态动物属性/背景；有限来源估计脆弱 | 复用 direction_consistency 的 joint cells；零新信号读取 |
| `toyoshima_source_sensitivity` | 已执行 | 单一来源动物删除下 H 的优势是否稳健 | 17 个全局来源情景；M0 51 units、M* 33 units；8 重叠 strata | full source vs 逐动物删除；M0 vs 同域 M* | AN0×BAGR：M0 Δ=−0.036636 → M* full-source **+0.085367**；所有 active 删除 M* 均值 +0.028341…+0.207292。AN0×ASEL M* −0.222222（n=3，S2 全 +1）；AN0×ASER M* 为空（null，不是 0） | 负→正是 **mask/组成效应**，不是删源导致的翻转；有限枚举不是总体稳健性；不判定 S0 有信息 | 复用 conditional_history 的单元与权重 |

### P4 — 形式化消融（P/H/C/F 四模型与派生诊断）

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `toyoshima_state_sufficiency` | 已执行 | 在 current sign 之上，依次加入 ψ_C、ψ_P、ψ_H 是否降低 held-out MSE | 20/17/19；860 block、260 episode、80 record、76 unit；62/76 可估 | B0→B1→B2→B3 嵌套增量 Δ_C、Δ_P、Δ_H | AN0/ASEL Δ_C **−0.018401**；AN0/ASER Δ_H **−0.005243**；AN1/ASER Δ_H **−0.019507**；多数增量量级 ≤1e-3 且符号混合。AN0/BAGR 有 8/11 个 unit Δ_H<0，但 primary 均值仍 **+0.002299** | 有限线性 OLS 的方向；不是 Bayes conditional information、不是 Markov closure、不是“无记忆” | 与 history_ablation 同 B0–B3 快照；对照：current sign onehot baseline |
| `toyoshima_history_ablation` | 已执行 | 去掉 P 的 BH 单元（current+H）是否显示 H 的独立作用 | 同上；62/76；76/76 source folds | H_noP=BH−B1；H_withP=B3−B2；P_noH=B2−B1；P_withH=B3−BH；BH−B0 | **仅 AN0/ASER 的 H_noP 均值为负**（−4.126e-3，但 median 正、3/7 负）；其余 **7 层 H_noP 非负**。排除两个 ASER 层后，其余 **6 层的 H_noP 与 H_withP 两项均非负**（另一句，不与上句混计）。BH−B0 仅 AN0/ASEL（−1.724e-2）与 AN0/BAGL（−2.194e-3）为负。AN1/ASER 呈预先定义的 P 依赖补偿“描述性兼容”模式 | 方向不是机制；不是 blind；BH−B0 只是同掩码次要对账 | 继承 B0–B3；新 BH 为真实 WLS；对照：B0、B1、B2、B3 |
| `toyoshima_current_quadratic` | 已执行 | 同列数的 current-only 二次基 BQ 能否解释观察到的 H 收益 | 同上；62/76；76/76 folds | Q_noH=BQ−B1；H_vs_Q=BH−BQ（非嵌套替换） | Q_noH：AN0/ASEL −4.7597e-3（4 负/2 正）、AN1/ASER **+1.7189e-2**（6/6 正）；H_vs_Q：AN0/ASEL +5.9212e-3（1 负/5 正）、AN1/ASER −1.0151e-2（5/1）。BH 在 6 个 stratum 仍高于 B0 | ψ_C² 是 ψ_C 的确定性函数，**没有新观测信息**；同 p 不等于同 leverage/方差；不能反证所有 current-only 非线性 | 复用 B0/B1/BH；对照：BQ、B0 |
| `toyoshima_support_stability` | 已执行（post-hoc） | H 的相对损失是否随 current-only 支持/外推风险变化 | 62 units；8 strata；32 个 ρ；152 条 LOO 行（含 28 null） | H_noP vs B1 leverage / E_out；H_vs_Q vs BQ leverage / E_out；leave-one-scoring-contribution-out | H_noP–B1 leverage ρ 有 **4 正 4 负**（AN0 ASEL +0.7714、AN0 ASER −0.5714、AN1 ASEL −0.7143）；仅省略 animal 17 的评分贡献会使 AN0/ASER 由负转正，省略 animal 12 使 AN1/ASER 由正转负 | 条件于固定 scored/common domain；leverage 不是误差概率；LOO 不是 refit 或删源；不能概括“历史有益” | 复用四模型结果；零新拟合 |

### P5 — 可行性与证据完整性

| 家族 | 状态 | 问题 | 数据/单位 | 主要对比 | 中心结果与负结果 | 推断上限 | 复用 |
|---|---|---|---|---|---|---|---|
| `toyoshima_e6_feasibility` | command-only 已执行；真实 E6 未执行 | 现有公开/本地数据能否支持 E6；冻结 A/B 时序是否在有限窗内可区别于 60 s 时钟 | 冻结命令数组（periodic/A/B 各 18 dwell、540 s）；公开清单 | G_R 与 G_C 的广义谱/秩；数据清单与时钟缺口 | G_R 的 Frobenius 范数：periodic 2.75e-13、A 32.0808、B 31.6584；rank(G_R) = 4/5/5；rank(G_C)=5、rank(G_aug)=6。**未核验到**同时具备新因果 Y、逐图像时钟、实际命令事件的同 assay 数据 | 命令几何不是神经 transfer；无动物 N、无噪声/功效；旧非因果处理值不能作 E6 训练/留出 | 复用 state_recency_design 的协议与命令数组；无新神经数据 |
| `toyoshima_signal_plausibility_history` | 已执行（审阅+复现，无新拟合） | 恢复来源后，真实处理信号是否大体合理；旧 conditional 汇总是否原样可复现 | 20 signal + 20 label 文件，**40/40 pin 匹配**；76 unit 行=62 scored+14 unsupported；80 个 literal 槽=65 present+15 missing；20 张真实 PNG（1000×880，20/20 字节复现） | 视觉审阅（all 20 loss-blind AI）；旧 conditional 三对比原样重算 | 视觉：总体连续、动态多样、大体合理；记录 20 多轨迹同段负尖峰、记录 22 ASEL 窄正峰、记录 24 BAGR 深负峰——**仅记录，不排除**。conditional animal 等权：H_noP mean **+0.0034329927346839735**、median +0.0005603873049494044、8/17 改善；H_vs_Q mean **+3.285388244919963e-06**、median +0.0004003868136902607、7/17；BH−B0 mean **+0.0034544291389376537**、median +0.0011886414291644941、8/17。**没有一条对比显示 BH 整体更有利** | AI 静态审图不证明原始荧光、ratio 构造、追踪身份或生理因果；横轴是样本索引不是物理时钟；不是独立 replication；旧 JSON 的 `visual_status=NOT_VERIFIED...` 是历史快照 | 复用 support_stability 的 62 个 unit loss；**零新拟合、零新 mask** |

---

## 2. 非独立复用：同一来源及其派生问题，不是 19 次复制

| 复用维度 | 事实 | 后果 |
|---|---|---|
| 动物/记录 | 除 `control_id_20261029`（纯合成）外，其余 **18 个目录**都围绕同一 Toyoshima 记录来源（24 记录/21 动物）及其派生问题或设计；其中 `state_recency_design` 与 `e6_feasibility` 是设计/命令几何，**未分析神经结果**。实际神经结果主要反复使用 primary20 = **20 记录/17 动物/19 animal×AN**；`all24` 只是同一来源池的 row-clock 敏感性，不是独立新队列。旧 canonical 与当前 literal materialization 不同，不能称同一字节或同一列空间 | 跨家族的“方向一致”不是独立验证；设计/命令几何也不能称作新神经实验 |
| 跨层个体 | 动物 15、17 同时出现在 AN0 与 AN1；动物 23 由记录 23+24 合并 | 11+8 不能当 19 只独立动物；分层计数不可相加 |
| 同一目标 | `invariant_direction` → `direction_consistency` → `conditional_history` → `source_sensitivity` 共享同一批 S0/S1/S2 三状态与 feature rows | 后三者不是对前者的独立检验 |
| 同一损失 | `state_sufficiency`、`history_ablation`、`current_quadratic`、`support_stability`、`signal_plausibility_history` 共享 62 个 scored unit 的 B0/B1/BH/BQ 损失 | 同一 62 个 unit 被反复比较；BQ 与 BH 同列数但不独立 |
| 同一预测 | `recency_error_decomposition` 直接使用 E5 的保存预测向量 | 是账本重算，不是新实验 |
| 暴露顺序 | gain_kernel 明言旧 within/transfer 已暴露；near 窗位于旧训练期、far 窗被旧 transfer 覆盖；E5 又使用同一窗口体系 | 全部为回顾性、非盲；无预注册盲法复制 |
| 版本/列空间 | 当前 `calcium/{id}.npy` 是 float32 `Y[channel,frame]` + literal `calcium_ids`；旧 E5 记录为 canonical 标签与不同行数（样本 1：50 literal rows vs 78 canonical rows）。旧 E5 NPZ 的 `(6000,C)` float64 形状**本次未复核**，只作为任务上下文标记为未验证 | 不能把“同名记录”当作同一列空间或同一字节；两套结果不可数值对齐 |

**结论**：本仓库的支持结构是“同一 Toyoshima 来源上的重叠重切分/重加权/换目标 + 两项设计或命令几何”，**不是**多队列证据链，也**没有**独立新队列或独立 replication。任何“整体有利/记忆存在/控制律可迁移”的主张都缺少独立数据复制；但各家族在其自身观测/模型/域内出现的局部正收益仍应如实保留，不能因缺少 replication 就改写成零。

---

## 3. 已经测过的对照（不要重复）

- **输入是否存在/是否只是 level**：offset-only（含固定 K，**不是** no-input）、drift、五系数柔性参考。
- **时间/相位竞争**：固定 60 s 谐波 1/3/5（phase_template）；early/mid/late 锚点；ell=1/3/5 校准年龄。
- **校准新鲜度**：early vs recent calibration（gain_kernel G2；E5 R/U/P/D）。
- **简单基线**：persistence；donor_weighted_mean；donor_target_mean；level；recent_only；future prior。
- **状态/记忆**：current sign onehot（B0）、ψ_C（B1）、ψ_P（B2）、ψ_H（BH/B3）、current-only 二次（BQ）；P/H/C/F 四块嵌套。
- **支持/稳健性**：62/76 common domain；M0 vs M*；17 个逐来源动物删除；leave-one-scoring-contribution-out；B1/BQ leverage 与 E_out 秩相关。
- **方向核**：past→future 符号 Brier；K01 搬到 S1；K01K12 vs K02；K12² vs K02；P(S2\|S1,S0) vs P(S2\|S1)。
- **误差账本**：ΔL 的 C_mean/C_center 精确分解；gain vs phase 的中心化差 B。
- **证据/信号**：40/40 文件 pin；72/72 NPZ 哈希恢复；44/44 案 replay；20/20 图像字节复现；AI 静态视觉审阅。

再次执行上述任一比较，若仍是**同数据、同实现**，只会得到同一队列的另一次重算，不构成新证据；新的、事先说明的估计器或表示对照可以提供新的 **within-cohort** 诊断，但不是独立 data replication。

---

## 4. 尚未检验（真正的空白）

1. **独立新动物/新记录**：没有任何家族使用新队列；E6 仍是 `FUTURE_DESIGN_NOT_COLLECTION_READY`、`animal_N=null`。
2. **实测命令与时钟**：无逐帧鼻尖浓度、无实际命令事件时间戳、无逐图像 acquisition timestamp；现有“刺激”是名义时间表。
3. **在线因果读出**：现有 Y 含全序列 detrend 与全序列 mean/std（以及未知 filter/fill/QC），不能当在线观测。
4. **E6 执行**：periodic/A/B 的 held-out 时序迁移从未跑过。
5. **第三浓度 37.5 mM**：未采集；二值编码下 `u²=−u`，`[u,u²]` 在该数据上不可分。
6. **共享齐次 transition family**：`K01` vs `K12`（time_transport）、`K01K12` vs `K02`（stage_composition）、`K12²` vs `K02`（late_square）**已经执行**，属于符号核的描述/预测对照，不是“尚未计算”；尚未建立的是在更丰富的同型状态、新时段或新输入下可共享的齐次 transition family。若历史旧卡中的 `K8/K4` 另指一个新的共同 kernel，其估计定义不同，不能列为独立研究空白。

7. **人类独立复核**：视觉审阅是 AI、loss-blind 的静态图面判断；无人工盲法复核、无外部实验室。
8. **S0 是否含信息**：source_sensitivity 明确不判定；conditional_history 的来源 pair 有 410/684 零质量。

**阶段说明**：历史卡中的“NEXT/未运行”不等于当前空白；若后续 family 已执行同一问题（例如 `conditional_history` 执行了 `direction_consistency` 提出的 `P(S2|S1,S0)` 比较，`direction_consistency` 本身已执行 `K01` vs `K12`、`K01K12` vs `K02`、`K12²` vs `K02`），应以已执行者为准。

---

## 5. 负结果 ≠ 无记忆

| 观察 | 可以说 | 不能说 |
|---|---|---|
| H_noP 在 7/8 层非负、animal 等权 mean 为正 | 在这批 processed 观测、这一组有限线性预测器与该 common domain 上，加入 ψ_H 未显示整体更低的 held-out MSE | “神经系统无记忆”“H 无信息”“控制律不存在” |
| H_vs_Q mean ≈ 3.29e-6、median 正 | BH 与 BQ 的差异很小且方向按动物混合；没有整体优势 | “两者等价”（未做等效性检验） |
| 14/76 unit 为 unsupported | 这些单元在该冻结域不可估 | 把它们当 0 损失、或当“无记忆”证据 |
| `conditional_history` 的 primary mean ΔBS 为负（AN0/ASEL −2/15、AN0/BAGR −49153/1341648），AN1/ASEL 为零 | 该表内的分层描述性方向，且 AN1/ASEL 是 constant-future ceiling | 跨层合并成总体胜者，或外推到其他家族/目标 |
| phase/clock 与 gain 各有胜负 | 固定协议下两种表示未被区分 | “内部时钟解释了效应”或“盐无因果作用” |
| recency 同时改善所有臂 | 存在与 gain 无关的时间/校准效应（或平稳有色残差） | “增益机制被识别” |

**absence-of-memory 与 negative result 的区别**：当前 BH 无整体优势，只说明在这批 processed 观测、这一组有限预测器与该 common domain 上未显示整体更低的 held-out MSE；**这不等于无记忆**。反过来，早期 gain/recency 与局部分层出现的正收益也只限各自的观测/模型/域，不识别控制律。没有任何设计能在“真实 F 存在但当前读出不可见”时把它判为无记忆。`state_sufficiency` 与 `support_stability` 都明确保留这一区分。

---

## 6. 修正与版本沿革（影响解释的才列）

| 家族 | 事件 | 对解释的影响 |
|---|---|---|
| `control_id_20261029` | C05 第 3 轮更正次要评分口径（含噪 RMS → 无噪条件均值 RMS）；原文件不改写 | 只改度量定义，不增加科学支持；主结论不变 |
| `toyoshima_control_20261029` | 51 个丢失 NPZ 用同一冻结岭解重建，72/72 哈希匹配；原始数据只读 | 恢复派生证据，不引入新模型/种子/切分 |
| `toyoshima_gain_kernel_20261030` | 分层汇总键冲突 → canonical `animal_level_summary_by_anesthesia.json` 派生更正；旧 `_mdiff` 把有限差清零的“0.0”声明撤回 | canonical 数字以更正文件为准；重放验证 ≠ 科学验证 |
| `toyoshima_e5_execution` | revision_2 修复 `early/ell5` 别名；v1 sample9 在新校准计算后 `KeyError`，未持久化分数；原始 full 逐记录文件大部分缺失，当前证据为同冻结实现的 verification repeat + portable archive | 覆盖与数值可审计；**不是**新生物重复，也不声称 revision_2 先于所有 E5 计算 |
| `toyoshima_observable_state` | post-audit weight/schema 修正；旧失败审计与 pre-fix 快照保留 | 修正的是权重记录与审计口径，不改科学模型 |
| `toyoshima_state_sufficiency` | 首次 smoke `KeyError`；首次独立审计把不完整 unit 的 range 误报，规则澄清为只在完整域报告 | 不影响模型、支持或分数 |
| `toyoshima_current_quadratic` | 真实运行前的 synthetic fixture 继承事实为硬编码；运行后修复 fixture 使其真正从 eligible source 生成 | repaired proof **并非**先于真实执行；真实输出未改 |
| `toyoshima_history_ablation` | 首个 smoke QR 有 316 条 metadata 映射差异（`cf5e65…`）；revision 2 修复为 `95b2656…`，full 为 `d03595d…` | 失败 receipt 保留；技术 MATCH 不等于科学验收 |
| `toyoshima_support_stability` | 独立技术对账 0 mismatch；未发现影响解释的修正 | 仅 post-hoc 描述性诊断 |
| `toyoshima_signal_plausibility_history` | 40/40 文件恢复并 pin；conditional JSON 的 `visual_status` 仍为历史 `NOT_VERIFIED` | 当前视觉审阅不追溯改写旧 JSON，也不把旧状态当现状 |

---

## 7. 机器可核对性

`evidence_inventory.json` 中每个家族的 `source_refs` 都带 `path`、`lines`、`quote`。一次性标准库 collector 实际运行结果为 **PASS，37/37 项检查，68 条引文全部定位成功**，检查项包括：

- 19 个家族 id 完整且无重复；阶段计数 1/1/4/7/4/2=19，且与 `phases[].families` 声明一致。
- 计数恒等式：20=12+8 记录；19=11+8 动物层；76=62+14 unit；80=65+15 literal 槽；40=20+20 文件；220=20×11 cells；primary20 ⊂ 24 记录来源池。
- 68 条引文在声明行范围内逐条定位（文件存在、引文可找到、行号不越界）。
- 15 条来源文件中的计数/状态字符串实际存在（含 `62/76`、`65 supported`、`130 ok`、`65 present / 15 missing`、`FUTURE_DESIGN_NOT_COLLECTION_READY`）。
- 来源语义归属：`support_stability` 的 LOO 方向为 AN0/ASER 由负转正、AN1/ASER 由正转负；`316` 条 QR metadata 事件只出现在 `history_ablation`，不在 `support_stability`。
- 文本纠正面：`history_ablation` 为“其余 7 层 H_noP 非负”，且“排除两个 ASER 后 6 层两项非负”独立成句。
- 阶段空白面：`direction_consistency` 已实际执行 `K01` vs `K12`、`K01K12` vs `K02`、`K12²` vs `K02`；Markdown/JSON 不再把 `K8=K4²` 列为未计算，且 `not_yet_tested_scope_note` 明确历史 NEXT 不等于当前空白。
- `conditional_results.json` 的 cohort（17/19/76/62/14/80）与三个 global mean/median 精确匹配，`coverage_check={"ok":true,"mismatches":[]}`。

collector 的真实 stdout 已写入 `evidence_inventory.json` 的 `verification.stdout`，并带 `not_scientific_validation: true`。脚本本身已删除；仓库内未留下测试、框架或运行代码。

该 collector 只验证“引文与计数自洽”，**不是**新的科学验证、不是独立数据复制、不是对任何假说的接受。
