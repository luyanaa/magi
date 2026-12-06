# 固定早期算子迁移与背景竞争解释：两张实验卡（冻结版）

**状态：`FROZEN_BEFORE_FIRST_NEW_FIT`。** Parent 已接受本轮两卡数学 scope、common-mask C 复用、matched order-free/recency corrections、nested animal cross-fit 与两次技术复核顺序。本次仅冻结设计与协议；仍未做任何新 fit/CV/λ 选择/residual computation/target-risk scoring。Card 1 实际 runtime smoke 与 full run 等 Parent 下一 turn 的执行指令；Card 2 锁定到 Card 1 full 和 formal technical review 1 之后。

## 1. 问题、范围与已知证据

本轮在同一已处理状态队列中依次提出两个不同问题：

1. **固定早期算子的跨时段转运**：只用 source animals 的每条 trace 首个转移训练一个 affine operator，再将该冻结映射用于 held-out animal 每条 trace 的最后一个转移；另以相同样本数的 source-final 模型作为时间匹配诊断参考。它不重复此前把多个时间位置混入 LOAO source objective 的分析。
2. **静态背景与最新观测的角色**：在固定的 triple target rows 上，用 exchangeable random-intercept / within-record-variation best-linear predictor `G` 与已接受的 current-only `C` 作同 mask 比较；再用同一个 `G` nuisance 与同 3×3 complexity 的 order-free prefix-mean calibration `S` 对照 recency correction `R`。它们测试有限预测器家族，不把过去锚点、前缀均值或“within-record noise”直接称作真实 trait、仪器噪声或可识别的动力学。

这两卡是同一队列的回顾性处理后观测预测诊断，不是独立生物复制、因果输入—响应控制律、online forecast、Markov 检验或对原始信号机制的确认。旧实验卡、旧数值及所有 positive/negative 结果均保持只读，不被本轮替代或改写。此前 h1 的 `T1`、persistence、source-mean、chronology-erased `E` 与 reverse `R` 的组均值，以及 100-triple 上 `C/M/O` 对照中 `O` 未见组均值 older-history increment 的结果，仍按原报告保留；更早 `ψ_F` 标量历史结果属于不同 estimand，不能互相抹除或合并。

## 2. 输入、状态、队列与共同规则

### 2.1 唯一数据域

只读已接受的 `experiments/toyoshima_predictive_state_round/card3_state_cache.json` 状态值及索引，以及 accepted Card 3 结果、冻结 source plan 和 label metadata；不读 raw acquisition/movie、不重提特征、不重算旧结果。状态为 `S_j=(ψ_j,z_cos,j,z_sin,j)`，按 cycle 4 起的非重叠完整三周期块 `[4+3j, 7+3j)` 构造。任何模型均不在目标 animal 拟合系数、λ、normalizer 或 nuisance parameters；Card 1 target 仅用于预定预测/评分，Card 2 允许将已观测 target prefix `S0…Sj` 作为冻结 predictor 的输入/context，但不以 target states 再估计上述参数。无补缺、跨缺失索引桥接、换窗口/频率或状态重定义。

冻结 cohort 账面为 20 records、17 physical animals、19 animal×AN units、8 个 AN×literal-neuron strata；80 个 record×literal-neuron slots 中 65 present、15 `missing_label`；76 个 animal×AN×neuron unit slots 中 63 有 present record、13 `unsupported_no_present_record`。缓存共 230 个 ready states / 65 present traces，长度分布为 36×3、26×4、3×6。原队列的全部 17 个 animal slots、80 个 record slots、76 个 unit slots 均保留；missing 与 unsupported 不是零值或可删样本。animal 23 / AN0 / ASER 的 record 23 保留；预期 record 24 为 `missing_label`，不补零、不减少 record 23 的可用权重。

所有 present traces 都至少有 3 states，因此 first transition、final transition 及 `j≥1` triple rows 在已知结构上均有定义。`final` 是**相对各自 trace 末端**，不是共同绝对时间：final transition 的 `j` 随长度分别是 1、2、4。36 条 L=3 trace 的 early `(S0,S1)` 与 final `(S1,S2)` 共享边界 state `S1`，因此不是严格 disjoint-state / 有间隔的时间外推；L=4/6 的 source early 与 source final rows 不共享 state。不得把最后一转移写成同一绝对时钟下的 late epoch。

### 2.2 animal-held-out folds、权重与评分

Outer fold 按 physical animal 留一；目标 animal 的所有 AN/records 必须从相应 AN×literal-neuron source pool 中排除。每个 stratum/fold 中，`D_s` 为至少有一条本卡 eligible available present trace 的 source animals 数，`R_a` 为 donor `a` 在该 stratum 的 eligible available present record-neuron traces 数；missing-label expected repeats 不进 `R_a`。source weights 使 donor 等权、donor 内 available records 等权，且每 record 内 eligible rows 等权。目标风险先在 record 内对其固定 target rows 等权，再 record 等权汇至 unit、unit 等权汇至 AN、AN 等权汇至 animal；主要汇总是有定义 animal 的等权均值。转移/状态/record 数不是独立 N。

共同 loss 是同一 fold 的 source-standardized 三个 state components 等权均方误差：

`MSE3 = (1/3) * Σ_k (Z_target,k − Z_pred,k)^2`。

逐 animal、unit、record、stratum、所有固定 slot status 及 paired coverage 一并保留。任何支持或数值失败都保留该 slot 与具体 reason；unknown/unsupported 不当零，不为形成完整配对而按 outcome 缩小 mask。无 p 值、置信区间、bootstrap、等效性/显著性检验或结果驱动阈值；不设 median、majority animal、逐层/逐动物全胜 veto。

## 3. Card 1 — 只用 early source transition 学习，测试 relative-final target transition

### 3.1 rows、坐标与模型

每条 eligible source trace 仅贡献一个 early row：`X=S0, Y=S1`。早期模型 `T_E(Z)=b_E+A_E Z`；每条 source record 权重 `1/(D_s R_a)`。**early 模型的一切**——坐标 moments、inner-CV、λ、拟合及 source mean baseline——仅可用 inner/outer source animals 中每条 eligible trace 的 `S0,S1`；任何 source late state 不得进入 early 模型的预处理/调参/系数估计。每行输入输出均以 source early-only 的 `μ_E,σ_E` 标准化。moments 在当前 fold 内 donor→record→该 record 的两个 distinct early states 等权，使用 weighted population variance (`ddof=0`)；inner fold 从 inner-training donors 重新计算。无 epsilon、插补或删去零尺度 component；任一 component scale 无效即保留 unsupported/unknown。

同坐标下，诊断参考 `T_L` 仅用每条 source trace 的最后转移 `S_(L−2)→S_(L−1)` 拟合；source row 数与 `T_E` 相同，仍用 early-only 的同一坐标变换。它不能回流改动 `T_E`，不是第二个 primary。其 own λ 仅由 source-animal inner LOAO 中的 final-row validation 风险选择，供 late target 同域参照。`T_E` 的 own λ 仅由 inner-training early rows 拟合、同一 source-only early validation rows 评分；outer 选 λ 后以全部 outer-source early rows refit。两模型都用既有固定 ridge 约定：`Σ_i w_i ||Y_i−(b+A X_i)||² + λ||A||²_F`，只罚 3×3 slope、截距不罚；固定 λ grid `{1e-4,1e-3,1e-2,1e-1,1,10}`，validation animals 等权，精确并列取较大 λ。不得依据 outer target 选择 λ、共用另一个模型的 λ、扩网格或回退到其他模型；任何预定 inner validation animal / λ 的 score 不可估都按固定 tuning failure 处理。

在同一个 outer held-out animal 与同一 early-derived 坐标上，`T_E` 分别预测其 early `S0→S1` 和 relative-final `S_(L−2)→S_(L−1)`，从而比较一张真正固定的 early-trained map 在两个 target domains 的风险。`T_L` 只在 same held-animal final rows 评分。

只保留三个零额外超参常数/规则基线：

- **P**：target persistence，逐 target row 预测 `Z_next=Z_current`。
- **M_E**：每 outer fold 只从 source early `S1` 按 donor→record 等权估计的常数 target mean，分别在 target early 与 relative-final rows 评分。
- **M_L**：每 outer fold 只从 source final targets `S_(L−1)` 按 donor→record 等权估计的常数 target mean，仅在 target final rows 评分。它是明确的 time-matched late-mean diagnostic，不是新 predictor menu；绝不进入 `T_E` 的 normalization、λ/CV、fit 或任何选择。held-out record/future mean 从不使用。

所有 models/baselines 的 early/late risks 均在同一个 outer source-early metric 中评分；不按 final 数据重新缩放。这样避免 model-specific late scaler 改变评分单位，但 early→late 的状态分布/尺度差异会如实计入 transfer risk。没有 target record calibration。

### 3.2 预定 target 域、contrast 与解释

每条 present trace 恰有一个 early row 与一个 relative-final row，metadata preflight 已确认每 phase 65 target rows、覆盖 63 present units、17 animals、8 strata；保留 76 slots/80 record slots。Card 1 报告以下预定 animal-equal mean contrasts：

1. **same-late target operator contrast**：`Δ_L = R(T_E, final) − R(T_L, final)`，两者同一 late targets、同一 early metric、同一 outer animals。
2. **相对 persistence 的早晚变化**：`Γ = [R(T_E, final)−R(P, final)] − [R(T_E, early)−R(P, early)]`；同一 `T_E` 在同一 held-out animal 的两个 phase 评分，P 每次只取该 row 当前态。这是相对 baseline 的描述性风险变化，不是 time-stationarity test。
3. **late target baselines**：分别报告 `R(T_E, final)−R(P, final)`、`R(T_E, final)−R(M_E, final)`、`R(T_E, final)−R(M_L, final)`。其中 M_L 是必要的 time-matched constant-target-mean comparator。

可列出 `R(T_E,final)−R(T_E,early)` 原始风险变化，但必须同时给出 Γ，并解释目标难度、trace length、终点 `j`、covariates、漂移/观测过程可造成风险变化。若 `T_E` 只优于较旧的 `M_E`、却不优于 `M_L`，不能说它带来超越时间匹配 late mean 的 late-state information。即使 `T_E` 与 `T_L` 的 late risk 不同，也只表示两个预定 source-time training policies 在该 held-animal target domain 的差异；不能单独证明 operator nonstationarity、控制律或动力学机制。报告完整 paired animal values/coverage，不筛动物、stratum 或 record。

### 3.3 可行性与失败路径

- 目标划分单位是 relative-final transition，absolute `j` 因 trace 长度不同；早晚差异混合时间位置、trace length 和目标难度。
- L=3 的早期 source row 与 source-final row共享 `S1`；这保留 trace 长度，却限制严格不相交时间解释。held-out animal 的任何状态都不进入 source fit。
- 若 early-only moments 无有效正尺度、fold donor 缺支持、inner CV 不完整或拟合/预测非有限，保留固定 slot/status 及 reason；不得调用默认遍历全 trace states 的 normalization builder。需要只取每条 trace `j∈{0,1}` 的窄 early-state builder。
- 实现证明路径：metadata-only preflight 已确认 230/230 ready states、65/65 traces 连续完整、L≥3；合成 L=3/4/6 trace 核对 row 索引及 L=3 共享边界；扰动 source **j≥2** states（不属于 `S0,S1`）可改变 `M_L/T_L`，但不得改变 early μ/σ、early rows、early inner λ 或 `T_E` 系数；`S1` 不属于此不变性扰动域，因为在 L=3 它既是 early target、又是 final input。`M_L` 绝不参与 `T_E` normalization/selection。更改 held-out animal 任一状态不得进入对应 source fit；验证 record 权重和为 donor/record 目标权重。Parent 下一 turn 授权后，先对真实 cache 运行固定 runtime smoke：target IDs `[1,15,17,23]`，每折其余同 strata source pool 保持完整，实际执行 fit/CV/λ/prediction/serialization；预期 target rows 为 20 early + 20 final。Smoke 不用于科学结论/模型选择；synthetic checks 单独运行，full outputs 才用于科学结果。

## 4. Card 2 — 静态随机截距背景 BLUP + order-free calibration / recency correction

### 4.1 固定共同 mask 与模型

只取 `j≥1` 的相邻一步 rows `S_j→S_(j+1)`；每个 target 是 `S_(j+1)`，每条 target prefix 仅为已观察的 `S_0,…,S_j`。冻结 cache 的 100 rows 分布为 `j={1:65, 2:29, 3:3, 4:3}`，覆盖全部 65 present traces、63 present units、17 animals、8 strata；这些是相邻一步 triple rows，不是 direct h2 rows，也不是独立 N。

直接复用 accepted temporal-order Card 3 triple-mask `C` 的 source-only `μ,σ`、模型、λ、predictions、persistence 与 source-target-mean baseline；**不重拟合、不重做其 CV**。`C` 与新增模型必须在同一 100 target rows、fold、component metric、record/unit/AN/animal hierarchy 上评分，禁止以旧 165-row h1 `T1` 替代 C。

新增 background predictor `G` 是交换随机截距 + uncorrelated within-record residual 的二阶 **best linear predictor**，不是必须高斯的模型。记 `Z_rj` 为同一 source-fold 坐标中的 state，`n_r=L_r≥3`、`m_r=n_r⁻¹Σ_j Z_rj`、record weight `w_r=1/(D_sR_a)`、`Σ_r w_r=1`。对每个 outer source fold/stratum，从 source animals 估计：

- `μ = Σ_r w_r m_r`；
- `W = Σ_r w_r [(n_r−1)⁻¹ Σ_j (Z_rj−m_r)(Z_rj−m_r)ᵀ]`，命名为静态模型的 **within-record variation/noise component**；
- `V = Σ_r w_r(m_r−μ)(m_r−μ)ᵀ`，`q=Σ_r w_r/n_r`，`B_raw=V−qW`；将对称化的 `B_raw` 作一次固定 eigendecomposition，把负 eigenvalues 截为 0 得 PSD `B`。这是固定 weighted method-of-moments + PSD-boundary 的有偏有限样本 plug-in，不按 target 风险选择，也不声称 unbiased。记录嵌套于 animal，`B/W` 不作总体方差、独立复制或物理噪声识别的推断；`W` 可包含真实快动力学、测量相关与处理变异。

对已观察 prefix 长度 `n=j+1`、均值 `m_prefix=n⁻¹Σ_(q=0…j)Z_q`，定义：

`G_n = μ + B (B + W/n)^+ (m_prefix−μ)`。

该式仅依赖有限二阶矩：`S_rj=θ_r+ε_rj`，`Eθ=μ`、`Cov(θ)=B`、`Cov(ε_j)=W`、`Cov(ε_j,ε_k)=0 (j≠k)` 且 `Cov(θ,ε_j)=0` 时，它是未来状态的 best linear predictor；只有另加 jointly-Gaussian 假设才可称 conditional expectation。本卡不对已处理 observable 的非高斯性作假设，也不把 `W` 写成已识别的 raw/instrument noise。

`C_n=B+W/n` 对称化后，令 `τ_psd(A)=64·eps_float64·max(1,||A||_2)`。`B_raw` 有负 eigenvalues 是预定 method-of-moments + PSD projection 的正常输入，逐个截到 0，绝不因此 drop fold；只有 `B_raw` 非有限才是错误。`W` 与每个 `C_n` 理论上 PSD：eigenvalue 在 `[-τ_psd,0)` 只作为 roundoff 截到 0；小于 `−τ_psd` 或矩阵非有限是固定技术错误，保留 status/reason，不 fallback。`C_n^+` 只反演大于 `3·eps_float64·λ_max(C_n)` 的正 eigenvalues；`K_n=B @ C_n^+` 按该次序使用，既不对调也不对 `K_n` 对称化。`B=0` 时预测 `μ`；`W=0` 时只在 B 的支持子空间用 prefix mean；B/W 均为零时输出 `μ`；null space 预测 `μ`。不加 epsilon/jitter、不删维度、不切到 diagonal/scalar family。

### 4.2 固定 order-free calibration 与 recency correction

除 `G` 外，只比较两个预定义的 3×3 residual correction families，不增加 6D history menu。设 fold 的共同 correction/scoring coordinates 为 source-only `μ_c,σ_c`（inner fold 用 inner-training animals，outer fold 用 outer-source animals）；用 `G_n` 在各 background nuisance 的 own coordinates 得到未来预测后，先明确映回 raw state，避免对 residual 再误减公共 center。

对每条 `j≥1` row，若 nuisance 在某个 source-animal exclusion fit 中由 source-only `μ_cf,σ_cf` 标准化，则以该 coordinate 中的 prefix 计算 `G_cf`，再令 `G_raw=μ_cf+σ_cf⊙G_cf`。记 raw prefix mean 为 `m_raw=(1/(j+1))*Σ_(q=0…j)S_q`。仅差值除以共同尺度，**不再减 `μ_c`**：

- order-free feature：`d_S=(m_raw−G_raw)/σ_c`；
- recency feature：`d_R=(S_j−G_raw)/σ_c`；
- source residual response：`u=(S_(j+1)−G_raw)/σ_c`；
- background prediction in common score coordinates：`g_c=(G_raw−μ_c)/σ_c`。

每个除法均逐 component。预测器为：

`Z_hat^S_(j+1)=g_c+b_S+A_S d_S`

`Z_hat^R_(j+1)=g_c+b_R+A_R d_R`

`S` 与 `R` 使用同一个 `G_raw` nuisance、同一个 target mask 和相同的 3-input→3-output affine correction geometry。`A_S,A_R∈R^(3×3)`、`b_S,b_R∈R^3`；截距不罚，3×3 slope 用既有固定 λ grid `{1e-4,1e-3,1e-2,1e-1,1,10}`。source objective 各为 `Σ_i w_i ||u_i−(b+A d_i)||² + λ||A||²_F`；`S` 与 `R` **各自 own λ**，由 source-animal inner LOAO 以 held-animal forward MSE3 最小化、validation animals 等权、精确并列取较大 λ。不得共用 λ、增加 basis 或在 outer target 选模型/λ。`S` 对 observed prefix values 作对称汇总；`R` 明确把最新观测单列。两者只使用冻结 contract 明示的 observed target prefix input，不用未来状态/完整 target-record mean，不在目标动物拟合系数、λ、normalizer 或 nuisance parameters。

source correction rows 的 `u,d_S,d_R` 必须由 animal-cross-fitted background nuisance 生成。对每个 residual-training animal `a`，将其所有 states 从该次 nuisance pool 排除；其余 source-training animals 独立重建该 exclusion fit 的 `μ_cf,σ_cf,B_cf,W_cf`，用自己的 normalization 形成 `G_cf`，并按上式逆变换为 `G_raw`。Correction coordinates `μ_c,σ_c` 则只由对应 inner/outer fold 的 training source animals 估计，且在该 fold 的 residual rows 之间固定共用。每个 inner CV split 内，每个 inner-training animal 都按此规则 cross-fit；validation animal 的 nuisance/坐标只用全体 inner-training source；outer target 的 nuisance/坐标只用全部 outer-source animals。每层重建 eligibility、weights、nuisance moments 与 coordinates；不复用包含生成该 residual animal、validation animal 或 target animal 的 `G` nuisance。

将足以独立 replay 的 `μ_cf,σ_cf,B_cf,W_cf,μ_c,σ_c,G_cf,G_raw,g_c,d_S,d_R,u,weights,b,A,λ` 及 row/animal IDs 保存在 source residual 与 prediction artifacts 中；差值 feature/response 必须原样记录已使用的 common coordinates，严禁重复中心化。`S/R` 的 prediction artifacts 同时记录 raw target/prediction 与 common-coordinate values。

在真 `B/W`、交换随机截距和不相关 within-record residual 假设下，`u` 与整个 prefix 的线性组合正交，因此 `S` 与 `R` 的总体最优 residual correction 均为 `b=0,A=0`。有限训练里的 nonzero correction 可修正 nuisance/均值偏差或模型错设，并不单独识别 dynamics。主 recency-role contrast 是同支持 animal-equal `R(R)−R(S)`；`R(R)−R(G)` 把 calibration 与 recency 混在一起，只作描述；另报告 `R(S)−R(G)` 与背景模型 `R(G)−R(C)`，区分共享校准与最新观测角色。若 `R` 只优于 `G`、却不优于 `S`，不宣称最新观测含有超越 time-order-free prefix calibration 的增量信息。`R<S` 的比较仍只支持这两个预定有限预测 policies 的 risk 差，非因果/机制参数检验。

### 4.3 数学 negative control、可证伪预测与识别边界

不得将 `S_j−S_0` anchor residual predictor 当作动力学证据。静态 trait + IID noise 可令 `S_j=θ+ε_j`、`Cov(ε_j)=Σ`。锚定后 `R_j=S_j−S_0=ε_j−ε_0`；不同后续时点 `j,k>0`（例如 `R_1` 与 `R_2`）有 `Cov(R_j,R_k)=Σ`、`Var(R_j)=2Σ`，故满秩时用一个后续时点 residual 线性预测另一个不同后续时点 residual 的 slope 为 `½I`。必要机制负控是精确有限枚举：令 `θ=0`、`ε_0,ε_1,ε_2∈{−1,+1}`，8 种三元组合等权；核对 `Cov(R_1,R_2)=Var(ε)=1`、`Var(R_1)=2` 与 OLS slope `1/2`。这不需 Monte Carlo，不是第三张科学卡，也不访问真实 cache outcomes。

第二个纯合成解析测试用已知 PSD 3×3 `B/W` 验证 `G_n` full-rank、singular/zero-variance 边界、`B_raw` 负 eigen projection 及 `W/C_n` roundoff 检查；验证真参数下 `u` 对 prefix regressors 正交。必须包含非交换矩阵测试，例如 `B=[[1,1,1],[1,2,2],[1,2,3]]`、`W=[[1,0,1],[0,1,0],[1,0,2]]`、`n=2`：核对 `K=B @ pinv(B+W/n)` 的正确乘法次序、其与 `pinv(B+W/n) @ B` 不同且不得将 `K` 对称化；验证 `b=0,A=0` 是 population optimum。若 `G` 优于 `C`，只支持这个指定、时序对称的背景 BLUP predictor；若 `S`/`R` 优于 `G`，说明相应有限 residual calibration policy 在该支持域有额外 held-animal predictive utility；若 `R` 优于 `S`，更直接支持 latest-state correction family 相对 order-free mean correction 的预测差异。任何结果都不能证明物理背景、无动力学或真实 measurement noise。Residual correction 也可能反映 finite nuisance calibration error、heteroskedasticity、相关 measurement error、mean drift 或 misspecification。

只有 3–6 state traces，无独立重复测量或 source-external noise calibration；stable background、相关测量、慢状态变化与处理漂移来源不能由这些风险比较唯一识别。`W` 必须称为静态模型的 within-record variation/noise component；真实快动力学也会进入它。若 `S` 和 `R` 都改进，shared calibration/denoising 仍与 dynamics 共存；若 `R` 不优于 `S`，只表示未见这一 fixed recency correction family 的增量，不证明无动力学。对残差显著性、p/CI、component 删除或后验动物分层不作推断。

### 4.4 实现证明、覆盖与失效

- Card 2 使用 metadata preflight 已确认的相邻一步 mask `j≥1`：100 target rows（`j={1:65,2:29,3:3,4:3}`）、65 traces、63 scoreable units、17 animals；13 unsupported units 无 target rows仍保留。不会把相同 count 的旧 direct-h2 rows 当作同一 index set。
- Freeze 后的 Card 2 runtime smoke 必须在真实 cache 上对 target IDs `[1,15,17,23]`、完整其余 source pool 执行 nuisance/cross-fit/inner-CV/λ/fit/prediction/serialization；preflight 预期 smoke target 为 29 prefix rows。它只作接线/数值/status 校验，不作科学结果或 model choice；synthetic negative controls 单独测试。
- 数值 tests：验证 source-only weighted `B/W` 公式、`B_raw` 的 PSD projection（包括负特征值非失败）、`W/C_n` 固定 roundoff boundary、无 jitter 的 full-rank/singular/rank-0 inverse、非交换 `K` 次序、不对称 `K`、anchor 8-case 与 known `B/W` orthogonality；验证 source animal nuisance exclusion、raw-to-common residual formulas不再减 `μ_c`，S/R 坐标feature/parameter可重播且维度均为3D。
- 任一 background nuisance、inner-CV cell、outer fit/prediction 不可估都输出固定 status/reason；不缩域、不利用 target future、不补缺或改用简化协方差。`C` 与旧结果绑定值/预测最大差应逐项为 0（容差按既有技术复核规则），Card 2 不修改旧 artifacts。
## 5. 运行顺序、复核与停止边界

本设计已冻结；新 fit 仍未执行。Parent 下一 turn 发出执行指令后，按 **Card 1 真实 cache runtime smoke + full run → formal independent technical review 1 → Card 2 真实 cache runtime smoke + full run → formal independent technical review 2** 顺序。Card 2 的运行只依赖 Card 1 review gate，不依赖 Card 1 科学输赢。恰好两次 formal technical review；不额外设置结果 gate。全两卡完成前不得发布整轮结果；旧结果与新结果分开列示，不称 global scientific PASS，不修改既有文件/结论。

每卡运行均先用指定 target IDs 和完整其余 source pool 做真实 cache fit/inner-CV/λ/prediction/serialization smoke；另行执行已预定合成代数/边界/泄漏 checks；再执行该卡完整固定 outer support 以形成科学结果。smoke 仅判定实现接线/数值/status，不得作结论或模型选择。完整输入 pin / 固定 slot / row-index / training-domain 检查与每卡一次独立技术复核用于核对实现与数值；技术复核不能建立 latent-background、时间方向或控制机制。尚未运行之前，科学结果不构成已验证结论。

## 6. 项目与文献来源边界

本冻结设计依据已冻结 state cache/source plan、accepted Card 3 结果、此前 temporal-order 设计与结果，以及 `experiments/toyoshima_research_retrospective/{METHODS_AUDIT.zh-CN.md,CRITIQUE.zh-CN.md,NEXT_EXPERIMENTS.zh-CN.md}` 的项目内部数据与 claim 边界。`Cov(R_j,R_k)`、`G_n` BLUP 和 anchor half-slope 都是本文显式的代数推导，不伪称外部实验证据。metadata-only preflight 已通过（51 checks、0 failed，未做 moments/CV/λ/predictions/scores）；固定输入与 preflight provenance 为：

- cache `card3_state_cache.json` SHA-256 `45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a`；accepted source protocol `dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb`；accepted `card3_results.json` `089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380`；source plan `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe`。
- reused triple-mask C result: `experiments/toyoshima_temporal_order_round/card3_results.json` SHA-256 `bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605` under protocol `5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2`。
- current metadata-only audit: `preflight.json` SHA-256 `a0f11607801c9503934fb0ee06435c789069805079af406f1c011f6261066c1f`; `preflight.py` SHA-256 `13cfb2f6b4fbf4e79b1cfe4eea75f3c63c00c35aa392d533ce3d6be0d8e04020`。The audit confirms cache bindings, 230/230 states, 65/65 traces, fixed support and row indexes; it is not scientific fitting or validation of a biological claim.

本冻结设计没有进行新 web search、系统综述、paperlookup 或独立文献核验；repo 内 `experiments/toyoshima_e6_feasibility/literature/EVIDENCE.zh-CN.md` 是已保存的有限 E6 文献/公开数据可行性账本，不是这些卡的 trait/dynamics 证据，也不证明文献或数据集全球不存在。本设计的 operator-transfer、BLUP、shared-anchor covariance 与 PSD 数值规则均以明确代数及预定浮点边界说明，不以未经核实 citation 装饰。若后续需要生物机制、物理测量噪声、measurement reliability 或既有科学规律的外部论据，必须在该项 claim 的引用需求由 Parent 明确授权后单独做 source-to-claim 核验。
