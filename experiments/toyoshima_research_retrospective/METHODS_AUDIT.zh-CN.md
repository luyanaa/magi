# Toyoshima 当前实验计划：数学与科学方法审计

> **状态：方法审计与 19 家族账本交叉核对已完成；本文不是最终实验卡或新分析。** 只评估现存 processed-signal 研究所实际定义、比较和可支持的主张；未读取原始电影、未计算新信号统计量、未重拟合/重跑任何模型，也未作正式假说接受/拒绝。全队列历史结果已暴露，本文不称作盲法预注册或独立复制。全局判断与有序 next-step cards 见 [`CRITIQUE.zh-CN.md`](CRITIQUE.zh-CN.md) 和 [`NEXT_EXPERIMENTS.zh-CN.md`](NEXT_EXPERIMENTS.zh-CN.md)。

## 1. 审计结论：现有数据实际回答什么

**[事实]** 当前最新分析不是对连续轨迹作长时预测，也不是从名义盐命令到神经活动的输入—状态模型。它对每个固定的 3 周期 block，把处理后轨迹压缩成一个无量纲标量；再由 donor animals 的有限加权 OLS 预测同一记录后续 3 周期 block 的标量。外层留出是整只 physical animal；比较对象是 8 个 `AN × literal neuron` 分层内的 animal-level/animal×AN×neuron 误差汇总。观测单位、episode 和独立重复不是同一个层级。〔`toyoshima_state_sufficiency/protocol.json`:48–82,88–99,137–149,160–174；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:9–25〕

**[判断]** 该分析能评估的是一个有限问题：**现有已处理观测、固定周期窗口、指定标量表示下，C 的当前符号/形状及一个标量 H 或 P，能否在留动物误差上改进对未来窗口同类标量的预测。** 它对“广义控制动力学”的支持只可能是间接的窄预测证据；它没有识别一个可组合的状态转移算子、对输入/时序改变的响应律或唯一 latent `f/g/u`。这不是对现有数据的否定，也不表示必须取得原始 YFP/CFP 才能做有用的 processed-observation prediction；是把可用结论和更强目标分开。

## 2. 精确的观测量、目标与估计对象

### 2.1 数据、周期窗与依赖结构

**[事实]** 输入是当前配置的 `float32 Y[channel,frame]` 与配对 literal label 行；sample 1 当前数组是 50 行，旧 E5 canonical materialization 是 78 个 channel。当前源文件与 source plan pin 已核对一致；旧 `.npz` 是时间轴优先的 `float64`，channel universe 和行序也不同，不能当作与新 `float32` literal-array materialization 逐字节相同的重复数据。旧的 positive/negative point estimate 若目标、split、权重、特征或 materialization 不同，不是直接矛盾。〔`toyoshima_observable_state/data_contract/contract.json`:24–30,33–60；`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md`:7–12,14–27；`toyoshima_signal_plausibility_history/CARD.zh-CN.md`:33–41〕

**[事实]** 对每条 6000-frame 记录，`N=floor((6000−f0)/(2h))`，frame boundary 为 `b(k)=floor(f0+2kh)`。P 固定为 `[0,3)`；guard `[3,4)` 未使用；每个 anchor `j=0,…,N−13` 用 `H=[4+j,7+j)`、`C=[7+j,10+j)`、`F=[10+j,13+j)`。H、C、F 各三个完整周期，H→C→F 相接，C→F 是相邻块，不插入一个额外空档。共 20 records、17 animals、19 animal×AN、65 anchors（AN0 45、AN1 20）；每条记录 1–11 个 anchor（`N=13–23`），不是每条记录有很多独立重测。〔`toyoshima_state_sufficiency/protocol.json`:84–99；`toyoshima_state_sufficiency/source_plan.json`:37–145,149–164,167–213〕

**[事实]** anchor 不是独立样本：P 在一条记录的所有 anchor 中固定复用；滚动 H/C/F 共用 frame；精确地 `F_j=C_(j+3)`，并在索引存在时 `F_j=H_(j+6)`。同一 stored frames 可因此出现在较早 anchor 的 target 和后续 anchor 的 predictor 中，但不会作为同一 anchor 自己的 predictor；protocol 将这种关系保留为嵌套观测并按 animal→record→anchor 等权。总共 260 个 episode×literal-neuron 槽位，full results 中 207 个 scored episode-neuron；不是 207 次独立采集。〔`toyoshima_state_sufficiency/protocol.json`:97–99；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:9,15–25；`toyoshima_state_sufficiency/runner.py`:420–501〕

### 2.2 block map：`ψ` 是局部曲率/形状摘要，不是整段轨迹

**[事实]** 对 block B 内三周期均值 `m_i`，按其实际整数 frame support 中心 `c_i=(l_i+u_i−1)/2` 定义 `Bvec=(c3−c2,c1−c3,c2−c1)`，再令

\[
\widetilde U_B=\frac{\sum_i Bvec_i m_i}{\sum_i|Bvec_i|},\qquad
s_B^2=\frac1{n_B}\sum_{t\in B}(Y_t-a_B-b_Bt)^2,\qquad
\psi_B=\widetilde U_B/\sqrt{s_B^2}.
\]

`a_B+b_Bt` 是同一 block 全 frame 的精确有理数 OLS 仿射趋势；每个 stored float32 先精确解释为 binary rational。符号来自 exact `sign(Ũ_B)`。因此 `ψ_B` 是三周期均值的、对仿射趋势正交的归一化二阶 contrast，除以**该 block 自己**的局部仿射残差 RMS；它不是 absolute level、原始幅度、完整 phase 或波形，也不是对每一帧输出的预测。〔`toyoshima_state_sufficiency/CARD.zh-CN.md`:13–24；`toyoshima_state_sufficiency/state_core.py`:70–81,98–165〕

**[事实]** 对 `F` 使用同一 map 得连续 response `ψ_F`；F 的自身尺度只定义 target label，不进入 predictor，也不除到 C/H/P 上。这没有把未来 F 值作为预测输入，但它确实把任务定义成“预测未来块的局部归一化曲率标量”，而不是预测未来完整轨迹。该 map 对理想实数变换 `Y'_t=a+bt+cY_t`、`c>0` 不变；因此已知 affine detrend / 正全局尺度分量已被设计上抵消，不能再次当作主要未控制混杂。量化可能破坏严格不变性；未知的非仿射 filter/fill/QC 时间支持与边缘规则仍限制时序解释。〔`toyoshima_state_sufficiency/CARD.zh-CN.md`:18–23,80；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:89–94；`toyoshima_dynamics_identifiability/ANALYSIS.zh-CN.md`:21–33〕

### 2.3 比较的是哪些有限 predictor

**[事实]** `s_C=sign(Ũ_C)`，是当前 **processed-signal curvature contrast 的符号**，不是刺激/盐命令的符号，也不是观测到的 `u`。B0 是 source-observed sign categories 的 saturated one-hot（无另加 intercept），所以 B0 是“当前 sign-only”模型，不是无状态/无当前信息基线。所有 76 个 source folds 都观察到 `K=2` 个类别（−1、+1），结果是固定 snapshot 的事实。〔`toyoshima_state_sufficiency/protocol.json`:101–135；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:23–25〕

| 模型 | 每 episode 的 predictor 列 | K=2 时列数 | 与基线差的含义 |
|---|---|---:|---|
| B0 | `onehot(s_C)` | 2 | 当前曲率符号类别均值基线 |
| B1 | B0 + `ψ_C` | 3 | 加入当前块连续曲率值 |
| B2 | B1 + `ψ_P` | 4 | 再加固定早期 block 标量 |
| BH | B1 + `ψ_H` | 4 | 不含 P；加一个 anchor-local 过去块标量 |
| B3 | B2 + `ψ_H` | 5 | P 与 H 均加入 |
| BQ | B1 + `ψ_C²` | 4 | 当前块单一二次基函数对照 |

BH 的 H 并不是高维历史：它就是同一个三周期局部 `ψ_H` 标量。BQ 与 BH 都是 `K+2=4` 列；列数相等只匹配名义参数维数，不使两个设计矩阵的 effective complexity、条件数、杠杆/外推或 held-out estimator variance 相同。BQ 的 `ψ_C²` 是 `ψ_C` 的确定性函数；它不会增加观测信息，只会改变有限 OLS 可用的函数基。BH−BQ 是非嵌套替换比较，不是 H 的增量效应。〔`toyoshima_history_ablation/CARD.zh-CN.md`:9–21,70–88；`toyoshima_current_quadratic/CARD.zh-CN.md`:7–29,93–111,126–134；`toyoshima_current_quadratic/RESULTS.zh-CN.md`:26–44〕

### 2.4 训练、支持与损失汇总

**[事实]** 目标单位是 animal×AN×literal-neuron；每个 target animal 的全部记录跨 AN 从 donor pool 排除，donor 限匹配 AN 和 literal neuron。donor animal 必须在其匹配 AN 下所有 expected records/anchors 都具备 P/H/C/F 完整、有限、正尺度支持，否则整只 donor 排除。源权重为 `1/(D·R_a·J_r)`，target 权重为 `1/(R_u·J_r)`；均表示动物→记录→anchor 的等权层级目标，不是 precision weight。四模型比较用相同 source rows/weights 和共同 complete-estimable mask。〔`toyoshima_state_sufficiency/protocol.json`:137–149〕

**[事实]** 拟合是 float64 加权**无惩罚 OLS**。源 fold 内按正 weighted L2 norm 缩放列，不中心化、不加 intercept、不改列空间；这是数值缩放，不是 ridge/正则。要求 full-column rank 后才解。76 个 folds 上 B0/B1/B2/B3 与 BH 全满秩；BQ 在 76 folds 全满秩，实际 `K=2,p=4`。满秩只说明指定列下可求唯一解，不证明系数/迁移风险小。〔`toyoshima_state_sufficiency/state_core.py`:247–297；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:23–25；`toyoshima_history_ablation/RESULTS.zh-CN.md`:35–38；`toyoshima_current_quadratic/RESULTS.zh-CN.md`:38–44〕

**[事实]** 预测误差是 `(ψ_F−ψ̂_F)^2`。先在每条记录内 anchor 等权，再对 unit 的 expected records 等权；每个 `AN×neuron` stratum 内 animal×AN×neuron unit 等权。62/76 target units 满足共同计算域，14 个保持 `unsupported_target_unit`；207/260 episode-neuron、64/80 record-neuron 被计分。unsupported 是支持/完整性状态，不是零损失，也不能改写成“没有时间信息”。〔`toyoshima_state_sufficiency/protocol.json`:142–149,160–174；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:15–25〕

## 3. 结果应怎样读：支持什么、不支持什么

**[事实]** 三个固定全 cohort 汇总来自 17 只 animal、没有按 loss/risk 删除 animal，按 available neuron within AN→available AN within animal→animal 等权；符号是 `contrast = model−comparator`，负数才表示 BH 误差较低。`H_noP=BH−B1` 的 mean 为 `+0.0034329927346839735`、median `+0.0005603873049494044`、8/17 animals 为负（BH 较低）；`H_vs_Q=BH−BQ` mean `+3.285388244919963e−6`、median `+0.0004003868136902607`、7/17 为负；`BH−B0` mean `+0.0034544291389376537`、median `+0.0011886414291644941`、8/17 为负。无 CI 或 p 值；不能把 `BH≈BQ` 的近零点估计称为等价，也不能把 8/17 当成失败门槛。〔`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md`:45–61；`conditional_results.json`: `$.definitions`, `$.contrasts.H_noP.global`, `$.contrasts.H_vs_Q.global`, `$.contrasts.BH_minus_B0.global`〕

**[事实]** stratum 方向并非一致。state-sufficiency 的 `H_withP=B3−B2`、`H_noP=BH−B1` 与 P contrasts 已按八层列出；例如 AN0-ASER 的 `H_noP` mean 为负，但 median 为正、仅 3/7 unit 为负；加入 H 的另一组 context 不可替代这项 contrast。support-stability 的同一 `H_noP` 数值有相同汇总；leave-one-scoring-contribution-out 中省略 animal 17 会翻转 AN0-ASER mean，省略 animal 12 则使 AN1-ASER mean **由正转负**。这是点估计对样本构成敏感的描述，既不是删动物理由，也不是单只 animal 的否决权。全体研究本来就允许个别 animal 因处理/估计不稳而表现差；不能要求全体 animal、stratum 或神经元都赢。〔`toyoshima_state_sufficiency/RESULTS.zh-CN.md:31–40,47–80`；`toyoshima_support_stability/RESULTS.zh-CN.md:139–159`〕

**[判断]** 固定主比较的点估计没有显示 BH 在该 17-animal cohort 上的总体平均预测误差优势；这是关于此有限预测器/目标/共同域的实质负面信息，不宜只用“OLS 可能有限”把结果搁置。与此同时，它不是“无 memory”、无 conditional information、无可推广动力学或历史与 target 条件独立的证据。主比较应保持为已指定的 `BH−B1`，不能事后靠挑另一对比、单一 neuron/AN、animal 子集、阈值或 metrics 来翻转方向。

**[事实]** BQ 与 BH 的比较已做，不应再把“加一个 `ψ_C²` 对照”说成新实验。BQ 的结果是固定当前 scalar 基函数比较：不同 stratum 的 `Q_noH`/`H_vs_Q` 方向混合；同列数并不等于同有效复杂度。它能挑战“当前关系完全线性”这一特定 finite-basis解释，但不能穷尽所有当前 C 表示，也不产生 H 的信息论增量结论。〔`toyoshima_current_quadratic/RESULTS.zh-CN.md`:26–44,46–59,87–108〕

### 3.1 Bayes-risk 论证的精确边界

令 `C*=(s_C,ψ_C)`，`H*=ψ_H`，`Y*=ψ_F`。在**同一固定 target law**、平方损失下，无限制 Bayes 条件均值预测器的风险满足

\[
R^*(C^*)-R^*(C^*,H^*)
=\mathbb E\!\left[\{\mathbb E[Y^*\mid C^*,H^*]-\mathbb E[Y^*\mid C^*]\}^2\right]\ge 0.
\]

**[数学界限]** 该差值只刻画 H 是否改变 `ψ_F` 的**条件均值**。它不是 `I(Y;H|C)`；差值为 0 也不推出 conditional independence 或零 mutual information：例如 H 可改变条件方差/分布但不改变条件均值，平方损失 Bayes mean 风险仍无降幅。反过来，正降幅只表示这项 target 均值随 H 条件变化，不识别因果、latent memory 或控制律。〔`toyoshima_state_sufficiency/protocol.json`:168–173〕

**[事实与推论分开]** 当前经验对比不是上式的 Bayes risk；它是有限 donor episodes 上拟合的固定 OLS 在 held-out animals 上的 MSE 差。有限估计风险、线性列空间近似、同一模型不同列设计、source→target law 迁移以及 support-conditioned target domain 可使 OOS 方向与 Bayes-risk 单调方向不同。对 BQ/BH 的非嵌套替换，更没有“加信息必不增风险”的嵌套 Bayes 论证。因而不能把经验不改善全归于 estimator 失败；也不能从它反证真实条件信息不存在。〔`toyoshima_state_sufficiency/protocol.json`:168–174〕

## 4. 威胁排序与已有强项

### 4.1 按对科学主张的影响排序

1. **目标/结论层级错配（最重要）。** 当前 F 是一个未来 block scalar summary，报告的是固定 periodic protocol 下对已处理 Y 的 retrospective 条件预测。它没有估计或组合一族 `S_{t+1}=G(S_t,u_t)`，也没有 time-varying/novel input 试验。故“泛化控制动力学”不能由现有 `ψ_F` one-step summary 直接确立。旧控制分析也提醒：固定周期下名义命令与相位/clock 共变，且没有逐帧实际递送浓度；旧 recency error decomposition 还是另一 late-window loss estimand，不是同一 target 或 replication。〔`toyoshima_state_sufficiency/protocol.json`:5,48,199–205；`toyoshima_control_20261029/RESULTS.zh-CN.md`:5–16,104–109；`toyoshima_recency_error_decomposition/RESULTS.zh-CN.md`:7–27,66–73〕

2. **表示压缩定义了“历史信息”的边界。** 每个 block 被压为一个曲率/RMS 标量；H 也只是一项标量。`ψ_F` 是同尺度 block summary，不是 vector trajectory。分析能问的是这个所选 summary 的 conditional mean 是否用得上 H，而不是全信号/任意状态 representation 是否有 memory。P 固定复用且与早期相位、record/neuron/animal trait 共变；H 可能反映真正动态变化，也可能反映周期/慢变量/处理后观测的同一局部标量结构。

3. **episode 很多不等于独立信息足够，且完整支持域有选择条件。** 主要复制单位是 animal，而不是 260 个 episode-neuron 槽位或 65 anchors；滚动窗口还共享 frame。只有 62/76 units 可共同评分，donor eligibility 和 target support 都要求 P/H/C/F 完整，即便某模型不使用 P/H，也在该共同域下条件比较。故结果的直接对象是 complete-estimable domain，而不是所有潜在动物、所有具名轨迹或所有上游信号。每 stratum 只有 6–11 个 scored units；leave-one 方向变化是应呈现的估计敏感性，但不是 veto 或删样本规则。〔`toyoshima_state_sufficiency/protocol.json`:97–99,137–149；`toyoshima_current_quadratic/CARD.zh-CN.md`:69–90；`toyoshima_support_stability/RESULTS.zh-CN.md`:139–153〕

4. **估计误差/输运，而非显著的“模型容量不足”。** B0–B3/BH/BQ 都是很小的有限设计（实际 `p=2–5`，BH/BQ `p=4`），但没有 ridge；source L2 scaling 不是 penalty。每 fold source-observed sign categories 与 column span 来自少量 donor animals/其重复 episodes；rank 通过并不意味着系数稳定或外推可靠。source↔target animal conditional law 可变、加列后 OOS 过拟合或 predictor basis 错设都可能影响风险。support-stability 的 leverage/范围关联是同 cohort 的 post-hoc 小 stratum 描述（每层 6–11），不是预测方差、置信区间或可用来选择/筛除 animal 的判据。〔`toyoshima_state_sufficiency/state_core.py`:247–314；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:23–25；`toyoshima_support_stability/CARD.zh-CN.md`:18–20,31–46；`toyoshima_support_stability/RESULTS.zh-CN.md`:32–47,157–169〕

5. **处理/时钟限制阻断的是因果与在线解释，不应被过度用作所有预测结果的解释。** 记录是已处理 YC2.60 ratio，已知 median/outlier handling、填补、线性去趋势、逐迹线均值/SD 处理；确切 temporal support/边缘规则未证。映射的不变性已经抵消理想仿射 detrend 与正全局尺度；未知 filter/fill/QC、量化和 nominal row clock 与物理输入/递送仍是范围限制，不是需要去 Drive 找 raw movie 的前置条件。〔`toyoshima_observable_state/data_contract/contract.json`:75–85,97–100；`toyoshima_state_sufficiency/CARD.zh-CN.md`:23；`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md`:39–43〕

6. **暴露、比较材料与测量版本不能混为 replication。** 旧 control/E5、当前 literal-float32 arrays、旧 canonical NPZ 的 cohort虽重叠但 estimand、feature、材料与评估不同；报告均已暴露且没有新数据独立复制。技术数值审计通过支持实现/数值重现，不把同队列重复研究变成统计或科学重复。〔`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md`:7–12,45–61；`toyoshima_signal_plausibility_history/CARD.zh-CN.md`:33–41；`toyoshima_control_20261029/RESULTS.zh-CN.md`:11–16；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:80–93〕

### 4.2 已做得扎实的部分

- 整只动物跨 AN 留出，避免同一动物的另一 AN 记录泄露进其 donor；比较间固定来源和共同 mask，source-derived category/scaling 与 exact frame bounds 被显式 pin。〔`toyoshima_state_sufficiency/protocol.json`:84–99,137–158〕
- 模型很小且定义明确：B0 sign baseline、B1 当前连续标量、B2/BH/B3 context competition、BQ 一个固定 current-only basis；没有“更大模型一定更好”的假设。状态模型的精确块映射、rank/status、unsupported reason、nested weights 与输出均可追溯。〔`toyoshima_state_sufficiency/CARD.zh-CN.md`:38–65；`toyoshima_history_ablation/CARD.zh-CN.md`:9–21,38–53〕
- 不按 loss/risk、视觉尖峰或单只 animal 排除；62 scored/14 unsupported 明确区分。信号审图事前不访问 model loss；65 条 present trace 在静态图上大体连续、有变化，但观察到的局部尖峰仅描述、不排除。〔`toyoshima_signal_plausibility_history/review/visual_review.json`:2–5,14–27,45–50；`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md`:29–43〕
- 独立 Fraction/QR 数值路径对 state-sufficiency、BH、BQ 的数值结果核对通过；这是计算正确性/可复现性优势，不是因果或 latent-state 证据。〔`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:80–88；`toyoshima_history_ablation/RESULTS.zh-CN.md`:1–7；`toyoshima_current_quadratic/RESULTS.zh-CN.md`:7–22〕

## 5. 竞争解释与最小判别路径（全账本交叉核对后定序；操作卡见最终文件）

至少两类解释在当前结果下都真实开放，不能预先把哪一方当作默认：

- **操作尺度上确实几乎没有 H 对条件均值的额外信息/可用预测效用。** 这是重要 rival，不应被“有限 estimator”反射性地免疫掉。若在所固定目标与目标域中，`E[ψ_F|C*,H*]` 的均值与 `E[ψ_F|C*]` 很接近，理想平方损失改善也会小；即使如此仍不能称为 H 与未来完整分布独立。
- **当前一维 C 表示损失了能替代/压过 H 的信号。** BQ 检验的是同一个 `ψ_C` 标量上的一项确定性平方基，不是增加 C block 的观测信息或多尺度 shape；它不能排除别的 C summary/state representation 更合适。若下一问题是“当前状态够不够”，可能应先讨论扩充 C 表示，而不是继续在同一 scalar 上扫 basis。
- **H 的有限 OOS 表现受到有限 donor/animal 变异或 source→target 输运影响。** 这是有限 OLS 的实际风险；但不能仅凭此把每个非改善都解释成训练不足。
- **H/P 充当处理后 observation/固定时序/稳定 record trait 的代理，而非可复用的动态状态。** 这与 cross-animal 预测提升可以并存；提升不等于 latent memory 或因果机制。

**[账本后的最小判别路径]** 当前 BH/B1/BQ 已覆盖固定 scalar 目标下的窄历史/当前对照。既不再重复同一 loss，也不据此停止所有本 cohort 探索。具体执行顺序及冻结条件见 [`NEXT_EXPERIMENTS.zh-CN.md`](NEXT_EXPERIMENTS.zh-CN.md)：

1. 先以 source-only shrinkage 对 B1/BH/BQ 检验当前无惩罚 WLS 的有限估计/外推解释；保持旧 OLS primary 不变。新比较是同 cohort 诊断，不是 independent replication。
2. 再只加事前固定的一对局部仿射/正尺度不变 C-frame shape summaries，与同一 `ψ_H` 做 2×2 对照；不扫描新频率/窗口，不把 `C²` 或 `a_HC` 当作新候选。
3. 然后以明示的新 estimand 做 non-overlap local-invariant state 的 grouped animal-transfer 和 affine multi-step predictor check。用现有 processed frames即可，但其输出仍是有限 retrospective state prediction，不识别 `u` 的因果控制律。

这一路径不要求新 raw movie 或独立队列来启动。没有 independent cohort 的含义是不能称独立复制，而不是不能对同 cohort 的新估计器、表示或 task 取得有界的 within-cohort 诊断；同样，负结果不得触发无上限继续搜 H。

**局部 oracle 可行性：** 不能把现有 anchors 当作 within-animal dense-time oracle。每 record 只有 1–11 个 anchors；不少记录/动物层只有 1–4 个，且 H/C/F frame support 重叠。按 3–5 列在每只 animal 内拟合、或把滑动的共享 frame 窗口当成独立样本，会把极少的独立 transitions 虚增成伪重复；对每只 animal 的三条 episodes “拟合 oracle”尤其不可辩护。若未来希望 dense-time/local oracle，必须明示为一个**新操作性任务**：定义更密的状态/target、时间阻塞与训练—测试隔离，且检验共享窗口/处理支持；不是现有 anchor 合同的简单重排。〔`toyoshima_state_sufficiency/source_plan.json`:167–213；`toyoshima_state_sufficiency/protocol.json`:94–99,137–149；`toyoshima_state_sufficiency/RESULTS.zh-CN.md`:15–25〕

## 6. 四视角审议（模拟分析透镜，不是四位人类专家）

### Architect（结构优先）
**立场：** 目前的数学对象是标量 block-response predictor，不能把它直接叫作 generalizable control dynamics。应先决定是要预测这个可观测 scalar，还是构造可组合的状态转移对象。
**风险：** 改成“多尺度/可组合状态”会改变问题、target 与样本单位；不能把新问题包装成现有 H_noP 的修补。
**与 Empiricist 的分歧：** Architect 想先重新界定状态对象；Empiricist 认为已固定 scalar primary 的点估计必须先被如实面对，而不能靠改状态定义软化。

### Empiricist（证据优先）
**立场：** 同 cohort 固定 `BH−B1` mean/median 均为正、仅 8/17 animal 的 paired difference 为负，当前证据没有显示整体 BH 平均误差优势；同时保留 AN0-ASER 等分层的负均值作为描述，不换 primary。
**风险：** 把 207 correlated episodes 当作大样本或把某一 stratum 的负均值当作总体结论；反过来把 leave-one 翻转当作剔除个体的理由。
**与 Contrarian 的分歧：** Empiricist 主张把“无净点估计优势”当作对当前预测目标的重要结果；Contrarian 提醒这不是支持无条件信息/无记忆，也不是足以裁决全部输入表示。

### Contrarian（反向质询）
**立场：** “历史有益”可能是处理后 H proxy 了周期结构、慢变/record trait 或当前 scalar 的不足；同样，“H 无用”也可能仅限这个三周期 normalized-curvature 目标与无惩罚线性拟合。两个方向都容易被故事化。
**风险：** 为避免把不显著当作无效，研究者可能让每次结果都成为新 representation 的借口；或为简化而把一次有限 OLS 失利写成没有 conditional history。
**与 Pragmatist 的分歧：** Contrarian 希望保留真实“当前 H 确实少有可用信息”的 rival；Pragmatist 不希望现阶段再开 basis 菜单，避免同 cohort 继续解释性挖掘。

### Pragmatist（约束/可执行性优先）
**立场：** 不要求原始电影或更大模型才能承认已有 processed-signal 结果；但也不重复同数据同目标的既有比较。新的、事先锁定的估计器与表示诊断可给出 within-cohort 信息，随后再以新 operational state-transition task 对齐“控制动力学”目标；都不能叫独立复制。
**风险：** 过度收窄可能让研究与“控制动力学”的长程目的脱节；但在现有 1–11 个高度重叠 anchors 下，局部 oracle/多参数 within-animal model 没有可信信息量。
**与 Architect 的分歧：** Pragmatist 主张暂不重构状态对象，除非账本显示值得；Architect 认为若控制动力学仍是首要目标，迟早要把状态/转移定义改为可组合对象。

### Synthesis
**交集：** 保持现有 primary、所有动物与既定评分域；把模型误差、条件信息与动力学机制分别陈述；不以视觉审阅、rank 或数值复现冒充生理验证。
**核心张力：** 当前 scalar 任务是否已经是用户要的可迁移控制相关预测，还是它把足够丰富的 C/H transition 压缩得过头？继续在同一 scalar 上加基函数不解决这个层级问题；而直接改成 state-transition 则会换 estimand。
**交叉核对后的优先级：** 最小同 target shrinkage → 一组新 C-frame shape × H/no-H 对照 → non-overlap local-invariant observable state 的动物迁移/多步 affine 预测。前两步解释旧 `ψ_F` 任务；第三步改 estimand，直接朝主目标前进，但不是已识别的因果控制律。该顺序与具体失败分支见 [`NEXT_EXPERIMENTS.zh-CN.md`](NEXT_EXPERIMENTS.zh-CN.md)。
**置信度：** 当前 task、结果方向、估计/因果边界和既有比较清单为高；对新表示与 transition family 的预测效用不作结果预言，卡片只冻结可证伪候选。
**目标边界：** 项目目标已明确为 generalizable control dynamics，不再要求用户在 scalar predictor 与 control object 间二选一。旧 `ψ_F` 是已完成的诊断 estimand；新 state family 是有限桥接检验，不把 shape regression 当最终研究终点。

## 7. 全 19 家族账本核对后的闭环

1. 账本显示同一来源队列的重叠重切分/换目标/换估计器，加上一项合成机制家族与命令/设计/技术复核；不是 19 个独立神经实验，也没有可作为同 primary 独立复现的新队列。早期任务内正收益仍保留，不能被当前 BH 结果抹掉。
2. 当前固定 `H_noP=BH−B1` 仍是旧 scalar primary；绝不依当前方向换成 `H_vs_Q`、单一 stratum、动物子集或别的 loss summary。
3. 新任务已按“估计器 → 真正新 C 信息 → 新 state-family task”定序；C²、binary kernels、方向 kernel composition、AR/within-vs-transfer 等已做过，不作为新卡重提。
4. 在无新 acquisition 的当前约束下，仍可用现有 processed traces 做预先定义的新同 cohort 诊断；无 raw movie 不是 prediction gate。新 task 不能识别未测 physical input/causal control，只能给有界的观测动力学证据。

**审计完结范围：** 本文件、[`CRITIQUE.zh-CN.md`](CRITIQUE.zh-CN.md) 与 [`NEXT_EXPERIMENTS.zh-CN.md`](NEXT_EXPERIMENTS.zh-CN.md) 已完成；本轮没有新模型拟合、信号提取、测试或新数据采集。
