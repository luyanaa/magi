# Toyoshima 状态充分性与上下文竞争

## 冻结范围与状态

本卡的 Gate 1 design review 已由 Audit 闭合；此版仅作 Parent 要求的最后措辞消歧，供 Parent 对最终 pin 作一致性/SHA closure。Parent final closure 与 Gate 2 execution GO 仍未授权。**本卡不是信号数值提取或 producer 运行许可**；当前只写设计与 metadata，旧 source sensitivity 等结果仅作动机，不搬用旧 J、score、feature 或模型结果，也不跨卡比较。本队列已暴露，不能称盲法预注册或独立复现。

唯一目标是指定 processed-signal observable state 的**回顾性连续目标条件预测**：在同 AN、literal neuron、animal-held-out 的外层折中，当前三周期块的 sign 及预先限定的本地 shape/context 是否能预测同一记录随后三周期块的连续 local-shape 值；早期块和 anchor-local history 是两个竞争 context。问题不等同于 latent neural state 的充分性或真实 memory。

## 信号映射与单块 observable map

只允许使用 source plan 指定的当前 configured processed float32 `Y[channel,frame]` 与同记录 `calcium_ids/{id}.txt`。literal line `r` 精确映射到 `Y[r,:]`；不 strip、alias、canonical-ID 转换或跨记录推断身份。块内任一 frame 非有限、literal label 不存在、或 `s_B²=0`，该 episode 的相应块状态明确为 unsupported；不取 finite 子集、不补值、不设 epsilon。

对任意一个恰有三完整周期的块 B，周期 i 的整数半开 frame support 是 `[l_i,u_i)`，帧数 `n_i=u_i-l_i`，实际支持中心 `c_i=(l_i+u_i-1)/2`。将每个 stored float32 逐个解释为精确 binary rational：

- `m_i = (1/n_i) Σ_{t=l_i}^{u_i-1} Y_t`（exact Fraction）；
- `Bvec = (c_3-c_2, c_1-c_3, c_2-c_1)`；
- `Ũ_B = [Σ_i Bvec_i m_i] / [Σ_i |Bvec_i|]`（exact Fraction）；
- 在 B 的全部 `n_B` frames 上，以该块自己的 integer frame index `t` 对 `[1,t]` 做 exact-rational OLS，令 `r_t=Y_t-a_B-b_B t`，`s_B²=(1/n_B)Σ_t r_t²`（exact Fraction；分母是 RMS 的 frame count，不是自由度修正）；
- `ψ_B=Ũ_B/√s_B²`。保存 `Ũ_B` 与 `s_B²` 的 exact 分数串；拟合使用的 `ψ_B` 是由这些 exact 数按 Python binary64 转换与 binary64 square-root/division 得到的 float64。符号完全由 exact `sign(Ũ_B)` 决定，不从浮点 `ψ_B` 阈值推断。

同一定义分别用于 `P/H/C/F`，各块使用自己的 `s_B`，不共享 prefix 或跨块分母。`F` 的 `ψ_F` 是连续 response；F 块自己的 `s_F` normalization 只用于定义 response label，是 target-label transform，**不是预测器 lookahead**；它不进入 predictor，也不作为其他块的分母。`F` 的值/scale/sign 均不进入 predictor，仅保留 response 与描述性 sign 标签。`s_B²=0`、缺 label 或任一有限性/完整周期支持失败均保留具体 unsupported 状态；没有 epsilon、imputation、finite-subset mean 或 silent fallback。

该 map 对 `Y'_t=a+b t+cY_t`、`c>0` 严格不变；因此已知 whole-trace linear detrend 的 affine-in-frame 分量与 full-trace mean/SD 的正全局尺度若按文档精确作用，均在 `ψ_B` 中代数抵消。虽记录的这些全序列系数使用未来样本，映射输出不依赖它们造成的该仿射/尺度变化，不能把它们当作残留 predictor dependence；保留它们作为 pipeline provenance。该不变量不撤销未知 median/filter/fill/QC temporal support、边缘规则、非仿射处理或 float32 量化，也不恢复 absolute level、幅度或 raw-F amplitude。没有实测物理递送时钟，结论只限 processed-observation retrospective prediction，不是 online/causal forecast。

## 完整周期几何

所有帧边界从 source plan pin 的 full-precision JSON `first_frame=f0`、`half_period_frames=h` 转 Python IEEE-754 binary64 后，按既有 `math.floor` 运算顺序计算：

- `N=math.floor((frames-f0)/(2*h))`; `b(k)=math.floor(f0+2*k*h)`; 中间运算均为 binary64，cycle `[k,k+1)` 对应 integer frame bounds `[b(k),b(k+1))`。
- 固定 early proxy `P=[0,3)`；未使用 guard `[3,4)`。
- 对每条记录 `j=0,…,N−13`（含端点），`H=[4+j,7+j)`、`C=[7+j,10+j)`、`F=[10+j,13+j)`；每个 block 恰为三个完整周期。
- 每条记录的每个 P/guard/H/C/F block 与各 cycle 的实际 integer frame bounds 都列在 `source_plan.json`；source plan 同时核对旧 window plan 中每个完整 calibration/assessment/guard cycle interval 的 frame bounds。禁止从 rounded manifest clock 重建、用 epsilon 调边界或重用旧窗口输出。

单一 anchor 内 `P/guard/H/C/F` 支持互不重叠，H/C/F 按时间相接，C→F 为 3-cycle lag。不同 j 的 anchor 可共享帧；P 对同一记录所有 anchors 固定共享，滚动 H/C/F 也可能重叠。故 anchor 是嵌套观测而非独立记录；下述 source/target 权重显式在动物、记录、anchor 层级等权，不能把共享帧复制成独立重复。该几何和目标与历史 direction card 的 anchor/gap/outcome/score 均不同。

跨-anchor 的精确时序重用：`F_j=[10+j,13+j)` 与后续 `C_{j+3}` 完全相同，也与索引存在时的 `H_{j+6}` 完全相同；同一 block map 因此给出同一值。它只可作为该后续 anchor 预测其**自身** F 的过去 C/H 输入；`F_j` 永不作为 anchor j 自身的 predictor。该预声明重用造成嵌套依赖而非独立复制，按既定 animal→record→anchor 权重处理。

## 四个预定模型

每个 source fold 仅从 eligible source rows 观察到的 `s_C=sign(Ũ_C)` 类别集合建立 K 列 saturated one-hot（类别次序固定为 `-1,0,+1` 的存在子集）；不加 intercept。各 episode 的 `ψ_C`、`ψ_P`、`ψ_H` 都来自该 episode 自己的 block。模型嵌套为：

- `B0`: `onehot(s_C)`，维数 K；
- `B1`: `B0 + ψ_C`，维数 K+1；
- `B2`: `B1 + ψ_P`，维数 K+2；
- `B3`: `B2 + ψ_H`，维数 K+3。

目标当前 sign 不在该 outer fold 的 source sign 类别集合时，四个模型全部为 `undefined_source_sign_category`。B0 的 one-hot 不多加 intercept；不平滑、不借 target sign 合并 source 类别、不回退。B1/B2/B3 用同一 source rows、同一 weights、同一 `ψ_F` outcome。不同模型列空间/系数若只是可逆基底变换会给相同拟合值；新列若在已包含列空间内则该模型 rank deficient，而非“无 memory”证据。

## 外层留出、完整支持与等权规则

分析分层固定为 `AN × literal neuron`（8 strata）。目标单位是 `animal×AN×neuron`；整个 target animal 的全部 primary20 records 跨 AN 都不进入该 fold 的任何 donor/context 候选。Donors 来自匹配 AN/neuron 的其他动物。某 donor animal 只有在该 AN/neuron 下所有 expected records、所有该记录 anchors 的 P/H/C/F label 与 full-finite、positive-scale 支持均完整时才 eligible；否则整只 source animal 排除并保留原因。

每个 source episode 是 `record×anchor×literal-neuron`。对一个 fold，令 D 为 eligible source animals 数，`R_a` 为 source animal a 在该 AN 的 expected records 数，`J_r=N_r−12` 为 record r 的 anchor 数，则权重是精确有理数 `Fraction(1,D*R_a*J_r)`，exact 分子/分母进入 provenance，转 float64 一次后用于 OLS。每只 donor animal 总权重精确为 `1/D`，再在该动物 records 与每条记录 anchors 内等权。此为指定的层级 estimand 权重，不是 inverse-variance/precision 权重；没有噪声方差估计。source sign categories 与 feature scaling 都只用这些 eligible source rows。

目标共同可估域命名为 **complete-estimable domain**，避免误称科学支持：目标单位只有在其全部 expected records/anchors 都有 P/H/C/F 完整支持、当前 sign 在 source 出现、且四模型都能满秩估计/预测时才进入四模型共同评分域。unit 内目标 anchor episode 的精确权重为 `Fraction(1,R_u*J_r)`，即先在每条记录 anchors 等权、再按该单位 expected records 等权；exact 权重进 provenance，转 float64 后计算 loss。分层结果保留 expected/defined/unsupported 单位数，stratum 内 animal×AN×neuron units 等权。此为层级 estimand 权重，不是 inverse-variance/precision 权重或观测噪声精度。score 不参与选择 mask；任何 unsupported/rank-deficient 状态都逐原因保留，不按分数删 query。Complete-estimable domain 仅描述计算可估，并非外部科学可支持或 iid 样本域。

## Float64 加权 OLS 与评估

source-only 对每列以正的 weighted L2 norm 缩放：`d_k=√(Σ_e w_e X_{e,k}²)`，`X_scaled[:,k]=X[:,k]/d_k`；不中心化、不增删 span。Target 用相同 source `d_k`。`d_k=0` 为 `source_zero_norm/rank_deficient`。令 `A=diag(√w)X_scaled`、`b=diag(√w)y`，n 为该 fold 的 eligible source episode 行数、p 为模型声明列数、`eps64` 为 binary64 machine epsilon。用 A 的 float64 singular values `σ` 定义 `τ=eps64*max(n,p)*σ_max`、`rank=count(σ>τ)`；只有 rank=p 时求唯一的 full-column-rank weighted OLS 解。rank<p 时该 model/fold undefined；不使用 rank-deficient minimum-norm、ridge、阈值调节或 fallback。名义残差自由度报告 `n−rank`，只是名义 df，不是独立样本 df、估计噪声方差或置信区间/预测不确定性基础。

按完整共同域定义 episode float64 squared error `(ψ_F−ψhat_F,m)²`，unit loss 先在每条记录内对 anchors 等权平均，再对 animal×AN 的 expected records 等权平均。对每个 `AN×neuron` stratum，在 common complete-estimable target units `U_s` 上 primary paired estimand 是 `\barΔ_{q,s}=|U_s|^{-1}Σ_{u∈U_s}Δ_{q,u}`（`q∈{C,P,H}`），每个 animal×AN×neuron unit 等权；保留 unit-level B0–B3 losses 与 increments，unit-increment median、range 和正/零/负计数为 secondary descriptive summaries。无 p 值、CI、bootstrap、全层汇总、global winner 或自动科学接受门槛。

诊断逐 fold/model 报 K、p、source/target episode rows、distinct donor animals、rank/singular values/τ/nominal `n−rank`；另按 source-observed sign category 报 episode row count、eligible source weight 的 exact Fraction 总量、以及实际贡献的 distinct donor animals，不设阈值。连续 predictors 与 `ψ_F` 的 source/target ranges、target-weighted population variance、source-weighted query leverage `q*ᵀ(AᵀA)⁻¹q*` 同报；target 超 source range 标 `extrapolation`，不删除。对 stratum common target episode set，数学定义的 `ψ_F` exact-constant 当且仅当所有 `(sign(Ũ_F),Ũ_F²/s_F²)` exact pairs 完全相同（在 float64 转换前比较，支持要求 `s_F²>0`，ratio 是 exact Fraction）；不设 tolerance 或 near-constant cutoff。常数 flag 仅描述；variance、leverage 与 nominal df 都不是噪声估计或 CI/预测不确定性。一个 sign target 不能替代连续 shape outcome。

Numerical audit：连续 float64 quantities 用 abs/rel tolerance `1e−10`；frame bounds、literal IDs/行、exact Fraction strings、weights、membership、statuses、模型列集合必须精确相等。只审有含义的字段/集合关系，不将序列化顺序当作无意义验收条件。

## 三项候选预言、对手解释与判别边界

比较均在同一 complete-estimable 共同域、每个 `AN×neuron` 分层报告；`Δ_{q,u}<0` 表示指定有限 source-fit OLS estimator 对该 held-out unit 的 MSE 较低，primary result 为分层等 unit 均值 `\barΔ_{q,s}`。若 `\barΔ_{q,s}≥0`，只与预注册的该有限估计器 primary-mean 预测不相容，不推广为无时间依赖或无信息。exact-constant `ψ_F` 仅标 descriptive，保持共同 scoring domain/score 不变；无完整 target units、source sign 类别缺失、no donor、block label/finite/positive-scale 失败、rank deficiency 或过少可估域按具体状态报告，不把它们当反证。
平方损失下的 Bayes-risk 性质需与本实验的估计器风险分开：在同一个固定 target 联合分布、无限制 Bayes conditional-mean predictors 且信息集嵌套时，`E[(Y−E[Y|X,Z])²] ≤ E[(Y−E[Y|X])²]`。本卡的 primary `\barΔ_{q,s}` 却是有限 source rows 上拟合的固定有限维 OLS、在 held-out animal 上实现的均值误差；有限估计误差、线性族错设或 source→target 条件律/预处理分布位移都可产生 `\barΔ_{q,s}≥0`，即使新增 context 含有信息。因此非改善不能反驳 Bayes-risk 单调性或 underlying conditional information；本实验只检验三个已限定的 OLS held-out primary-mean 预言。

| 候选解释（待挑战） | 预先指定的 finite-OLS held-out 预测 | 只对该估计器预言不相容（不是信息反证） | Indeterminate 情形 / 对手解释 |
|---|---|---|---|
| Shape quantification：当前 sign 丢弃了 C block 的连续 local-shape 信息 | `B1` 相对 `B0` 对 held-out continuous `ψ_F` 降低 unit-weighted squared error | `\barΔ_{C,s}≥0` | exact-constant target `ψ_F` 与低方差仅作描述、无 cutoff，且不改变共同 scoring domain/score；只有无完整域、source sign 缺失、support 或 rank failure 等才为 indeterminate；正收益仍可能是观测 proxy，不表示 latent state 充分 |
| Early proxy：早期 P block 给 sign+当前形状额外预测信息 | `B2` 相对 `B1` 降低同一 target squared error | `\barΔ_{P,s}≥0` | exact-constant/低方差 target 仅描述、无 gate；P 固定复用并可能是稳定 animal/record/neuron trait、早期共同刺激相位或未知 preprocessing proxy；缺支持/rank 时 indeterminate |
| Local history：anchor-local H 在 early/current context 之外有增量预测信息 | `B3` 相对 `B2` 降低同一 target squared error | `\barΔ_{H,s}≥0` | exact-constant/低方差 target 仅描述、无 gate；共享相邻帧/未知 preprocessing、固定周期共同时间结构或慢变量可产生表观增益；跨-anchor dependence、缺支持或 rank failure 才为 indeterminate |

主要 rivals：名义周期/phase 的共同驱动、自相关/慢变化/未观测混合、animal/neuron/record 稳定差异、source→target law shift、剩余未知的非仿射 filter/fill/QC temporal support、边缘规则与量化。已知 affine/global-scale 变换已被 map 代数抵消，不列为残留预测依赖。若新列与既有 one-hot/shape 列严格共线，设计矩阵 rank deficiency；如果连续值在 target 超过 source range，只记录 extrapolation，不外推为已验证的状态 law。

结构性解释边界：可逆线性基底变化保持同一预测列空间；若不限定 observation/dynamics family，隐藏状态坐标变换可保持同一观测律，不能识别唯一 latent `F`。即使一个新增 context 降低 held-out MSE，也只说明指定 processed-observation finite-OLS prediction 改善；不识别 Bayes conditional information、因果增益、刺激控制、时间齐次 Markov closure、半群关系或唯一 memory mechanism。没有改善或 unsupported query 也不能证明“无 memory”。已知 affine detrend/正全局尺度被 `ψ` 抵消；remaining unknown non-invariant filter/fill/QC temporal support/edge handling/quantization 与无实测物理时钟仍限制解释，故 claim ceiling 为 retrospective processed-observation prediction，不是 online/causal/physical-response forecast。

## 本轮文件与下一 gate

- Source-only metadata：`experiments/toyoshima_state_sufficiency/source_plan.json`（记录当前 input paths/hashes、真实 literal row、expected repeats、full-precision cycle geometry 和实际 integer P/guard/H/C/F bounds）。
- Canonical numeric/workflow contract：`experiments/toyoshima_state_sufficiency/protocol.json`。
- 此 CARD、protocol 与 source plan 的 Audit Gate 1 design review 已闭合；本轮措辞-only pin refresh 待 Parent 一致性/SHA closure。尚无 producer、test、feature、outcome、score 或未来结果 hash；Gate 2 实现/提取仍须 Parent 单独 GO，之后再做独立数值隔离审计及 Gate 3 解释/复现。
