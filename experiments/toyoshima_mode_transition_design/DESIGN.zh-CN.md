# Toyoshima 连续共同面板模式转移设计

_FROZEN：metadata-only 设计已按独立审查结果冻结；冻结仅覆盖本文件可审查的观测、模型与评分方案，不代表科学验收、模型效果或 response execution。_

---

## 📋 问题与主张边界

本卡检验一个有限的回顾性预测问题：在同一 `AN` 条件内，已处理 ratio 所形成的当前连续共同神经模式，是否能在留出物理动物上改善对紧接下一个名义 10 秒窗口联合模式分布的预测，超出 source-only 的 record-prefix 背景观察器及共同名义相位/时间上下文。

观测量是现存 `calcium/{sample_id}.npy` 中的已处理 YFP/CFP ratio；只按 literal label 映射通道，并对既定窗内的原值取算术均值。`Z∈R²` 是两个窗均值构成的连续向量；“模式”仅指该二通道窗均值的联合分布，丢弃窗内先后次序与快速瞬态，不是电压、潜在状态、原始 YFP/CFP、wholebrain 状态或离散生物 regime。

即便结果支持 `Mt`，结论也限于**同一已暴露队列中的 processed-observable 回顾性预测关联**。上游逐 trace 全时段去趋势与标准化、未知 median/fill/filter 时间支持，以及未测量的命令时钟与鼻尖浓度，使有限正向时间顺序不能证明在线可预测、真实输入因果控制律、Markov 机制或生物噪声来源。名义相位和时间共同进入预测上下文；它们与交替刺激绑定，不能解释为独立盐效应。

```mermaid
flowchart LR
    accTitle: Mode Prediction Workflow
    accDescr: Metadata fixes the joint panel and window geometry, nested animal-held-out source fits create background and conditional densities, and proper scores aggregate at the physical-animal level.

    panel([📋 Fix joint panel]) --> windows[⚙️ Build 10-second windows]
    windows --> folds[🔒 Hold out animals]
    folds --> observer[⚙️ Cross-fit source G]
    observer --> densities[📊 Fit Mb Mt P densities]
    densities --> score[📊 Score next-window density]
    score --> animals[👥 Average by animal]
```

## 🧭 固定队列、共同面板与观测算子

固定 primary20 为 20 records、17 physical animals、19 个 `animal×AN` units；按 exact stored label strings 读取，不按通道行号猜身份。共同面板由纯 metadata 两步确定：

1. 对每个 `animal×AN` unit，先将其所有 records 的 literal labels 作并集，再对 19 个 unit 并集取交集，得到 `[RIMR, RMED]`。inventory 中按 physical-animal-any-record 汇总的较宽集合另含 `RID, RMDVR`，不替代 unit-level 规则。
2. 对该候选面板逐 unit 验证至少有**一个同一 record**同时含全部 labels；`[RIMR, RMED]` 在全部 19 个 units 都有同 record 支持，且为最大 joint-support panel。joint panel 出现在 19/20 records、17/17 animals、19/19 `animal×AN` units。不能跨 record 拼接通道、补零或用完整 4-sensor panel 把队列缩成 9 animals。

`RMED` 在 20/20 records；`RIMR` 在 19/20，唯一缺失是 record `24`。因此 record `24` 固定记为 `unsupported_joint_panel_missing_RIMR`，不生成该 record 的模式或分数；animal `23` / `AN0` 的 record `23` 仍保留并支持该 unit，不因 expected repeat `24` 缺失而删掉、补零或按两条记录稀释 record `23` 的权重。该规则保留全 17 animals 与 19 个 `animal×AN` slots。

`AN0` 与 `AN1` 分开训练，分别有 11/11 与 8/8 joint-panel eligible records/animals。对每 record 令 `P_r=half_period_frames`（半周期而非 fullcycle），以 source-plan/manifest 中精确值转换为 Python binary64 `float`。完整周期数与窗边界的唯一规范计算如下；每个边界独立计算，不累计窗长、不用 rounded fps，也不以代数重排的表达式替换（避免 floor 前的 1 ULP 差异）：

```python
N_r = math.floor((float(frames_r) - float(first_frame_r)) / (2.0 * float(P_r)))
L_r = 6 * (N_r - 4)
a_rj = math.floor(float(first_frame_r) + ((24 + j) * float(P_r)) / 3.0)  # j=0,...,L_r
```

域为完整 nominal full cycles `k=4,…,N_r−1`；`a_rj` 是从 cycle 4 起算的第 `j` 个窗边界。

窗口 `j` 是半开帧区间 `[a_{r,j},a_{r,j+1})`。每个记录都按自己的 exact boundary 定义，不用统一帧数，也不重建 rounded-fps 边界。固定观测为

\[
Z_{r,j}=\left(\operatorname{mean}Y_{r,\mathrm{RIMR},[a_j,a_{j+1})},
                 \operatorname{mean}Y_{r,\mathrm{RMED},[a_j,a_{j+1})}\right)\in\mathbb R^2.
\]

不再滤波、趋势移除、插补、PCA、学习码本或按响应选 basis。空窗/非有限输入不桥接、不填补。10 秒是预先选定的采样几何，不是已知生理时间常数。

**Warmup 与 target：** 从 cycle 4 开始的前 6 个完整 10 秒窗只作可观察 prefix。`j=5` 是第一 prediction origin，观测 prefix 为 `Z_0,…,Z_5`（`n=6`），target 为紧接的完整 `Z_6`；之后所有 `j=5,…,L_r−2` 均预测 `Z_{j+1}`。起点为 current window 结束，target 是无 frame 重叠的紧邻后一个 10 秒区间均值，不是瞬时值；名义步长/target support 为一个 10 秒窗。只用 cycle 4 到最后一个完整 cycle，不使用 prestim 或不完整尾窗。全 19 个有 joint panel 的 records 共预期 1,176 个 target windows；record `24` 的账本几何是 60 个观测窗、54 个预测机会，但因 panel 缺失不产生可评分 target rows。

target phase 使用 target 窗口中心在固定六窗 full-cycle 中的位置：`θ_q=2π((q+0.5) mod 6)/6`，`p_q=(sin θ_q, cos θ_q)`；`q=j+1` 是相对 cycle 4 起点的窗口序号。elapsed cycle 为 `t_q=(q+0.5)/6`，它是相对 cycle-4-domain 的 nominal time，不是 acquisition 绝对时间。AN0 的 nominal `stimfirst` 有 30 s 与 630 s 两种；该相位/clock 不能拆开刺激相位、绝对时程与可能的处理历史，不识别独立输入效应。

## 🧮 共用背景观察器与预测分布

每个外层/内层 `AN` source fold 均以 source records 的 2D `Z` 序列估计工作背景观察器 `G`。它沿用 exchangeable random-intercept 的有限二阶矩 BLP 几何，不把分量解释成稳定生物 trait 或物理噪声。设 source animal 数为 `D_s`，animal `a` 的 available joint-panel source records 数为 `R_a`，record weight `w_r=1/(D_s R_a)`；每条 record 的完整 cycle-4-onward states 等权。对 record mean `m_r` 与 within-record 样本协方差，计算

\[
\mu=\sum_rw_rm_r,\quad
W=\sum_rw_r\frac{1}{L_r-1}\sum_j(Z_{rj}-m_r)(Z_{rj}-m_r)^T,
\]
\[
V=\sum_rw_r(m_r-\mu)(m_r-\mu)^T,\quad q=\sum_rw_r/L_r,\quad
B_{raw}=V-qW,\quad B=\operatorname{PSDclip}(B_{raw}).
\]

對 prefix `Z_0,…,Z_j`，`m_{0:j}=(j+1)^{-1}\sum_{v=0}^j Z_v`，令 `n=j+1`、`C_n=B+W/n`，則 target background point observer 為

\[
g_{r,j}=\mu+B C_n^+(m_{0:j}-\mu).
\]

`B_raw` 的负特征值按固定 PSD 投影截为 0；`W`、`C_n` 只允许既定浮点 roundoff；使用对称 `C_n^+`，`B=0` 或 null-space 时回到 `μ`，不加 jitter、不删除维度、不换协方差族。固定容差沿用旧 `background.py`：`64·eps64·max(1,||A||₂)` 检查 PSD，`C_n^+` 只保留大于 `3·eps64·λmax(C_n)` 的正特征值。这个 `g` 是输入特征/背景点观察器，不是密度预测；旧 G 的点预测不会被冒充为概率结果。

重要限定：`G`/`g_j` 只是以 source-only exchangeable moments 构造的 joint-2D prefix-mean/random-intercept 工作观察器；它不估计或控制每 record 的专属 variance、slow volatility、measurement error 或 preprocessing 差异，也不积分这些背景的不确定性。`Mb` 是该有限 prefix background 的条件密度，不等于“所有 record 背景已控制”。

定义当前观测相对共同 prefix 背景点观察器的当前偏差 `d_{r,j}=Z_{r,j}-g_{r,j}`。由于 `g_{r,j}` 的 prefix mean 包含当前 `Z_{r,j}`，`d` 不是 past-only innovation，也不保证独立、正交或白噪声。两个主模型使用完全相同 target、`g`、target phase 与 elapsed-cycle context：

| Predictor | Input `X` | Role |
|---|---|---|
| `Mb_background` | `[g_{r,j}, p_{j+1}, t_{j+1}] ∈ R^5` | record-prefix 背景及名义相位/时间条件分布 |
| `Mt_mode` | `[g_{r,j}, p_{j+1}, t_{j+1}, d_{r,j}] ∈ R^7` | 在同一背景上加入当前连续模式偏差的条件转移分布 |

两者都以 `Y=Z_{r,j+1}∈R²` 为 target，并分别拟合同一个固定 **K=2 conditional joint-Gaussian-mixture** family；不按效果选择 K，不解释两个 mixture components 为两个生物模式。给定 source-fitted joint GMM 的 `(X,Y)` 均值/协方差分块，输出密度按高斯条件分布公式求每个 component 的 `Y|X` 均值/协方差，并用 `π_k φ(X|k)/Σ_l π_l φ(X|l)` 更新混合权重。每个分量的 conditional covariance `V_k` 对 `X` 固定；输入变化经 mixture weights 与 component means 改变整体条件分布的均值、协方差/shape。该 family 不含 component-level heteroscedastic covariance。解析条件密度是给定 fitted `G`、scalers 与 mixture parameters 的 plug-in conditional density；不积分 observer/参数不确定性，也不等同真实无条件 future law。

作为唯一额外预测参照，`P_persistence` 使用同一 `G`、相位/clock、K=2 mixture density 与 raw coordinates，但将当前偏差限制为 `ρ d_j`：

\[
Z_{j+1}=g_j+\rho d_j+e_j,\qquad \rho\in\{0,0.25,0.5,0.75,1\},
\]

其中 `e_j` 的 K=2 conditional joint-GMM density 条件于 `[g_j,p_{j+1},t_{j+1}]`。`ρ` 与 covariance shrinkage 只用 source-animal inner CV 选择。`P` 是 source-calibrated dynamic persistence comparator，不是静态 null；不胜 `P` 不能否定 dynamics，也不是 `Mt` 的科学 gate。

## 🔁 Source-only 训练、交叉拟合与估计

外层按 physical animal leave-one-out。目标 physical animal 的所有 records 和两个 `AN` 都从全部对应 source folds 排除；按 `AN` 分开拟合，不能从另一 AN 借回同一目标动物。目标只允许用已见 prefix 形成 `g_j,d_j` 和固定名义 context；目标参数、scaler、shrinkage、mixture 或模型选择均不拟合。

source transition 权重为 `w_{a,r,j}=1/(D_s R_a T_r)`，`T_r=L_r−6`；即 animal 等权、同 animal 的 available records 等权、record 内 eligible transitions 等权。缺 panel 的 expected repeat 不进入 `R_a`，不把其支持数当作零 rows。

为避免 source animal 的自有分布泄漏到其训练背景特征，训练每个 `Mb/Mt/P` 时，先对每个 source training animal `a` 作 whole-animal cross-fit：以其余 source animals 的全部可用同 `AN` records 重新估计 `G^{-a}`，再从 `a` 的 prefix 生成 `g,d`。内层 LOAO 选择时，在每个 inner training split 对每个训练动物再次 leave-that-animal-out 建立 `G`；inner validation animal 的 `g,d` 只由该 inner training source pool 的 `G` 产生。外层 held-out target 的 `G` 只由全部 outer-source animals 估计。每次排除均按 physical animal，跨 records/AN 完整排除；不复用含被排除/validation/target animal 的 nuisance moments。

外层 source donors 的机械最低条件是 `D_s≥4`：这保证 inner holdout 后仍有至少 3 个 training animals，并能为每个 inner-training animal 的 `G` cross-fit 留下至少 2 个其他 donors 估计 `B/W`。当前 panel 在每个 target 有记录的 `AN` 至少有 7 个 outer source donors（AN1）或 10 个（AN0），所以该条件不是科学验收门槛；若 metadata/support 或数值检查仍使某 fit 不可估，保留 fixed slot、status 与 reason，不回退/缩域。

GMM 数值 recipe：

- 对每个 fold，用 source-only、animal→record→transition 等权 weighted population moments（`ddof=0`）对 joint `(X,Y)` 标准化；`Mb` 与 `Mt` 共用相同 `Y` target 均值/SD，不能有模型专属 target scaler。若某坐标 source weighted variance 精确为零，则中心化后固定 scale=1；保留该输入/输出坐标，不把合法常量背景/target 变成 fit failure。source 均值/方差非有限才使候选失败。`P` 的误差 `e` 用独立 source-only scaler，且按自身 Jacobian 回 raw 误差密度。G 的 `Z` 和 prefix 计算一直在原始 processed-ratio 窗口均值坐标。
- 固定 `K=2`；对每个 component 的 weighted covariance `S_k` 使用 `Σ_k=(1−η)S_k+η I`，`η∈{0.05,0.10,0.25,0.50,1.00}`。该 source-standardized shrinkage 保证正定，不另加 epsilon/jitter。每步将两混合权重约束在 `[0.05,0.95]`。
- 八个固定 `PCG64` seed `0,…,7` 作 weighted k-means++ starts；首中心按归一化 row weights 抽取，第二中心按 `w_i × nearest-center-distance²` 抽取；最近中心硬分配（等距归 component 0），用硬分配的 weighted mean/covariance 初始化，协方差用当次 η shrinkage，混合 weight clip 至 `[0.05,0.95]`。空 component 或全部距离为零使该 start 无效。
- capped shrinkage-EM/fixed-point 每次以 log-domain responsibilities 更新 weighted component mass/mean/raw covariance，并作 `Σ_k=(1−η)S_k+ηI` 和 `[0.05,0.95]` weight clip；它不是普通未惩罚 ML-EM，log-likelihood 不保证单调，也不声称 global optimum。每个完整更新后用标准化坐标全部 `π, μ, Σ` 的最大绝对参数变化作收敛量；≤`1e−8` 收敛，最多 500 次。500 次后仍未收敛的 start 标 `not_converged`，但其 finite、SPD 最终迭代仍是有效密度候选；从所有有效最终迭代中选 source weighted joint log likelihood 最大者，精确并列取较小 seed。只有所有 start 都无法形成 finite、SPD 的最终迭代才使该 fit 候选失败；不切 `K=1`、不改成 diagonal、不作 target fallback。
- `Mb`、`Mt` 各自用 inner LOAO 在固定 η grid 选自己的 η，最小化 validation animals 等权平均的 raw-coordinate NLL；精确并列取较大 η。`P` 在固定 `(ρ,η)` 网格按同一规则选；并列先取较大 η、再取较大 `ρ`。若一个候选在任一预定 inner validation animal 不能 fit 或 score，该候选 aggregate score 记 `+∞` 且记录失败 cell；仅在每一预定 cell 都可评分的候选间按固定规则选。只有全部 grid candidates 都无有效 score 时该模型 tuning unsupported；不漏掉 cell、不改 grid、不作 target fallback。

每个分量的 conditional covariance `V_k` 对 `x` 固定；输入变化通过 conditional mixture weights `ω_k(x)` 和 component means `m_k(x)` 改变整体 mixture 的均值、协方差和分布形状。该 family 不含 component-level heteroscedastic covariance；`K=2` 只是统计 density components，不是神经 mode/regime 数。

预测密度用 Cholesky/log-determinant 与 `logsumexp` 在 log domain 计算 mixture weights 及 `log q(y|x)`；要求 `log q` 有限，绝不先 exponentiate 后以 PDF 下溢为失败条件。PDF 的浮点下溢不使数学上正常的密度或动物失去支持。

GMM 预测使用标准 joint-conditioning：

\[
\omega_k(x)=\frac{\pi_k\,\phi(x;\mu_{xk},\Sigma_{xx,k})}{\sum_l\pi_l\phi(x;\mu_{xl},\Sigma_{xx,l})},\quad
m_k(x)=\mu_{yk}+\Sigma_{yx,k}\Sigma_{xx,k}^{-1}(x-\mu_{xk}),
\]
\[
V_k=\Sigma_{yy,k}-\Sigma_{yx,k}\Sigma_{xx,k}^{-1}\Sigma_{xy,k},\qquad
q(y|x)=\sum_{k=1}^2\omega_k(x)\,\mathcal N(y;m_k(x),V_k).
\]

`Mb/Mt` 若在标准化 target 坐标产生 `y_z=(y−μ_y)/s_y`，raw-coordinate log density 必须含 `log q_raw(y|x)=log q_z(y_z|x_z)−Σ_{d=1}^2 log s_{y,d}`；两个主模型在每 fold 共用同一 source-only target scaler，零 source variance 时此 scale 按固定规则为 1。`P` 对误差 `e=y−g−ρd` 使用自己的 source-only scaler，先减去 `Σ log s_e` 转回 raw `e` 密度，再平移为 `q_P(y|g,c,d)=q_e(y−g−ρd|g,c)`；平移 Jacobian 为 1。所有 input scalers 也仅由 source fit，target 不 fit。

## 📊 评分、聚合与解释

主 proper score 是 joint negative log predictive density 除以固定 `D=2`：

\[
NLL_2(q;Z_{j+1})=-\tfrac12\log q(Z_{j+1}|X).
\]

越低越好。`Mb`、`Mt`、`P` 都必须在相同 target panel、window rows、nominal context 和 raw-coordinate joint-density score 上比较；不拿 point-MSE 与 density score 混排，不用随机生成 sample 的 MSE 代替。主要对比为 `Δ_mode = NLL_2(Mt)−NLL_2(Mb)`；负值表示当前 mode-conditioned density 在这套固定 pipeline 上风险较低。预定次要对比为 `Δ_persistence=NLL_2(P)−NLL_2(Mb)` 与 `Δ_mode_vs_P=NLL_2(Mt)−NLL_2(P)`，各自使用成对可评分支持。

固定 registered support 的主权重不随数值失败重分配。令 `U_a` 为 animal `a` 预定的 joint-panel-supported `AN` units，`R_u` 为 unit `u` 预定的同 record full-panel records，`T_r` 为该 record 几何表中的 target-row 数（record `24` 在预先支持外）。每个 row `(a,u,r,j)` 权重固定为 `w=1/(17·|U_a|·|R_u|·T_r)`，即 animal→unit→record→window 等权：
`Δ_mode = Σ_{a∈17} Σ_{u∈U_a} Σ_{r∈R_u} Σ_{j∈J_r} w·[NLL_2(Mt)−NLL_2(Mb)]_{a,u,r,j}`。
primary 要求预先注册的 17 animals、19 units、19 records、1,176 target-row pairs 全部可评分；任一技术不可评分 row 都使完整 registered-support mean unavailable，不能只剩某 animal/unit/record/window 后重归一化来改变 estimand。可另列 available-paired exploratory mean，明确缺失理由与变化后的 support/weights/分母；这不是科学 all-animal effect veto。任一有限极差 score 均保留。`24` 的缺 panel 是预定 exclusion，不计入 `R_u/T_r`；`23` 仍由 record23 支持。没有 median/majority/all-stratum veto；secondary `P` 失败不改 primary。

预定次要点诊断用精确 GMM 条件均值 `m_q(x)=Σ_kω_k(x)m_k(x)`（不采样）：`MSE_2(q;Z)=||Z−m_q(x)||²/2`，并按与 primary 相同固定支持计算 `Δ_MSE2=mean_17[MSE_2(Mt)−MSE_2(Mb)]`。NLL 改善而 `Δ_MSE2` 接近平只与分布/校准收益相容，不证明 volatility 或某种 noise mechanism。

另报描述性 marginal interval coverage：对坐标 `d∈{RIMR,RMED}`，`F_d(z|x)=Σ_kω_k(x)Φ((z−m_{k,d}(x))/√V_{k,dd})`；central-50% 端点为 `q_.25,q_.75`，central-90% 为 `q_.05,q_.95`。各 quantile 用解析 Gaussian CDF 与确定性 64-step bisection，在 `[min_k(m_{k,d}−10σ_{k,d}), max_k(m_{k,d}+10σ_{k,d})]` 求得；`P` 先求 raw error quantiles 再把端点平移 `g+ρd`。对 `Mb/Mt/P` 每个 registered target row 计算 interval indicator，并用 primary 的同一固定权重 `w=1/(17·|U_a|·|R_u|·T_r)` pooled（不是把 1,176 rows 简单等权）；报告 per-animal/unit counts。某 density 的任一 registered diagnostic row 技术缺失时，该 density 的 full-support coverage unavailable；可另标 available-paired exploratory coverage 及变化后的 weights/denominator，不影响另行有效的 primary NLPD。全程不采样、不拟合 target；均无效果阈值。

解释分支：

- 只有 17/19/19/1,176 全部 registered primary rows 可评分时才给 full-support `Δ_mode`；否则标 unavailable，可附上明确标注的 available-paired exploratory mean。full-support 下若 `Δ_mode<0`，只表示本队列中这套 `Mt` 条件密度的 source-frozen 有限预测 policy 风险低于 `Mb`，包含输入维度/估计容量差异，不是纯信息因果效应。
- 若 `Mt` 未改善 `Mb`，仅说明此固定两分量 family/表示未显示平均增量；不能推断不存在动力学或Markov性。若 `P` 改善 `Mb`，该 source-calibrated persistence 本身是动态预测关联；`Mt` 不胜 `P` 也不是否定动态的证据。
- `g_j` 已用对称 prefix mean 总结已见历史；它不控制 record-specific variance、slow volatility、measurement/preprocessing factors。故 `Mt` 的正增益不能区分有序时间耦合与 exchangeable 但 record 异方差/慢波动/测量或处理因素，也不能识别 intrinsic neural dynamics；它只支持这套 source-frozen 有限预测 policy 的预测增益。它也不证明更早 history 是动态必要条件或识别状态充分性。
- 这一队列已暴露，仍是 exploratory same-cohort analysis，不是 fresh confirmation。旧 scalar-history positive、older-history negative、以及旧 operator/background 结果原样并列保留；不同 `Φ`、target、density family 间不比绝对分数，也不把本卡改写成对旧结果的裁决。无统一科学 PASS、p/CI/bootstrap、显著性/等效性或效果阈值。

## 🔒 当前边界与内部来源

`inventory.json` 是 metadata-only Stage A，并由 `protocol.json` 中的 source-plan/contract/manifest/inventory SHA-256 pins 固定；只读 literal labels、manifest/source-plan metadata 与 `.npy` header/size。signal body SHA 按 source_plan 声明携带、此预检不重算；未来任何实验在分析使用 payload 前必须先对照冻结 source-plan 声明核验。此阶段未读 signal payload/响应值、未算窗口特征/协方差/模型/score。Stage B 仅核对本设计的 exact window、fixed 17/19/19/1,176 coverage、weights/source folds 等 metadata 几何；不读取或统计 signal values。此设计已冻结为 FROZEN（metadata-only），仍未做新 response read、feature extraction、fit、CV、λ/shrinkage selection、预测或科学分数。

- [输入数据契约](../toyoshima_observable_state/data_contract/contract.json)
- [冻结 metadata source plan](../toyoshima_state_sufficiency/source_plan.json)
- [Stage A label inventory](./inventory.json)
- [旧 G background implementation](../toyoshima_operator_transport_round/background.py)
- [旧 operator/background 结果（保持只读）](../toyoshima_operator_transport_round/RESULTS.zh-CN.md)
