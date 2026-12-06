# B1 状态核模型规格

_设计冻结候选，供独立审查；本文件与 `model_protocol.json` 定义模型和选择规则，不是已实现或可运行的执行卡。_

---

## 🔒 状态与边界

模型规格已定义，但本文件不是已实现或可运行的执行卡；执行发布 `false`，训练 `HOLD`，实现 `NOT_IMPLEMENTED`、验证 `NOT_RUN`。独立审查状态见 [模型规格审查](review/MODEL_SPEC_REVIEW.zh-CN.md)，此处不声称审查通过。本轮未运行模型、信号/数据分析或合成数值验证；仅作标准库 JSON/算术规范一致性检查，结果见 [检查回执](model_spec_check.json)。没有读取信号/NPZ/真实刺激 payload，也没有写入旧实验根或修改原 B1 协议/README。

本规格继承 [B1 数学契约](B1_PROTOCOL.zh-CN.md) 和其 [数学审查边界](review/B1_MATH_REVIEW.zh-CN.md)：sample6（83 通道）与 sample4（58 通道）分别分析；各 6000 帧；`h=29`、`2h=58`。状态 `S_t=(x_t,x_(t−h))∈R⁶`；一步只预测新随机量 `x_(t+h)∈R³`，lag 块精确复制。两步目标和 direct `q₂` 的统一顺序为 `(x₂,x₁)`。所有核只接收显式声明的状态和名义驱动；没有 RNN/observer 记忆、周期 ID、持久混合标签或额外历史。此规格不主张生物学机制、全过去充分性、普遍 Markov 性或跨动物推广。

## 🧠 选定的概率家族

**主家族选用加权、收缩的联合 Gaussian mixture model（joint shrinkage GMM），解析条件化得到 conditional GMM。** 这沿用现有 NumPy/SciPy 条件 joint-GMM 的成熟参数化和 Cholesky 条件公式（[模型 API](../toyoshima_mode_transition_round/MODEL_API.md)、[密度实现](../toyoshima_mode_transition_round/density.py)），而不是引入需要另行定义 gate 优化器和非精确“EM”的 conditional MoE。联合 GMM 并不等同于对条件似然作全局 MLE；这里只把其可归一化条件密度当作固定有限预测家族。

候选组件数固定为 `K∈{1,2}`，收缩率固定为 `η∈{0.05,0.10,0.25,0.50,1.00}`。`K=1` 是单一条件 Gaussian 锚；`K=2` 允许输入依赖的后验组件权重与分离、非零的条件均值。没有零均值创新约束，也不跨步维持组件标签。两组件条件律一般是混合分布；组成律通常也非 Gaussian，禁止用新拟合的六维 Gaussian、矩匹配或 `2h` 温度取代它。
`K=1` 是本规格新增的单 Gaussian 算法，不声称旧模块已实现；旧实现硬编码 `K=2`。旧 gKDR/rSLDS 资料仅作结构参考，不直接复用：其截断/回退采样不匹配未截断 GMM 密度，而持久离散 mode 会改变本设计的六维状态；旧 `lab_a` R² 也不是本设计的 chronology validation 证据。

对每个拟合块，只按起点权重中心化/标准化输入 `X`（加权 population variance；严格零方差尺度置 1，坐标不删除）。输出 `Z` **固定为 identity scaler**，直接使用拟合阶段白化 PCA 坐标：一步为三维 `x₁`，direct/参考两步为有序六维 `(x₂,x₁)`；不按 horizon、lag 或模型另拟输出均值/尺度。调用既有泛化 `prepare_joint` 时显式传 `y_scaler=identity`。联合矩阵为 `J=[X_std,Z]`；对任意组件的加权 population covariance `C` 统一使用

`C_η=(1−η)C+ηI`，

随后对称化并要求 Cholesky 成功；不加自适应 jitter、不作伪逆、不丢维。`K=1` 用精确加权联合均值与协方差。`K=2` 使用现有 `density.py` 的固定八个 `PCG64` 加权 k-means++ 起点（seed `0..7`）、硬分配初始化和最多 500 次加权 shrinkage-EM 更新：E 步用 log-sum-exp；M 步按加权责任度更新均值/协方差；第一组件权重裁剪到 `[0.05,0.95]`，第二权重为其补数。硬分配距离并列归组件 0；空簇、全零第二中心权重或任何非有限/SPD 失败都使该起点无效。完整更新后的全参数最大绝对变化 `≤1e−8` 即收敛。500 次后仍有限、权重有效且协方差 SPD 的迭代点可用但必须标记 `finite_at_iteration_cap`；不得静默丢弃或换算法。每个 `K=2,η` 配置内，以训练加权标准化 joint log-likelihood 选有效起点，精确并列选最小 seed；这只是起点排序，不是单调 ML 或全局最优声明。

给定 joint GMM 组件 `k`，条件权重按 `π_k φ(X;μ_Xk,Σ_XXk)` 归一化；条件均值为 `μ_Zk+Σ_ZXk Σ_XXk⁻¹(X−μ_Xk)`，条件协方差为 `Σ_ZZk−Σ_ZXkΣ_XXk⁻¹Σ_XZk`。逆运算只用 Cholesky solve，不显式求逆；对称化后仍须 Cholesky 成功。最终密度用 log-sum-exp 计算，输出本来就是 `x` 坐标，不加目标 Jacobian。K=1/2 条件律都可解析采样：先按条件权重抽组件，再用条件协方差 Cholesky 生成 Gaussian 样本。

## 🔗 坐标、输入和模型实例

每记录、每阶段仅用系数拟合帧 `[edge₀,edge_k)` 独立拟合通道均值和 population SD；SD `<1e−6` 置 1 并保留通道。PCA 的非恒定通道资格精确定义为**原始 fit-frame population SD `>0`**，在 `<1e−6` 尺度置 1 前计数，至少 3 个；不新增 `SD≥1e−6` 的门。对标准化数据用 `ddof=0` 协方差取前三 `eigh` PC；按绝对 loading 最大元素（并列首项）定向为正，保留实际带符号向量。前三特征值各 `>1e−12` 是另一个独立条件；失败就失败该阶段，不降维、不填补。`x_t=(((Y_t−μ)/σ)V₃)Λ₃^(−1/2)`。一个阶段中的所有候选共享 PCA 图；inner/final stage、记录及 outer fold 各自重拟合，不对轴跨折对齐。

驱动路径保留每行原始 `u_nom`，绝不重建或删改。模型相位 `φ(r)=2π frac((r−f_round)/(2p_round))` **只用既有分析相位 rounded 字段**；sample6 的 `(f_round,p_round)=(171.256,171.256)`，sample4 为 `(171.409,171.409)`。精确 `rate×manifest seconds` 时钟是分开的 trial/cycle 资格时钟，只用于资格核对；不用于构造 `φ`、替换 `p_round` 或重建输入。长度 `m` 路径的唯一编码顺序是：`u_nom(t),…,u_nom(t+m−1)`，再接 `sinφ(t),cosφ(t),…,sin(4φ(t)),cos(4φ(t))`。分析相位与记录的 rounded period 使后续相位行可重建；完整 `u_nom` 序列保留每一帧输入，不假设输入事件数量/间隔或可逆事件编码。`D_h` 维数 37，`D_2h` 维数 66；首个 `u_nom(t)` 已在路径首列，不额外重复。每模型的内部特征 scaler 只由 fit 起点估计；所有模型读到同一原始驱动信息。

| 模型 | 输入 | 输出与作用 |
|---|---|---|
| `state_h` | `(x₀,x₋,D_h)` | `x₁`；主一步核 `k_h` |
| `state_direct_2h` | `(x₀,x₋,D_2h)` | 独立真实标签 `(x₂,x₁)`；direct `q₂` |
| `fullY_GMM_direct_2h` | 全部原生 `Y_t` 通道 + `D_2h` | 同一 `(x₂,x₁)`；GMM 同族全通道直接参考 |
| `state_plus_Y_GMM_direct_2h` | `[Y_t,x₋] + D_2h` | 同一标签；GMM 同族嵌套信息集，**不重复加入由 `Y_t` 决定的 `x₀`** |
| `fullY_Ridge_direct_2h` | 全部原生 `Y_t` 通道 + `D_2h` | 同一标签；强线性 Gaussian 全通道锚 |
| `clock_h` | `D_h` | `x₁`；状态无关一步核及 degenerate-CK product control |
| `clock_direct_2h` | `D_2h` | 独立真实标签 `(x₂,x₁)`；非 product CK null |

**ID 契约。** 七个 fit-head ID 为 `state_h`、`state_direct_2h`、`fullY_GMM_direct_2h`、`state_plus_Y_GMM_direct_2h`、`fullY_Ridge_direct_2h`、`clock_h`、`clock_direct_2h`。其中 `state_h` 与 `clock_h` 是 native 3D laws；七个实际 6D forecast-law ID 为五个 direct 6D head `state_direct_2h`、`fullY_GMM_direct_2h`、`state_plus_Y_GMM_direct_2h`、`fullY_Ridge_direct_2h`、`clock_direct_2h`，以及派生的 `state_composed_2h=state_h∘state_h` 与 `clock_product_2h=clock_h∘clock_h`。source mapping、所有 NLL/ES ID 与 ED 配对在 JSON `forecast_id_contract` 中固定。NLL 包含两个 native 3D head 和全部七个 6D law；ES 只对七个 6D law；ED 只对 `state_composed_2h` 与 `state_direct_2h`。

GMM 联合维数固定为 `input + output`：`state_h` 为 `43+3=46`，`state_direct_2h` 为 `72+6=78`；sample6 / sample4 的 `fullY_GMM_direct_2h` 分别为 `149+6=155` / `124+6=130`，`state_plus_Y_GMM_direct_2h` 分别为 `152+6=158` / `127+6=133`；`clock_h` 为 `37+3=40`，`clock_direct_2h` 为 `66+6=72`。`fullY_Ridge_direct_2h` 保留同一全通道输入和完整驱动，但不拟合 joint covariance。

`state_h`、`state_direct_2h`、两个 GMM 全通道 direct 参考及 clock 核均使用上述 GMM 网格。`fullY_Ridge_direct_2h` 是必须报告的强全通道 Ridge anchor；GMM fullY 与 Ridge fullY 都预先保留并各自在 validation 选参，outer test 不选择“最佳参考”。Ridge 的 `λ` 网格固定为 `[1e−4,1e−3,1e−2,0.1,1,10,100,1000,10000]`；特征按 fit 起点加权人口均值/SD 标准化，SD `≤1e−12` 置 1 且不删除。六维输出保持该阶段白化 PCA `x` 坐标 identity，不作另行目标标准化。最小化 `Σ_i w_i ||ŷ_i−z_i||² + λ||B||²_F`，截距不惩罚；基准残差协方差 `C` 只由 fit block 残差估计，固定为加权中心化 population covariance 的 `0.9C+0.1diag(C)+1e−6I₆`；calibration block 只选温度 `T`，不估计 `C`。它是 Gaussian 预测分布基线，不是 MoE 或状态核。`state_plus_Y_GMM_direct_2h` 对 `fullY_GMM_direct_2h` 是同一有限 GMM 家族中的信息集扩展，但任何分数差仍可能来自有限样本、选参或估计容量；state GMM 与 fullY Ridge **不是**同族嵌套状态充分性检验。

训练的一步标签是 `x₁`；直接两步和所有 2h 参考标签均为真实观测 `(x₂,x₁)`，不用 composed rollout 伪标签或 CK 正则。状态组成的合法联合 log-density 是

`log k_h(x₁|x₀,x₋,D_first) + log k_h(x₂|x₁,x₀,D_later)`。

用真实 `x₁` 计算该**联合密度**是合法的链式密度评分；生成时必须先采样 `x₁`，再把预测 `(x₁,x₀)` 送入后半核。直接 `q₂`、full-Y/Ridge 或 clock direct 评分和生成均不把真实未来 `x₁` 回灌。`clock_h∘clock_h` 是状态无关、由同一已校准一步核组成的 degenerate CK control；独立拟合的 `clock_direct_2h` 不是这个乘积。

## ⚙️ 拟合、拆分、校准与选择

全部模型、阶段使用相同 stride-1 `2h` 合法起点：对帧块 `[a,b)`，`t∈[max(a,29), b−58)`，等价于 `t≥max(a,29)` 且 `t+58<b`。所有一步 fit/cal/val/test 也只使用这些共同起点，不利用额外的自然 `h` 尾端行。起点按 `edge_c≤t<edge_(c+1)` 归 cycle。past context 可早于块起点。record-specific cycle edges 与各阶段精确共同支持数列在 JSON；所有本表模型一律使用该支持。

| Outer fold | Inner fit / calibration / validation | Final fit / calibration / test |
|---|---|---|
| 1 | cycles `[0,6)` / `[6,8)` / `[8,10)` | `[0,8)` / `[8,10)` / `[10,12)` |
| 2 | `[0,8)` / `[8,10)` / `[10,12)` | `[0,10)` / `[10,12)` / `[12,17)` |

GMM 与 Ridge 拟合权重均令每个 fit cycle 总权重相等、cycle 内合法起点等权：`w_t=1/(C_fit·n_c)`。各 scaler、PCA 及预测参数只拟合该阶段 fit block；校准只用 cal，选参只看 validation，test 只在 final refit 和新 calibration 后评一次。全记录独立处理，不池化、迁移或对齐坐标。

所有六维 direct GMM / Ridge 候选按各自校准后的 native 2h **validation 等周期平均 NLL** 选配置；`state_h` 与 `clock_h` 则按 inner-cal 已定的一步核组成的 validation 2h 联合 NLL 选 `(K,η)`。所有 GMM direct 参考穷举同一十格 `K×η`，每格独立 validation 选择；完全相等的 validation loss 依序选更小 `K`，再选更大 `η`。Ridge anchor 单独穷举 λ，精确并列选更大 λ。K=2 起点规则只用于该配置内部；所有 candidate loss/status 都保存。配置选出后在扩大后的 final fit block 重拟全部预处理与参数，重新在 final calibration block 校准，不按 outer test 改任何东西或换 runner-up。

**校准统一为 native 输出条件协方差的 scalar variance temperature。** 固定 `T_j=10^(−1+0.025j)`、`j=0,…,80`（0.1 至 10）。GMM 的每个 native conditional component covariance 乘 `T`，条件权重和均值不动；Ridge 基准 covariance 乘 `T`。按 calibration 起点 cycle-equal mean native NLL 取最小值；精确并列先选最接近 1 的 `T`，再选较小值。记录边界命中，不扩网格。composed law 沿用已校准的 `k_h` 原样两次使用；绝无新的 composed-6D covariance、Gaussian moment match 或 2h temperature。NLL 密度直接在该 stage 白化 PCA `x` 坐标中求，输出 scaler 为 identity、没有目标 Jacobian，单位为 nats。

## 📊 评分、抽样和报告

主 estimand 是共同 test 起点上的 `d_t=NLL(state_composed_2h)−NLL(state_direct_2h)`，即两个确切 6D law 在观测 `(x₂,x₁)` 上的精确联合 NLL 差；负值表示 first law 较低。每条记录每个 fold 先算起点分数，再算 origin-cycle mean；记录层汇总七个计划测试 cycle 的等 cycle mean、median、`d<0 / =0 / >0` cycle 数及真实 denominator，并分别报告每折方向和实际支持。JSON `reference_pairs` 对每对明确 `first_id`、`second_id` 及 `metric(first)−metric(second)`；负差始终表示 first 较低。各 6D law 的 NLL/ES 分别报告，不按 outer-test 选择最佳参考。绝对 NLL 按 fold/cycle 报告；跨 fold 只合并预先声明的 paired risk differences。无 `χ²₆` 假设；不设闭合/等价容差、显著性检验、iid frame/cycle 推断、bootstrap 或总体 CI。模型间 ED 只表示分布分歧，绝不是拟合优度。两条记录单独报告。

所有 NLL 使用 exact native normalized density，不依赖 Monte Carlo。每个 6D forecast-law ID、test origin 各生成 8 batch×16=128 个样本；每 ID 的同一 128 draws 同时复用于 ES 和任一 ED 项。ES 使用每 batch 的 unbiased `mean||Z−y||−[2m(m−1)]⁻¹Σ_{i≠j}||Z_i−Z_j||`，`m=16`；八批平均。ED 只比较固定 pair `state_composed_2h` / `state_direct_2h`，每批用独立 cross term `2/m²Σ||C_i−D_j||` 减两边各自 off-diagonal unbiased within term，八批平均；两个 law ID 的 RNG stream 独立，不使用 ES common-random-number 配对，ES 本卡也不使用 CRN。有限样本负 ES/ED 不截零。每 cycle 的八个 batch-level 均值以 `SD/√8` 作 Monte-Carlo SE，非科学置信区间。

**可重放的采样调用序。** 每个 `(forecast_id,record,fold,final_test,origin,batch)` 只初始化一个 `Generator(PCG64(seed))`，batch 内 `sample_i=0,…,15` 顺序复用。GMM K=1 固定组件 0 且不消耗 uniform；K=2 每次 transition 先调用一次标量 `rng.random()`，仅当 `u<γ₀` 选组件 0，否则选 1，然后调用一次 `rng.standard_normal(d)`，计算 `μ+chol(TΣ)@z`；Ridge 只调用 `rng.standard_normal(6)`。composed 每个样本先完整抽 first `x₁`，再立即用同一 generator 完整抽 later `x₂`，不能批量先抽完 first。seed 为 `B1|forecast_id={固定6D law ID}|record={4或6}|fold={1或2}|stage=final_test|origin={十进制t}|batch={0…7}` 的 UTF-8 SHA-256 前 8 bytes unsigned big-endian；每个 forecast ID 独立 seed stream。不得改变调用次序、截断、拒绝采样、重试、clip、jitter 或 fallback。

温度拟合 NLL 是 calibration 数据上的训练型读数，不称 held-out；inner validation 与 final outer test proper scores 分属其冻结阶段。Held-out Rosenblatt/PIT calibration 另按下节只在 outer test 报告。所有周期按 origin 归属并注明跨 cycle endpoint 数；七周期不是七只动物，不跨记录合分，不做显著性或 population-level CI。B1 不设置“history 必须胜出”的验收门，也不把 ES/PIT 当 NLL veto 或统一 gate。

### Held-out Rosenblatt/PIT calibration

在每折 **final outer test** 对已校准 native conditional law 算 joint Rosenblatt PIT；不在 calibration/validation 上报告为 held-out，也绝不用于选参。native 3D `state_h`/`clock_h` 坐标顺序为 `x₁[0],x₁[1],x₁[2]`。直接 6D law 存储目标 `(x₂,x₁)`，仅为 PIT 按索引 `[3,4,5,0,1,2]` 重排为 `x₁[0..2]` 再 `x₂[0..2]`。`state_composed_2h` 先按第一 kernel 的 `x₁[0..2]` PIT，再用观测 held-out `x₁` 作为合法联合诊断条件，按 later kernel 的 `x₂[0..2]` PIT；这不是末端边际 forecast 或生成时反馈。`clock_product_2h` 同序按两个 state-independent kernel 计算。

对任一 native calibrated conditional GMM `q(z|X)=Σ_k γ_k(X)N(μ_k(X),TΣ_k(X))`，已观测前缀 A 的组件权重为 `ω_k∝γ_k(X)N(z_A;μ_{k,A},TΣ_{k,AA})` 并归一化；空前缀时 `ω=γ`。该坐标的 component Schur conditional mean 是 `μ_{k,j}+Σ_{k,jA}Σ_{k,AA}^{−1}(z_A−μ_{k,A})`，variance 为 `T(Σ_{k,jj}−Σ_{k,jA}Σ_{k,AA}^{−1}Σ_{k,Aj})`。PIT 为 `Σ_k ω_k Φ((z_j−μ_{k,j|A})/sqrt(var_{k,j|A}))`，之后把当前观测坐标并入 A。**每个非空前缀的权重都必须用 `TΣ_AA` 更新，不能沿用未校准组件权重。** Ridge 用同一公式的 K=1 Gaussian 情形；所有线性 solve 用 Cholesky，无 jitter。

按 law ID、record、fold、origin cycle、条件坐标，报告 10 个等宽 PIT bin 的计数（边界 `[0,.1,…,1]`；最后 bin `[.9,1]` 包含 1）及中央 `[.25,.75]`、`[.1,.9]`、`[.05,.95]` 的 50/80/90% coverage 计数、denominator 和比例。它们是**条件 Rosenblatt 坐标**诊断，不是 raw marginal coverage 或 6D ellipsoid coverage；不作 iid 检验、总体 CI、生物学推断、选型或统一 acceptance gate。无起点 cycle 为 `unsupported_no_origins`。

## 🚫 失败处理与解释边界

候选数值失败、无支持、科学结果不理想是不同状态。每格保存候选状态和异常上下文；K=2 某 eta 的全部八起点无效则该格 `gmm_no_valid_start`，其它合法预注册格仍按已冻结规则参加 validation 选择。若某个所需组没有合法格、所选 final refit/calibration/test 失败、出现非有限值或 Cholesky 失败，则该组/折失败；所需 primary pair 任一侧失败即 `comparison_not_estimable`。不重试、增 jitter、删维/删通道/删行、换 eta/K/模型族或 runner-up。一个未参与该配对的参考失败只使它自身参考比较不可估。无起点周期用 `unsupported_no_origins` 和 null 指标，数值失败不得伪装成无支持。严格 JSON `allow_nan=false`，失败值为 null 并保留错误；partial valid-only 数据只作描述，不能称完整七周期汇总。

Gap 可能来自 direct 模型对首端点 `x₁` 边际拟合差、遗漏历史信息、未知且与过去相关的输入、漂移、有限估计、容量或模型错设。即使 gap 小也不证明真实 CK/闭合；即使状态参考落后 full-Y，也不是 PC 压缩的唯一解释。名义输入只是按存储路径条件化，不是实测刺激递送。

## 🧪 后续实现验证门

本文件没有实现或测试。未来实现必须在任何真实信号数组读取、PCA、训练、评分或执行发布之前，先对纯合成、可解析对象完成并记录以下性质验证；不能以只检查函数接线的永久测试替代数值验证：

1. K=1 shrinkage conditional density 与闭式 Gaussian 条件分布、identity-output NLL 和样本矩一致；Dirac lag 复制精确无 jitter。
2. K=2 合成异方差/输入依赖混合权重、分离非零均值的条件律可归一、条件采样遵循组件权重且保留多峰；不要求拟合标签可辨识或恢复真组件。
3. 用 JSON `future_implementation_verification.known_K1_VAR2_Gaussian6D_fixture` 的固定非对角 `A`、full-rank `Q`、状态输入及查询目标，独立对照 native factorized conditional log-density 与全六维 Gaussian Cholesky log-density；用指定种子、样本数和数值/Monte-Carlo 容差核对解析均值协方差及两个 sampler 的样本矩。该容差只验证数值实现，不是科学闭合等价界。
4. 用同一 fixture 检查每个样本先生成 `x₁`、再从条件 `x₂` law 生成，并验证改变未传入 generator 的未来观测 `x₁` fixture 不改变固定 seed 自由生成结果；不以同一实现公式自比作为独立 oracle。
5. direct q₂ 顺序为 `(x₂,x₁)`，从**合成轨迹**生成的观测标签独立拟合，不能用 CK loss 或 rollout pseudo-label；真实信号标签不属于 pre-decode gate。Clock product 与独立 clock-direct q₂ 有不同 model ID。
6. 对纯合成支持检查 cycle weights、路径编码、tie-breaking、温度边界和失败状态；不读取真实神经数值或真实刺激 payload。

只有后续实现经过独立复核、上述解析/多峰/组成密度/禁用未来反馈路径均通过，并另行取得执行 release 后才可训练。当前没有 runner、可执行冻结卡或发布；实施期应记录模型与源快照身份、依赖版本及确定性证据，不能把本规范称为已执行。

## 🔗 本地依据

- [B1 科学对象、记录、拆分与 estimand](B1_PROTOCOL.zh-CN.md)
- [B1 数学审查](review/B1_MATH_REVIEW.zh-CN.md)
- [既有 conditional joint-GMM API](../toyoshima_mode_transition_round/MODEL_API.md) 与 [实现](../toyoshima_mode_transition_round/density.py)
- [既有 Ridge、周期拆分、相位参考和概率诊断卡](../toyoshima_pattern_window_round/EXPERIMENT_CARD.md) 与 [`protocol.json`](../toyoshima_pattern_window_round/protocol.json)
- [已完成元数据预检（仅 headers/labels/hash；未解码神经数值）](../toyoshima_pattern_window_round/preflight_record6.json)、[sample4](../toyoshima_pattern_window_round/preflight_record4.json)
