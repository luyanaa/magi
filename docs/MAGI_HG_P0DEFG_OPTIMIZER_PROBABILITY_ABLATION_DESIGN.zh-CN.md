# MAGI-HG P0-G/D/E/F 冻结设计：优化器可靠性、确定性概率积分、发射消融与多目标验收

## 0. 范围与只读边界

- 本设计为 P0 后续新增文件，不修改既有冻结设计 `docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md`（SHA `71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc`）、P0-A/B/C/P1 报告、协议、runner 或 `results/magi_hg/*` 归档。
- 所有新 JSON 顶层包含 `"scored": false`、`"promotion": "none"`；所有阈值由冻结协议预先登记，不得事后调整。
- 真实 6 鼠面板的 P1 联合漂移模型拟合保持 HOLD（`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`）；本轮不新增随机种子、不扩大潜态维数、不把 P0-A 积分解码器作为替代解码器。
- 执行顺序：P0-G（先验证优化器与目标接受/回退）→ P0-D（确定性一维概率积分/尾部）→ P0-E（发射函数消融）→ P0-F（多目标概率验收门）。P0-D/E 使用 P0-G 的优化器可靠性结论；P0-F 只聚合新归档并输出多目标判定。

## 1. P0-G：Laplace-EM 优化器专项审计

### 1.1 审计对象与仿真真值

- 模型：`Y_t ~ Poisson(dt * exp(C z_t + b))`，`z_t = A z_{t-1} + eps_t`，`eps_t ~ N(0,Q)`，`dt=0.25`，全池潜态维数 `k∈{1,2,4}`；仿真 `n=8` 单元、`T=240`、1 个固定哈希种子（协议记录），真值参数由稳定 `A`（谱半径约 0.6）、正定 `Q`、`C`、截距 `b` 构造。
- 对照：直接调用冻结 `experiments/magi_hg_round/m6_plds.py` 的 `fit_plds`（不修改它）；审计包装器在相同 Laplace 目标 `F(θ)=loglik_laplace(θ)` 上执行显式接受/回退：`θ_new = θ_old + α Δθ`，`α=1,1/2,1/4,...` 直到目标不下降或 α 下界；记录每步 `F_before`、E-step 候选、M-step 候选及各 α 目标。
- 分项检查：
  1. E-step Newton 收敛、后验协方差 `Σ` 对称/特征值、相邻交叉协方差 `cross` 及有限性；
  2. A/Q 辅助目标（完整数据高斯项）前后变化与 spectral cap / covariance floor 的投影影响；
  3. Poisson 发射目标 `Σ(Yη - μ)`、梯度有限差分校验；定位 `_update_emission_poisson` Newton 步是否导致下降；
  4. 收敛判据：记录 `m6.fit_plds` 是否在负的 `ll` 增量下因 `abs` 判据提前 `converged=true`；包装器禁止把负增量判为收敛，并保存历史最高接受目标参数；
  5. 退化子空间：用 `d=1` 真值拟合 `k=2`，分别以“新增维度零列且与旧维度不耦合”和“新增维度 1e-3 扰动”检查普通 EM 是否激活新增维度，记录 `Q`、`C` 新增块与目标。
- 门：G-PROTO/G-DATA/G-FINITE/G-GRAD/G-MONO/G-CONV/G-AUDIT；结果为诊断记录，不通过“要求某优化结果发生”来设置门。

## 2. P0-D：确定性一维概率积分与尾部审计

- 单神经元边际 PMF 恒等式（对给定预测均值参数 $m$ 与预测方差参数 $v$）：

$$
q(y\mid m,v)=\int \mathrm{Pois}\!\left(y;\Delta e^{\eta}\right)\,\mathcal N(\eta;m,v)\,d\eta .
$$

- 标准化 $u\sim\mathcal N(0,1)$，$\eta=m+\sqrt{2v}\,u$，使用 Gauss–Hermite 求积（`numpy.polynomial.hermite.hermgauss`）计算 log PMF、Poisson 生存函数尾部 $P(Y\ge k\mid\eta)=\Gamma(k,e^{\eta})/\Gamma(k)$（正则化上不完全 gamma）与解析矩；从节点阶数 `16→32→64→128→256` 自适应加密，冻结收敛阈值：`|log q_n - log q_2n| ≤ 1e-6`、尾部概率最大差 `≤ 1e-6`，否则继续加密到 256；另用 `scipy.integrate.quad` 对每动物每臂 log-prob 与尾部差异最大的 20 个点独立交叉校验（阈值 `1e-7`）。
- 数据：只读加载 6 鼠 P1 冻结协议与归档计数，只读读取 P0-B archived `params`（`A,Q_calc,C_pool,b_pool,decoder_W_plugin,decoder_a_plugin`）与 P0-B 归档 NLL；不修改它们。
- 统一 S0–S4 边缘概率口径：
  - S0：`Pois(μ)`，`μ=Δ exp(m_log)`；
  - S1：均值匹配负二项（方差 `V = μ + μ² expm1(v)`）；
  - S2：$q(y\mid m_{\log},v)$；
  - S3：每探针在训练窗选定 $s$ 后，均值保持参数 $m'_{\log}=m_{\log}-\tfrac12(s-1)v$，$v'=s v$，再算 $q$；
  - S4=同 S3 的评分，S4_uncal=同 S2；语义边界与 P0-B 一致（S3/S4 仅改预测分布，不改 A,Q/生成律）。
- 解析矩交叉校验：$\mathbb E[Y]=\mathbb E[\Delta e^\eta]=\Delta e^{m+\frac12v}$；$\mathrm{Var}(Y)=\mathbb E[Y]+\mathbb E[Y]^2(e^v-1)$；与求积节点级数独立计算并记录误差；均值保持条件对 S3 验证 $|E[Y_{S3}]-E[Y_{S2}]|$。
- 阈值：尾部事件集合 `(10,20,50,100,200)`；`NLL_FLOOR=1e-300`；归档一致性阈值 `|NLL_adapt - NLL_P0B_archive| ≤ 5e-3`（审计数值差异而非模型优劣）。
- 门：G-PROTO/G-DATA/G-QUAD/G-QUAD-XCHECK/G-TAIL/G-MOMENT/G-MEANP/G-ARCHIVE/G-REPRO/G-FIN。产出对比表回答 NLL 优势是否在自适应积分后仍存在。

## 3. P0-E：发射函数替换消融 E0–E4

- 模型族（`k=4`，`dt=0.25`，潜态 AR(1) + Gaussian `Q`）：
  - **E0**：Exp-Poisson LDS（`λ=Δ exp(η)`）；
  - **E1**：Softplus-Poisson LDS（`λ=Δ softplus(η)`，大正 `η` 时 `softplus(η)≈η`）；
  - **E2**：Bounded-rate Poisson LDS（`λ=Δ L_max sigmoid(η)`，`L_max=500 spikes/s`，即每 0.25s 上限 125 counts）；
  - **E3**：Softplus-NB LDS（Softplus 均值 + 固定训练窗矩估计离散度 `r_i`）；
  - **E4**：Exp-LDS + 投影方差正则：在 `C` 的 M-step 目标中加 `-0.5 λ_reg Σ_i c_i^T P_∞ c_i`（`P_∞` 为 `A,Q` 的离散 Lyapunov 解）；λ_reg 从预注册网格 `(0.01,0.1,1.0,10.0)` 在**仿真阶段**选定，再固定用于真实面板。
- 统一优化器（新模块，不改 `m6_plds.py`）：Laplace E-step 使用精确链接的 logjoint 与 Fisher 权重；M-step 更新 A,Q,mu0,V0 及每单元 C_i,b_i（L-BFGS-B/Newton，带边界）；每步在 `θ_new=θ_old+αΔθ` 上进行目标接受/回退（Laplace 目标；E4 用带正则目标），记录每步目标变化与历史最高接受参数；收敛仅接受非负增量。
- 阶段：
  1. **仿真**：生成两类仿真面板（Exp-Poisson 真值与 Softplus-Poisson 真值，`k=2,n=8,T=320`，固定种子）；每类拟合 E0–E4，校验实现、有限差分梯度、目标单调；在仿真训练窗上确定 E4 的 λ_reg（固定到真实阶段）；记录尾部/方差行为（不预设 Softplus 优）。
  2. **真实 6 鼠开发面板配对**：训练窗 `fit_bins=440`（仅 12 探针列拟合，`k=4`）；评价窗 `eval_bins=280`、`origins=480..668 step4`、`horizon=8`；同动物同探针配对比较 E0–E4。所有模型使用同一数据加载、同一 PIT 种子前缀与同一评价公式。
- 评价指标（均输出到 cell）：逐点 NLL/CRPS 替代用 NLL、随机化 PIT（PIT 均值/方差/KS）、条件均值与条件方差/Fano、尾部概率 `(10,20,50,100,200)` MAE、超阈概率与计数分位数；自由生成模拟（固定新种子前缀）产生均值相对误差、Fano、lag-1 ACF 误差、空间协方差相对 Frobenius 误差、PSD 对数谱误差；所有指标同时按 h4/h8/all 记录。
- 门：G-PROTO/G-DATA/G-SIM-GRAD/G-SIM-MONO/G-FIT-FINITE/G-MONO/G-REPRO/G-CAUSAL/G-FIN；不设置“E1 必须胜 E0”的门。

## 4. P0-F：多目标概率验收门（不把指标任意加权成总分）

- 输入：只读 P0-E 新归档 cells/score（不重跑拟合）；同一动物、同一探针对比 E0 与候选 E1–E4。
- 评价层覆盖：条件均值（MSE、Poisson deviance）、边际概率（NLL、CRPS 由 PMF 计算或 NLL/PIT代理）、条件方差（标准化残差、解析方差误差）、尾部（超阈概率、计数分位数）、联合依赖（P0-E 空间协方差与 ACF/PSD）、自由生成（均值/Fano/ACF/PSD/空间协方差）、数值稳定性（有限性、目标单调、种子复现误差边界）。
- 预注册安全/非劣效门（候选模型对 E0，按动物计数；阈值不事后修改）：
  1. **S-NLL**：队列中位 NLL 不劣于 E0+`0.02`，且严格改善的动物数 `≥4/6`；
  2. **S-TAIL**：尾部 MAE 队列中位数 ≤ E0+`0.01`，且最大尾部绝对概率误差 ≤ `0.10`；
  3. **S-VAR**：自由生成 Fano 不超过 E0 的 `2.0` 倍且不超过硬上限 `10.0`；条件方差相对误差不超过 E0+`0.25`；
  4. **S-MEAN**：自由生成均值相对误差中位数 ≤ E0+`0.05` 且 ≤ `0.25`；
  5. **S-PIT**：PIT 均值 `∈[0.40,0.60]`、PIT 方差 `≥0.05`（队列中位数）；
  6. **S-CAL**：标准化残差/均值偏差分别报告，不以单一 `std_resid_sq>1` 判定方差失败（遵循 P0-A errata 公式）。
- Pareto 规则：在 `(NLL↓, tail MAE↓, |cond variance error|↓, free Fano error↑, free mean error↓)` 五维上标记每动物的非支配模型；同时报告队列非劣效门通过向量。**禁止**用加权总分掩盖某维数量级恶化（如 NLL 改善但生成 Fano 恶化一个数量级）。
- 门：G-PROTO/G-DATA/G-METRIC/G-PARETO/G-GATE/G-REPRO/G-FIN；输出 `verdict`、通过向量及失败原因，`scored=false`、`promotion="none"`。

## 5. 只读边界与披露

- 既有 P0-A/B/C/P1 归档保持只读；`P0-A` 报告错误由新 errata 文件纠正，不覆盖原报告。
- P0-E/P0-F 使用同一批 6 鼠的不同端点/维度，不构成独立队列复现，不声称外部验证或新实验室复现。
- 真实 6 鼠 P1 联合漂移拟合未授权、未执行；不重跑旧 P0/P1 的 cells、score、validation。所有阈值、种子前缀、模型定义在本设计及协议 JSON 中预注册。
