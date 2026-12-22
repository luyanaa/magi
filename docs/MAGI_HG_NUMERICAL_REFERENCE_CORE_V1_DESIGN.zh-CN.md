# MAGI Numerical Reference Core v1 设计与预注册协议

状态：新协议设计，只新增文件，不改写任何旧 FAIL、旧协议、旧设计、旧结果或旧报告。
本文件冻结后不得修改；执行参数以 `results/magi_hg/nrc_v1_protocol.json` 为准。

## 0. 范围、只读边界与 HOLD

- 分支：`exp/magi-v2-sync-objective`；本协议只在 `experiments/magi_hg_round/`、`scripts/`、`results/magi_hg/`、`docs/` 新增文件。
- 旧冻结：以下 27 项 SHA-256 必须保持与 `experiments/magi_hg_round/p0klmnop_common.py::EXPECTED_FROZEN` 一致（由 `nrc_v1_common.EXPECTED_FROZEN` 固定并在冻结脚本、各模块初始化、validation 中逐项复核）：
  - 旧 P0 设计/协议/结果：`docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md`、`docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md`、`results/magi_hg/p0defg_protocol.json`、`docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md`、`results/magi_hg/p0e_emission_ablation_sim.json`、`docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md`、`docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md`、`results/magi_hg/p0hij_protocol.json`、`docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_RESULTS.zh-CN.md`、`results/magi_hg/p0h_stationary_calibration_score.json`、`results/magi_hg/p0h_stationary_calibration_validation.json`、`results/magi_hg/p0i_laplace_direct_score.json`、`results/magi_hg/p0i_laplace_direct_validation.json`、`results/magi_hg/p0j_mismatch_decomposition_score.json`、`results/magi_hg/p0j_mismatch_decomposition_validation.json`、`results/magi_hg/p0d_quadrature_tail_audit_score.json`、`results/magi_hg/p0d_quadrature_tail_audit_validation.json`。
  - 旧冻结模块/脚本：`experiments/magi_hg_round/m6_plds.py`、`experiments/magi_hg_round/p0defg_common.py`、`experiments/magi_hg_round/p0e_emission_ablation.py`、`experiments/magi_hg_round/p0g_optimizer_audit.py`、`experiments/magi_hg_round/p0d_quadrature_tail_audit.py`、`experiments/magi_hg_round/p0hij_common.py`、`experiments/magi_hg_round/p0h_stationary_calibration.py`、`experiments/magi_hg_round/p0i_laplace_direct.py`、`experiments/magi_hg_round/p0j_mismatch_decomposition.py`、`scripts/magi_hg_p0hij_freeze_protocol.py`。
- 上一轮只读 artifact（`OLD_READONLY` 固定 SHA）：旧 P0-K..P0-O/P0-D v2 score/validation、旧 `p0klmnop_protocol.json`、旧设计/旧报告，以及 `UCLA034` P0-H cell、`UCLA034_E3_frozen` P0-N cell、`sim_d2` P0-O/P0-I cell。以上只读，任何新模块只读导入/读取，不修改、不覆盖。
- 真实 6 只小鼠联合漂移拟合继续 HOLD：所有新 JSON 顶层固定 `real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`。
- 严格区分“同一 6 只小鼠、不同端点/维度”与“独立队列复制”；本轮一切真实数据诊断均为同一 UCLA034 的端点/坐标诊断，不是新独立队列验证。
- 本轮禁止：扩大潜在维数、增加旧 P0-A seed、用 P0-A 积分 decoder 替换 decoder、把 0.20 改为 0.201、导入/调用旧 `p0d_quadrature_tail_audit.py` 的 `_Quadvals`/`_quad_tail_scalar`/`_sb_tail`/`C.quadrature_tail_batch` 作为参考。旧积分函数 `K.mixture_predictive_stable`/`K.stationary_moments_stable`/`K.poisson_tail_upper`/`K.nb_tail_upper` 只作为“旧实现”候选，与独立参考分别对照。
- 旧 P0-M 统计解释纠正：旧报告 `docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_RESULTS.zh-CN.md` §3 第 201 行“单 seed 最大 z 仍超 3…不能归因为蒙特卡洛抽样误差”是错误解释；正确表述仅为“冻结的逐项门控未通过，尚未排除正常抽样波动”。旧报告/旧 FAIL 原样保留，本协议不改写旧文本，只在新结果报告中明确纠正。

## 1. Phase 1：Numerical Reference Core（固定 d=1/2、少量神经元、短序列）

Phase 1 不添加新发射函数、不添加新漂移模型、不提高潜在维数。所有小例的 `Y` 与参数直接写入冻结协议，禁止运行时随机生成，以保证可重现。

### 1.1 小例与参数打包

- 打包顺序统一为：`A` 行主序 `k*k`；`Q` 下三角（含对角）行主序 `k(k+1)/2`；`V0` 同 `Q`；`mu0` `k`；`C` 行主序 `n*k`；`b` `n`；E3 追加 `log_r` `n`。`unpack_params(flat,k,n,model)` 为唯一解码，重构对称 `Q/V0`。
- 小例（协议内 `small_cases`）：
  1. `E1_d1_T6_n2`：E1(softplus/Poisson)，`k=1,n=2,T=6`，`Y=[[0,1],[1,0],[2,1],[0,2],[1,1],[1,0]]`。
  2. `E3_d1_T6_n2`：E3(softplus/NB)，`k=1,n=2,T=6`，`Y=[[0,1],[2,0],[3,1],[1,2],[0,3],[2,1]]`。
  3. `E1_d2_T4_n2`：E1，`k=2,n=2,T=4`，`Y=[[0,1],[1,2],[0,1],[2,0]]`。
  4. `E3_d2_T4_n2`：E3，`k=2,n=2,T=4`，`Y=[[1,0],[2,3],[0,2],[4,1]]`。
- 参考参数 `theta_eval`（四例共享数值；E1 不含 `log_r`）：
  - d=1：`A=[[0.6]]`，`Q=[[0.25]]`，`V0=[[0.3]]`，`mu0=[0.2]`，`C=[[0.8],[-0.5]]`，`b=[-0.2,0.3]`；E3 `r=[2.0,5.0]`。flat E1 `[0.6,0.25,0.3,0.2,0.8,-0.5,-0.2,0.3]`；E3 追加 `[log2,log5]`。
  - d=2：`A=[[0.5,0.1],[0.0,0.4]]`，`Q=[[0.18,0.04],[0.04,0.25]]`，`V0=[[0.20,0.03],[0.03,0.15]]`，`mu0=[0.3,-0.2]`，`C=[[0.7,-0.3],[-0.2,0.6]]`，`b=[0.1,0.4]`；E3 `r=[2.5,4.0]`。flat 顺序按 §1.1。
- 采样时间步 `DT=0.25`；`LMAX=500.0`。

### 1.2 发射 PMF / 尾部的高精度一维自适应积分参考

- 参考实现：mpmath 1.3.0，`mp.dps=50`。Poisson 上尾 `P(Y>=k)=∫_0^λ t^{k-1}e^{-t}/Γ(k) dt` 用 `mp.quad` 对正 gamma 密度在 `[0,λ]` 做自适应积分，并与 `mp.gammainc(k,0,λ,regularized=True)` 交叉核验（两者差须 ≤1e-30）。NB 上尾 `P(Y>=k)`（参数 `λ` 与 `r`）为 `∫_0^{λ/(λ+r)} t^{k-1}(1-t)^{r-1}/B(k,r) dt`，用 `mp.quad` 对 beta 密度自适应积分，并与 `mp.betainc(k,r,0,p,regularized=True)` 交叉核验（差 ≤1e-30）。PMF `P(Y=k)=P(Y>=k)-P(Y>=k+1)`，并与 `exp(-λ)λ^k/k!` 或 `Γ(k+r)/(Γ(r)k!) (r/(r+λ))^r (λ/(r+λ))^k` 交叉核验。
- 固定测试网格：
  - Poisson：`k∈{0,1,2,5,10}`，`λ∈{0.25,1.3,4.2,12.0}`（20 点）。
  - NB：`k∈{0,1,3,7}`，`r∈{0.7,2.5,8.0}`，`λ∈{0.4,1.7,6.5}`（36 点）。
- 旧/新算法分别对照独立参考，不互相对比：
  - 旧实现 `K.poisson_tail_upper(k,λ)`、`K.nb_tail_upper(k,r,λ)`、直接公式 PMF，逐点对 mpmath 参考。
  - 新实现 `nrc_v1_phase1.poisson_pmf_new/poisson_tail_new/nb_pmf_new/nb_tail_new`（独立 `scipy.special.xlogy/gammaln` 编写，不复用旧函数）逐点对 mpmath 参考。
  - 稳定尺度误差：`abs_err` 与 `scale_rel_err = abs_err / max(abs(ref), 1e-12)`，同时记录 `ref`、`abs_err`、`scale_rel_err`；门控同时要求 `abs_err <= 1e-12` 与 `scale_rel_err <= 1e-9`。
- 旧 P0-D 错误定位：只读源码审计已确认旧 `p0d_quadrature_tail_audit._sb_tail`、`_quad_tail_scalar` 与 `p0defg_common.quadrature_tail_batch` 使用 `gammaincc`（对应 `P(Y<k)`），而 Poisson 上尾需 `gammainc`。本协议禁止调用这些函数作为参考；新结果中仅记录源码审计结论及新旧参考对照，不重跑旧判定。

### 1.3 旧/新积分预测混合分布与解析矩

- 取 d=1 小例 E1/E3 参数，取一个探针 `y∈{0,1,2}`，独立高精度参考：
  - 预测概率 `∫ pmf(y|η(z)) N(z;0,Pinf) dz` 用 mpmath `mp.quad` 对 z 在 `[-12,-4,-1,0,1,4,12]` 自适应积分（softplus 用 `mp.log1p(mp.exp(-abs(x)))+max(x,0)`）。
  - 分别计算旧 `K.mixture_predictive_stable(params, model, probe_y, order=64/512)` 与新 `nrc_v1_phase1.mixture_predictive_new`（独立实现，标准正态 e^{-z²/2} 归一化积分）相对同一 mpmath 参考的误差；门控对 old order=512 与 new order=512 各自要求 `abs_err<=1e-6` 且 `scale_rel_err<=1e-6`，同时记录 order=64 误差（仅诊断，不门控）。
- 解析矩独立参考与模拟：
  - d=1：`stationary_mean/var` 由 mpmath 对标准正态 z 做 `mp.quad` 参考（每个神经元/每阶矩，区间 `[-12,-4,-1,0,1,4,12]`）；旧 `K.stationary_moments_stable(order=128/256/512)` 与新 `nrc_v1_phase1.stationary_moments_new(order=256)` 分别对照 mpmath 参考，门控 `abs_err<=1e-6` 且 `scale_rel_err<=1e-6`（对 order=512 旧实现、新实现 order=256 均要求，order=128 仅诊断）。
  - d=2：用 numpy `np.polynomial.hermite.hermgauss(256)` 张量积（512 节点/维=262144 点，独立于旧 `roots_hermitenorm`）计算参考矩；旧 `K.stationary_moments_stable(order=512)` 与新实现 order=256 各自对照，门控 `abs_err<=1e-5` 且 `scale_rel_err<=1e-5`。
  - 大样本独立模拟：对 d=1 E1/E3 与 d=2 E1/E3 参数，固定新前缀 `nrc_v1_phase1_v1`，生成 `N=20000` 个独立稳态样本（`z~N(0,Pinf)`，`Y` 由对应 Poisson/NB 发射生成；E3 NB 使用 Gamma-Poisson 等价 `rng.gamma(shape=r,scale=lam/r)` 后 `rng.poisson`，`lam` 截断 `[0,1e7]`），计算样本均值/方差对解析参考的 `z` 值（分母为样本 SE，`max(se,1e-15)`）；门控 `max|z|<=5` 且 `abs_err<=0.05*max(abs(ref),1.0)`，记录样本量、SE 与 z。

### 1.4 潜在后验的独立参考推断

- d=1 网格参考（`d1_grid_posterior`）：取 `E1_d1_T6_n2` 与 `E3_d1_T6_n2` 的 `Y`/参数，网格 `M=401` 与 `M=801` 覆盖 `[-6,6]`；用确定性前向-后向网格积分（转移密度 `N(z_t; (A z_{t-1})_u, Q)`、先验 `N(z_0; mu0, V0)`、发射用协议中的 softplus/Poisson/NB 概率）计算每个时刻边缘后验均值/方差，与网格加细参考对比 `max abs(mean/var)`；门控 `grid_refine_diff<=1e-4` 且全部有限。
- d=2 独立参考（`d2_joint_grid_posterior`）：取新固定小例 `P_ref_d2_T2_n2`（`k=2,n=2,T=2`，参数为 §1.1 d=2 E1/E3 参数，`Y_E1=[[0,1],[2,0]]`、`Y_E3=[[1,0],[3,2]]`），每个维度 31 点（粗）与 41 点（细）网格覆盖 `[-5,5]`，直接枚举 `(z0,z1)` 联合网格（41^4=2.8M 点）计算后验均值/方差（E1 与 E3 各一例）；门控细网格相对粗网格 `max abs(mean/var)<=2e-3` 且有限。禁止用 Laplace 自身充当参考。
- Laplace 后验对照（仅诊断与定位）：对上述 d=1/d=2 小例，比较 `nrc_v1_laplace_ref` 的 exact-Hessian 协方差 `H^{-1}`、Fisher 协方差 `H_fisher^{-1}` 与网格参考的均值/方差差；记录绝对差与稳定尺度差，不要求 Laplace 等于网格参考（其差正是近似误差），但门控要求两种协方差均有限且密度矩阵最小特征值>0。

### 1.5 Laplace 目标隐式微分参考（独立 torch autodiff）

- 目标：`F(θ)=ℓ(zhat(θ),θ) - 1/2 log det H(zhat(θ),θ) + (Tk/2)log(2π)`，其中 `ℓ` 为 logjoint，`H=-∂²ℓ/∂z²` 为精确观测 Hessian；模式满足 `g_z=∂ℓ/∂z=0`。同时独立计算 Fisher 近似 `H_fisher` 与 `F_fisher=ℓ-1/2 log det H_fisher+(Tk/2)log(2π)`，二者不得混淆。
- 独立 AD 参考：PyTorch 2.14 float64，`torch.set_num_threads(1)`；`logjoint` 支持 E1(softplus/Poisson) 与 E3(softplus/NB)，`z_flat.reshape(T,k)`；精确模式用 Newton + 回溯线搜索至 `gz_inf<=1e-10`（最多 80 次），记录迭代、残差、最小特征值、边界/floor 状态。
- 直接项审计（fixed-z）：`g_fixed_ex = ∂_θ ℓ(zhat,θ) - 1/2 ∂_θ log det H_exact(zhat,θ)`，其中 `∂_θ log det H` 含直接 `∂_θ H` 贡献；AD 结果与固定 `zhat` 下 `F_fixed(θ)` 的中心有限差分（`eps` 取 `1e-6`，并记录 `1e-5/1e-6/1e-7` 稳定性）对比，门控 scaled max abs diff <=1e-6。
- 隐式项审计（profile）：`dzhat/dθ = H^{-1} ∂²_{θz} ℓ`（AD 中 `autograd.grad(logjoint(zc,θ), zc, create_graph=True)` 后对 θ 求 jacobian；`zc=zhat.detach().requires_grad_(True)`），`g_impl_ex = -1/2 (∂_z log det H)^T dzhat/dθ`，总梯度 `g_total_ex=g_fixed_ex+g_impl_ex`；与重解模式后的 `F_exact(θ)` 中心 FD 对比，门控 scaled max abs diff <=2e-5；记录 `implicit_abs`、`implicit_ratio = max|g_impl|/max(|g_fixed|,1e-12)` 与隐式项是否非零（要求四例中至少 E1 与 E3 各一处 `implicit_ratio>=1e-8`，证明审计覆盖该项）。
- 坐标不变性：对 d=1 两例，把参数变换为白化坐标（`Pinf=I`，`L=chol(Pinf)`），分别重算模式、exact Hessian/logdet、F、AD 总梯度；门控 `|F_orig-F_white|<=1e-8`（稳定尺度 `<=1e-10`）、`|logjoint_orig+T logdet L - logjoint_white|<=1e-8`、方向导数（沿同一组 4 个固定单位参数方向）差 `<=1e-6`。记录 `logdet_exact` 与 `logdet_fisher` 及其差。
- `UCLA034 E3_frozen` 诊断（同一小鼠、同一 `Yfit`，非独立复制）：
  - 只读读取 `/tmp/magi_p0_counts_cache.npz` 的 `UCLA034_Yfit`（440×12 int64，raw-bytes SHA-256 `8eeb10cdce58f6ab39fdf89015ca7631e9de631ba2791107693735b0db7c1dfa`）与旧 P0-H cell 中 E3 参数（只读派生），并核验旧 P0-H/P0-N cell SHA。
  - 用解析块三对角精确 Hessian（对角块 `Σ_u h_eta[t,u] C_u C_u^T + A^T Q^{-1}A + Q^{-1}`，邻块 `-Q^{-1}A`；NB `h_eta = r(r+Y)λ/(r+λ)^2 l1² - r(Y-λ)/(r+λ) l2`）与 Fisher 权重块分别构造 Hessian；计算模式（L-BFGS 预热 + exact-Hessian Newton，`gz_inf<=1e-8`）与 exact/Fisher logdet/objective；独立验证块 Hessian 对随机方向 HVP 与有限差分梯度在 `<=1e-5` 相对误差内，且在小切片与 torch AD Hessian 一致。
  - 记录原始坐标与白化坐标的 `F_exact_orig/white`、`F_fisher_orig/white`、`logjoint` 与 `T logdet L` 分解、`logdet_exact_orig/white`、`logdet_fisher_orig/white`、模式残差 `gz_inf`、Hessian 最小/最大特征值（用高斯-赛德尔/块递推或显式小块特征值估计；至少报告 logdet 与块对角最小特征值）、边界/floor 触发。
  - 门控 `P1-UCLA-LOCATE`：所有量有限；exact 目标白化不变性 `abs_diff<=1e-6` 且 `scale_rel<=1e-9`；旧 P0-N 绝对差 `3.698292130138725e-05` 与相对差 `3.864423740590802e-09` 原样只读记录；结论必须表述为“旧差值是数值模式/收敛精度定位，不足以作为观测概率律改变证据”，不得修改旧 P0-N 判定。
- `sim_d2:ref:I3` 只读诊断：读取旧 P0-O/P0-I cells，记录 `model=E0,d=2,T=240,n=8`、旧 `gz_inf=1.5692718235982284e-09`、200 次严格迭代 `converged=false`、`delta_max=7.0753e-16`、`fixedz_ok=false/profile_ok=false`、`passing_eps=[]`、`v0_min_eig=3.6076065000908796e-08`、扰动后 `fixedz/profile_perturbed_min_v0_eig=-9.999638968848433e-04`、`floor_triggered_eps_count` 5/4、`V0` logdet 梯度范数与 fixed 梯度范数比，`raw_chain_fd_compat.ok=true, reference_only=true`。该位置标记 `reference_only=true`、`is_strict_optimization_truth=false`，不把旧多起点结果当严格优化真值；门控 `P1-I3-DIAG` 只要求只读 SHA/字段完整且上述标记正确，不提升为 PASS/真值。

### 1.6 Oracle 块估计器参数恢复

- 固定合成设置：`E1(softplus/Poisson), d=1, n=2, T=20, R=100` 条独立轨迹；真值 `A=[[0.6]],Q=[[0.25]],V0=[[0.3]],mu0=[0.2],C=[[0.8],[-0.5]],b=[-0.2,0.3]`；随机前缀 `nrc_v1_phase1_v1`（parts `oracle,rep,d`）。
- 数据生成：每条轨迹 `z0~N(mu0,V0)`；`z_{t+1}~N(A z_t,Q)`；`Y_t~Poisson(DT*softplus(C z_t + b))`；单条轨迹单 draw 独立 RNG，全部固定种子。
- Oracle 块估计器：
  - 潜变量块（给定真值 z）：`A_hat=(Σ_t z_{t-1} z_t)/(Σ_t z_{t-1}²)`（逐轨迹，再对 R 轨迹平均）；`Q_hat` 为创新残差平方均值（同样逐轨迹平均）；`mu0_hat=mean(z0)`、`V0_hat=mean((z0-mu0_hat)²)`。
  - 发射块（给定真值 z 与 Y）：对 `(C,b)` 做 Poisson 负对数似然最小化（L-BFGS-B，解析梯度，初始为真值），对真值 `r` 或 E1 无 `r`；输出 MLE。
- 门控 `P1-ORACLE`：所有估计有限；`|A_hat-0.6|<=0.05`、`|Q_hat-0.25|<=0.1`、`|mu0_hat-0.2|<=0.15`、`|V0_hat-0.3|<=0.15`、`max|C_hat-C_true|<=0.15`、`max|b_hat-b_true|<=0.15`，并记录标准误/偏差；该测试仅用于算法参数可恢复性上限，不授权真实面板联合拟合。

### 1.7 Phase 1 门控汇总

`scientific_gates`：
- `P1-EMIT-REF`：§1.2 Poisson/NB 新旧实现均满足独立参考门控。
- `P1-QUAD-REF`：§1.3 旧 order=512 与新 order=512 预测混合/解析矩均满足独立参考门控。
- `P1-LAPLACE-AD`：§1.5 四小例 exact AD vs FD、定向/驻点、坐标不变性全过。
- `P1-UCLA-LOCATE`：§1.5 UCLA034 精确定位门控通过（观测/snapshot 有限、白化 exact 不变性满足）。
- `P1-POSTERIOR-GRID`：§1.4 d=1/d=2 网格加细收敛且 Laplace 协方差正定有限。
- `P1-GEN-MOMENTS`：§1.3 大样本模拟 z≤5 与解析误差门控。
- `P1-ORACLE`：§1.6 参数恢复门控。
- `P1-I3-DIAG`：§1.5 sim_d2 I3 只读诊断完整且 reference-only 标记正确。
- `P1-ALL = AND(P1-EMIT-REF, P1-QUAD-REF, P1-LAPLACE-AD, P1-UCLA-LOCATE, P1-POSTERIOR-GRID, P1-GEN-MOMENTS, P1-ORACLE, P1-I3-DIAG)`。

## 2. P0-M 参数化 bootstrap 联合零分布（新协议，不改旧判定）

- 旧观测网格固定为 12 个 cell（6 动物 `UCLA034, ZFM-02373, ZM_2241, ZM_2240, CSH_ZAD_029, KS094` × 2 arms `H0, E3_frozen`）× 3 seeds × 12 probes × 2 stats（`z_mean,z_var`）= 864 个 |Z| 值；不事后加入 `z_half`、`lags` 或 `pooled`。旧观测 `T_obs=max|z|=3.625499126557942`（UCLA034_H0，只读来自旧 P0-M cells，另核对每 cell 计算的全局 max 一致，容差 1e-12）。
- Null 模型：固定使用各旧 P0-H cell 对应 arm 的冻结参数与模型（H0=Poisson, E3_frozen=E3 NB），不重拟合、不改参数/时间步/步数/采样数；`steps=1024, draws=128, seeds=3, DT=0.25`；解析矩 `analytic_mean/var` 使用旧 P0-M 同口径 order=1024（在协议 JSON 中固化每 cell 的 `ref_mean/ref_var` 数值，不运行时重算解释差异）。
- 每次 bootstrap replicate `b∈{0..B-1}`：对 12 cells × 3 seed indices × 128 draws，用新前缀 `nrc_v1_p0m_boot_v1` 按 `seed_for(prefix, animal, arm, seed_index, draw)` 生成独立 `default_rng`，严格复刻旧 `p0m._simulate_one` 语义（`Lp=chol(Pinf)`, `Lq=chol(Q)`, `eps=rng.standard_normal((steps,k))`, `z0=Lp@eps0`, `z_t=A z_{t-1}+Lq eps_t`, `eta=z C^T+b`, softplus/exp link, `lam=clip(DT*g,0,1e7)`, Poisson `rng.poisson(lam)`；NB 每神经元 `rate=rng.gamma(r_u, lam_u/r_u)` 后 `rng.poisson(clip(rate,0,1e7))`）。
- 每个 replicate 计算所有 36 个 seed 的 `gen_mean/gen_mean_se=std(d_means,ddof=1)/sqrt(128)`、`gen_var/gen_var_se`，然后 `Z=(gen-analytic)/max(se,1e-15)`，取 `T_b=max|Z|` 覆盖 864 值。
- 预注册规模与判定：`B=200`，`alpha=0.05`，固定随机种子前缀；不做自适应停止/事后加 B。计算 `p=(1 + #{T_b >= T_obs})/(B+1)`，`q95=np.quantile({T_b},0.95,method='linear')`（同时报告 `max T_b`、`q90/q95/q99`、均值、标准差）。`P2-MAXT`（联合校准门）定义为 `p>0.05` 且 `T_obs<=q95`。
- 输出必须区分：旧逐项 `M-MC` 门控 FAIL（原样引用、不改）、旧观测 `T_obs`、bootstrap 联合零分布分位数与 p 值；并明确若 `P2-MAXT=true` 只能说明“不能拒绝正常抽样波动”，不能反推旧逐项门控通过；若 false 也只是新联合校准门失败。
- 实现与运行：`nrc_v1_p0m_bootstrap.py` 使用多进程（最多 6 worker，OMP/MKL/BLAS 线程=1），记录实际耗时、总 draws、每 cell T 分位数与全局结果；不修改旧 P0-M 文件。预算异常时也不调 B/alpha；若运行超时则保留已完成中间诊断并如实报告失败原因（不作为通过）。

## 3. Phase 2：验收门控重设计

新门控文件 `nrc_v1_gates.py` 读 Phase 1/2 结果并独立重算汇总，不改旧判定。门控定义：
- `P2-EMIT-REF`：Poisson/NB 尾部与 PMF 对 mpmath 独立参考（绝对误差 `<=1e-12` 且稳定尺度相对误差 `<=1e-9`）；新旧实现各自对参考，不互相对比；禁止调用旧 P0-D 错误尾部函数。
- `P2-QUAD-REF`：预测混合/解析矩对独立高精度参考（绝对+稳定尺度门控，见 §1.3）；新/旧积分各自独立比较。
- `P2-RESID-MOM`：条件残差矩检查：固定 d=1 E1/E3 参数，对 z 网格分箱（按预测条件均值分为 5 个等概率分位箱），每箱用 `N=20000` 独立模拟样本计算残差 `(Y-μ(z))/sqrt(v(z))` 的均值/方差及标准误；每箱 `|mean_z|<=5` 且 `|var_ratio-1|<=0.08`（或基于 SE 的 `|z|<=5`，两者同时记录）；不将条件方差与总经验方差直接比较。
- `P2-RELIABILITY`：可靠性曲线：对 count PMF 的 PIT（随机化 PIT 或分级 CDF 在真实生成样本），在 `N=20000` 样本上按 20 等宽概率箱检查经验频率与名义概率差 `<=0.05`（且分箱 SE 检验 `max|z|<=5`）；同时给出 Laplace/独立参考的 predictive reliability 校准差（诊断），不用训练目标 NLL 提升替代。
- `P2-MAXT`：§2 的 bootstrap max-T 联合门控（`p>0.05` 且 `T_obs<=q95`）。
- `P2-PROB-SCORE`：独立测试概率分数：在固定 held-out 合成短序列上用独立参考概率分布计算平均 predictive NLL/对数分数与 PIT 校准，不与训练目标混淆；门控要求分数有限、校准 `max|PIT_cdf diff|<=0.05`（使用独立生成样本 `N=20000`），并记录 Laplace 预测分数与独立网格参考分数的差（诊断，不要求 Laplace 胜出）。
- `P2-DIRECTIONAL`：统一坐标方向导数与驻点检查：在 Phase 1 `/tmp` 自由的四小例与 d=1 白化坐标中，比较同一组固定参数方向的 AD 方向导数 vs 中心 FD；另外检查 `gz_inf<=1e-8`；不使用跨坐标梯度范数直接比较。
- `P2-WHITEN-LOCATE`：UCLA034 E3 精确定位：exact 目标白化不变性 `abs_diff<=1e-6` 且 `scale_rel<=1e-9`；记录旧 P0-N `3.698e-5` 与 exact/Fisher `logdet`、模式残差、边界/floor；不得据此声称白化改变概率律。
- `P2-I3-REFONLY`：`sim_d2:ref:I3` 只读诊断保持 `reference_only=true, is_strict_optimization_truth=false`，不进入优化真值/推广。
- `P2-ALL` = AND(以上十一项)；`phase3_entry_allowed = P1-ALL and P2-ALL`。

## 4. Phase 3（仅条件列出，本轮不启动）

只有当 `phase3_entry_allowed=true` 时，才允许在后续独立新协议中重启：
1. NB 方差预算联合估计（不得提前运行或改旧结果）；
2. H2 再验证；
3. 共享状态/独立漂移可识别性分析。

本轮所有模块不得执行真实 6 小鼠联合漂移拟合；`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false` 始终为真。Phase 3 条件是门控逻辑，不代表本轮已授权。

## 5. 产物、CLI、校验与提交

新增文件（全部新文件，禁止改旧文件）：
- `docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md`（本文件，冻结 SHA 写入协议）。
- `results/magi_hg/nrc_v1_protocol.json`（冻结协议；顶层含合规字段）。
- `scripts/magi_hg_nrc_v1_freeze_protocol.py`：生成协议并校验 27 frozen + `OLD_READONLY` SHA；冻结后不改。
- `experiments/magi_hg_round/nrc_v1_common.py`：SHA/JSON/seed/参数打包/小例/门控公共工具。
- `experiments/magi_hg_round/nrc_v1_laplace_ref.py`：torch AD 小例、UCLA034 精确/Fisher 诊断、sim_d2 I3 只读诊断。
- `experiments/magi_hg_round/nrc_v1_phase1.py`：mpmath 发射/混合/矩参考、d=1/2 后验网格、生成模拟、Oracle 块估计。
- `experiments/magi_hg_round/nrc_v1_p0m_bootstrap.py`：P0-M 参数化 bootstrap max-T。
- `experiments/magi_hg_round/nrc_v1_gates.py`：Phase 2 门控汇总与独立 validation。
- 结果与 validation JSON 命名：`results/magi_hg/nrc_v1_laplace_ref_score.json` / `_validation.json`、`nrc_v1_phase1_score.json` / `_validation.json`、`nrc_v1_p0m_bootstrap_score.json` / `_validation.json`、`nrc_v1_gates_score.json` / `_validation.json`；可加 cell 目录仅新增文件。
- CLI：每个模块支持 `run` 与 `validate`（可选 `--quick` 仅用于 smoke，正式结果不带 quick）。每个输出/validation 顶层必须包含 `scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`all_finite`、`protocol_sha256`、`design_sha256`、`frozen_checks` 摘要；validation 独立读回输出 JSON，重算 SHA/顶字段/有限性/门控汇总并写 `all_checks_pass`（仅结构/复算；科学门可为 false）。
- 原子写 JSON（临时文件+replace），禁止 NaN/Inf；不得提交 `.npz`、`*.tmp`、`__pycache__`。
- 运行解释器：仓库根 `PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments.magi_hg_round.<module> <cmd>`。
- 提交：仅用 eval `commit` 提交新文件，随后 `git -c http.version=HTTP/1.1 push origin HEAD:exp/magi-v2-sync-objective`；核验远端 HEAD 与工作区干净。
- 中文结果报告：`docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_RESULTS.zh-CN.md`，包含证据、旧 P0-M 解释纠正（不改旧文件）、UCLA034 E3 数值定位、exact vs Fisher Hessian 差异、全部 FAIL/限制、同一 6 鼠 caveat、旧 FAIL/只读 SHA 未变与新文件 SHA。
