# MAGI-HG ETGI v2 D1-R Phase 2 设计文档（冻结前稿）

**阶段名称**：`D1-R Phase 2 — 高阶 Laplace / Exp-NB 过离散 / d=2 扩展 / R5 非对数凹 NB 审计`  
**状态**：待冻结执行；非正式 score；不 promotion；不运行 P1 / P2 / 真实面板联合拟合。  
**前置保护**：严格保留 `v1`（11 项）、`P0`（15 项）、`D1`（4 项）与 `D1-R Phase 1`（4 项）全部既有产物只读不变。

---

## 1. 科学目标（承接 Phase 1 决定性发现）

Phase 1 在 `d=1 Exp-Poisson` 上证实：在低计数稀疏区（`d1_sparse`, `M=3`），一阶 Laplace 存在**不随 $T=5000$ 或 $N=50$ 消失的 `-35%` 系统性 $A$ 偏差与 `V0` 坍缩**，而精确 1D 网格 MLE 无偏恢复真值。Phase 2 通过四个独立隔离模块回答下一步核心科学问题：

1. **P2-A（高阶 Laplace 修正）**：在 `d=1 Exp-Poisson` 上，精确 $O(T)$ 二阶 Edgeworth 修正（`Laplace-2`）与 CRN 对偶重要性采样（`Laplace-IS`）能否消除低计数渐近偏差与 `V0` 坍缩？
2. **P2-B（`Exp-NB` 过离散耦合）**：引入负二项过离散参数 $r_j$（严格对数凹），检验 `Laplace-1`、`Laplace-2` 与精确网格 MLE 在 `hi_snr`/`d1_sparse` 与 $T\in\{200,1000,5000\}, M\in\{3,8\}$ 下的参数恢复及 $r$–潜态方差耦合。
3. **P2-C（`d=2 Exp-Poisson` 维数扩展）**：将严格收缩参数化（SVD $\|A\|_2<0.99$）、$2\times 2$ 块三对角统一 Mode 误差证书、精确伴随 Lyapunov 梯度、`Laplace-IS` 偏差/ESS 诊断及 SMC 因果预测 NLL 扩展至 $d=2$（`M=3,8 × T=200,1000`）。
4. **P2-D / R5（非对数凹 NB 不可行域审计）**：在 `d=1` 下对 `softplus_nb`、`gain_softplus_nb`（`gain=2.0`）和平滑 `exp_linear_nb`（`tau=1.0, smooth_width=0.05`）并排比较 `exact_hess_laplace`（零 jitter 严格精确 Hessian）、`fisher_mode_laplace`（SPD Fisher 搜模 + 模点精确 Hessian 检验并显式标注 `indefinite_at_mode/used_fisher_logdet`）与 `exact_grid`（无需对数凹性的精确参考）。

---

## 2. 数学公式与关键参数化

### 2.1 精确 $O(T)$ `Laplace-2` Edgeworth 修正（`d=1 Exp-Poisson / Exp-NB`）

设三对角 SPD Hessian $H = LL^\top$、$\Sigma = H^{-1}$、对角三/四阶导数 $g_{3,t}, g_{4,t}$。由 Wick 定理：
$$\ell_{\mathrm{Lap2}}(\theta) = \ell_{\mathrm{Lap1}}(\theta) + B_4 + B_{3,1} + B_{3,2},$$
其中：
- $B_4 = -\frac{1}{8}\sum_{t=0}^{T-1} g_{4,t}\Sigma_{tt}^2$；
- $B_{3,1} = \frac{1}{8} v^\top \Sigma v = \frac{1}{8}\|L^{-1}v\|_2^2$，$v_t = g_{3,t}\Sigma_{tt}$；
- 利用三对角逆矩阵精确半可分性 $\Sigma_{s,t} = \Sigma_{t,t}\prod_{k=s}^{t-1} q_k$（$q_k = -L_{k+1,k}/L_{k,k}$），递推 $a_0=0,\; a_t = q_{t-1}^3(a_{t-1}+g_{3,t-1})$，得精确 $O(T)$ 表达式：
  $$B_{3,2} = \frac{1}{12}\sum_{t=0}^{T-1}\Sigma_{tt}^3 g_{3,t}(g_{3,t} + 2a_t).$$

`Exp-NB` 下令 $p = \mathrm{expit}(\log\lambda - \log r)$、$q = 1-p$，则对 $\eta$ 的各阶导数为 $g_1 = (y+r)p - y$、$g_2 = (y+r)pq > 0$、$g_3 = (y+r)pq(1-2p)$、$g_4 = (y+r)pq(1-6pq)$（全部严格对数凹且无 $\lambda+r$ 溢出风险）。

### 2.2 CRN 对偶 `Laplace-IS`（1D 与 2D）

从高斯 Laplace 提案 $\delta = L^{-\top}\epsilon$（$\epsilon \sim \mathcal{N}(0, I)$，对偶配对 $\pm\epsilon$，固定 CRN 矩阵，`K_IS = 512`）抽样：
$$\log w_k = -f(\hat z + \delta_k) + f(\hat z) + \frac{1}{2}\|\epsilon_k\|_2^2, \qquad \ell_{\mathrm{IS}} = \ell_{\mathrm{Lap1}} + \log\left(\frac{1}{K}\sum_{k=1}^K e^{\log w_k}\right).$$
同步报告 `ESS` 与 `ESS_frac = ESS/K_IS` 及蒙特卡洛标准误。

### 2.3 `d=2 Exp-Poisson` 严格收缩参数化与伴随 Lyapunov 梯度

- `canonical_c0` 规范：$C_{0:2,0:2} = I_2$，自由载荷 $C_{2:M}$；
- 严格收缩转移矩阵：$A = R(\theta_1)\mathrm{diag}(\rho_{\max}\tanh s_1, \rho_{\max}\tanh s_2) R(\theta_2)^\top$（$\rho_{\max}=0.99$，确保 $\|A\|_2 < 0.99$）；
- SPD 过程协方差 $Q = L_Q L_Q^\top$；平稳初始协方差 $V_0 = P_\infty$ 满足 $P - APA^\top = Q$，伴随方程 $W - A^\top W A = G_{V_0}$ 给出精确链式贡献 $\Delta G_Q = W$、$\Delta G_A = 2WAP_\infty$；
- 因果预测 NLL：留出 $T_{\mathrm{test}}=200$ 轨迹上运行确定性系统重采样 Bootstrap 粒子滤波（`P = 1024`）。

### 2.4 R5 非对数凹 NB 三体制

在 `softplus_nb`、`gain_softplus_nb`（`gain=2.0`）、平滑 `exp_linear_nb`（`tau=1.0, smooth_width=0.05`）上：
1. `exact_hess_laplace`：严格精确三对角 Hessian 牛顿 + $\frac12\log\det H_{\mathrm{exact}}$，遇非正定显式失败并记录 `first_indef_t` 与 `n_hess_indef_during_opt`（零 jitter）；
2. `fisher_mode_laplace`：严格正定期望 Fisher 曲率 $w_F = \frac{r\lambda}{r+\lambda}l_1^2 > 0$ 搜索模点，再在模点检验 $H_{\mathrm{exact}}$ 正定性；若不定则显式标注 `indefinite_at_mode=True, used_fisher_logdet=True` 并采用 $\log\det H_{\mathrm{Fisher}}$；
3. `exact_grid`：`M_grid=251, zmax=10.0` 精确 1D HMM 网格 MLE（不依赖对数凹性）。

---

## 3. 实验矩阵（`SEEDS = (300, 301, 302, 303, 304)`，共 `480` 条拟合）

- **P2-R0（预言机校验）**：
  1. `Exp-NB`：`d=1` Laplace-1 PyTorch float64 autograd（`<=1e-7`）、Grid Fisher FD（`<=1e-6`）、`200,000` 样本 MC 闭式矩、网格收敛 `161/251/401`；
  2. `Laplace-2`：`O(T)` 递归 vs 稠密 `O(T^2)` `np.linalg.inv(H)`（`Exp-Poisson` 与 `Exp-NB`，误差 `<=1e-12`）；
  3. `d=2 Exp-Poisson`：PyTorch float64 autograd（`<=1e-7`）、FD（`<=1e-5`）、MC 矩、`200,000` 抽样与解耦 `d=2 Laplace-IS` vs 1D 精确网格对标；
  4. `R5` 平滑链接：3 个链接 PyTorch float64 autograd 验证二阶导/Fisher 曲率与网格收敛。
- **P2-A（`130` 条）**：`d=1 Exp-Poisson`（`unit_pinf, local`），`2 anchors × 3 T∈{200,1000,5000} × 3 engines{lap1,lap2,grid} × 5 seeds`（90）+ `2 anchors × T=200 × lap_is × 5 seeds`（10）+ `2 anchors × R4 N=50 × 3 engines{lap1,lap2,grid} × 5 seeds`（30）。
- **P2-B（`120` 条）**：`d=1 Exp-NB`（`unit_pinf, local`），`2 anchors × M=3 × 3 T∈{200,1000,5000} × 3 engines{lap1,lap2,grid} × 5 seeds`（90）+ `2 anchors × M=8 × T=200 × 3 engines{lap1,lap2,grid} × 5 seeds`（30）。
- **P2-C（`50` 条）**：`d=2 Exp-Poisson`（`canonical_c0`），`2 anchors × (M=3,T=200)×(truth,local)`（20）+ `2 anchors × (M=3,T=1000)×local`（10）+ `2 anchors × (M=8,T=200)×local`（10）+ `2 anchors × (M=8,T=1000)×local`（10），每次拟合均附 `Laplace-IS` 偏差/ESS 与 SMC 因果 NLL。
- **P2-D / R5（`180` 条）**：`3 links × 2 anchors × 2 inits(local, hard) × 3 engines(exact_hess_laplace, fisher_mode_laplace, exact_grid) × 5 seeds`（`T=200, M=3, unit_pinf`）。

---

## 4. 门控与停止边界

- **保护门**：`V1-PRESERVE`、`P0-PRESERVE`、`D1-PRESERVE`、`D1R1-PRESERVE`（全部 SHA-256 严格不变）。
- **结构/预言机门**：`D1R2-PROTOCOL`、`D1R2-COMPLETE`（精确 480 条唯一拟合 + P2-R0 全项）、`D1R2-R0-ORACLE`、`D1R2-VALIDATION`。
- **数值门（诚实拆分）**：`D1R2-CONCAVE-NUMERIC`（严格对数凹 `P2-A/P2-B/P2-C` 共 300 条记录的证书/边界护栏通过率）单独评分；`P2-D`（R5 非对数凹 NB）独立汇报 `exact_hess_laplace` 非正定失败率与 `fisher_mode_laplace` 模点不定率，不以 jitter 掩盖失败。
- **停止边界**：完成 Phase 2 运行、验证、评分与 `docs/MAGI_HG_ETGI_V2_D1R2_RESULTS.zh-CN.md` 后停止，不执行 git commit/push，等待用户评审。
