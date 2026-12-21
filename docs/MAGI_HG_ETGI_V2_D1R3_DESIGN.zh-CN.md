# MAGI-HG ETGI v2 D1-R Phase 3 设计文档（冻结前稿）

**阶段名称**：`D1-R Phase 3 — d=2 块三对角精确 O(T) Laplace-2（Exp-Poisson / Exp-NB）与 R5 LM 阻尼精确牛顿审计`  
**状态**：待冻结执行；非正式 score；不 promotion；不运行 P1 / P2 / 真实面板联合拟合。  
**前置保护**：严格保留 `v1`（11 项）、`P0`（15 项）、`D1`（4 项）、`D1-R Phase 1`（4 项）与 `D1-R Phase 2`（4 项）全部 `38` 份既有产物只读不变。

---

## 1. 科学目标（承接 Phase 2 决定性发现）

Phase 2 确立了两条关键机制结论：
1. 在 `d=1` 上，精确 $O(T)$ 二阶 Edgeworth 修正（`Laplace-2`）将低计数 `d1_sparse` 下的一阶 Laplace 渐近偏差压缩 **62×–264×**，并在 `Exp-NB` 下彻底终结“方差盗窃致 $r\to 10^5$ 崩溃”；而在 `d=2 d1_sparse` 上，一阶 `Laplace-1` 出现剧烈过程噪声膨胀（`Q_frob_rel = 4.91–8.01`）且全局静态 `Laplace-IS` 在 $T=1000$（2000 维潜路径）上发生 ESS 坍缩（`0.004–0.022`）。
2. 在 R5 非对数凹 NB 上，`exact_hess_laplace` 优化途中 60%–75% 撞入非正定硬壁，而纯期望 Fisher 搜模在 `exp_linear_nb` 窄弯折（`smooth_width=0.05`）处失去二阶收敛性导致 `6/20` 超 `150` 步上限（旧代码层被统一归为 `init_mode_hessian_not_spd`）。

Phase 3 通过三个高度聚焦的模块彻底解决上述两项瓶颈：
1. **P3-A（`d=2 Exp-Poisson`：`Laplace-2` vs `Laplace-1`）**：将精确 $O(T)$ 半可分 `Laplace-2` 推广至 $2\times 2$ 块三对角 $\mathrm{Sym}^3(\mathbb{R}^2)$ 递归，直接检验能否在 `d=2 d1_sparse` 上消除 `Q_frob` 膨胀并恢复真实 2D 潜动力学。
2. **P3-B（`d=2 Exp-NB`：`Laplace-2` vs `Laplace-1`）**：首次在 `d=2 Exp-NB` 上联合隔离高维潜动力学与逐神经元过离散参数 $r_j$ 的耦合，检验 `Laplace-2` 能否同时阻止 2D `Q` 膨胀与 $r\to 10^5$ 崩溃。
3. **P3-C（R5 阻尼精确牛顿与精确网格解析梯度审计）**：保留零 jitter 原则，升级为 **Levenberg-Marquardt（LM）阻尼精确牛顿搜模 + 模点严格无阻尼 $H_{\mathrm{exact}}\succ 0$ 检验 + 拆分失败码**（`mode_maxiter` / `mode_backtrack` / `mode_hessian_not_spd` / `eval_overflow`），并为 `exact_grid` 补全精确 Fisher 恒等式解析梯度。

---

## 2. 核心数学方法

### 2.1 $d=2$ 块三对角精确 $O(T)$ $\mathrm{Sym}^3(\mathbb{R}^2)$ `Laplace-2` 递推

设负对数联合 $f(z) = f_{\mathrm{prior}}(z) + \sum_{t=0}^{T-1}\sum_{j=1}^M \phi_{tj}(c_j^\top z_t + b_j)$，其中 $z_t \in \mathbb{R}^2$，$f_{\mathrm{prior}}$ 为二次型，故全部三、四阶导数在时间步 $t$ 上严格块对角且为秩 1 对称张量之和：
$$T^{(3)}_t = \sum_{j=1}^M g_{3,tj}\, c_j^{\otimes 3} \in \mathrm{Sym}^3(\mathbb{R}^2), \qquad T^{(4)}_t = \sum_{j=1}^M g_{4,tj}\, c_j^{\otimes 4}.$$

令 $2\times 2$ 块三对角 SPD Hessian 的 Cholesky 分解为 $H = LL^\top$（对角下三角块 $L_t$，次对角块 $B_t = L_{t+1,t}$），Takahashi 块逆得对角块 $\Sigma_{tt} = (H^{-1})_{tt}$。由 Wick 定理，$\ell_{\mathrm{Lap2}}(\theta) = \ell_{\mathrm{Lap1}}(\theta) + B_4 + B_{3,1} + B_{3,2}$：

1. **$B_4$（$O(TM)$）**：
   $$B_4 = -\frac{1}{8}\sum_{t=0}^{T-1}\sum_{j=1}^M g_{4,tj}\,(c_j^\top \Sigma_{tt} c_j)^2.$$
2. **$B_{3,1}$（一次块前代 $Ly=v$，$O(T(M+1))$）**：
   $$v_t = \sum_{j=1}^M g_{3,tj}\,(c_j^\top \Sigma_{tt} c_j)\,c_j \in \mathbb{R}^2, \qquad B_{3,1} = \frac{1}{8}\|L^{-1}v\|_2^2.$$
3. **$B_{3,2}$（精确 $O(T)$ $\mathrm{Sym}^3(\mathbb{R}^2)$ 半可分递推）**：
   由 $L^\top \Sigma = L^{-1}$ 的上三角零块得对所有 $s < t$：
   $$L_s^\top \Sigma_{s,t} + B_s^\top \Sigma_{s+1,t} = 0 \implies \Sigma_{s,t}^\top = \Sigma_{s+1,t}^\top (-K_s), \qquad K_s = B_s L_s^{-1} \in \mathbb{R}^{2\times 2}.$$
   将对称 3-张量用 4 维向量 $X = (x_{000}, x_{001}, x_{011}, x_{111}) \in \mathbb{R}^4$ 表示（内积权重 $(1,3,3,1)$），对任意 $M\in\mathbb{R}^{2\times 2}$ 定义线性算子 $M^{\otimes 3}: \mathbb{R}^4 \to \mathbb{R}^4$，则递推：
   $$A_0 = 0, \qquad A_t = (-K_{t-1})^{\otimes 3}\big(A_{t-1} + T^{(3)}_{t-1}\big)\quad (t=1,\dots,T-1),$$
   给出精确 $O(T)$ 表达式：
   $$B_{3,2} = \frac{1}{12}\sum_{t=0}^{T-1}\big\langle \Sigma_{tt}^{\otimes 3}\big(T^{(3)}_t + 2A_t\big),\; T^{(3)}_t\big\rangle.$$
   该公式对 `Exp-Poisson` 与 `Exp-NB` 均精确成立，且将在 `P3-R0` 中与稠密 $O(T^2)$ `np.linalg.inv(H)` 对标至 $\le 10^{-12}$。

### 2.2 `d=2 Exp-NB` 闭式矩与 SMC 因果预测 NLL

- 平稳矩：$\mu_j = \Delta\exp(b_j + \frac12 c_j^\top P_\infty c_j)$，
  $$\operatorname{Cov}(Y_{t,i}, Y_{t,j}) = \mu_i\mu_j(\exp(c_i^\top P_\infty c_j)-1) + \delta_{ij}\Big(\mu_i + \frac{\mu_i^2\exp(c_i^\top P_\infty c_i)}{r_i}\Big),$$
  滞后 $k\ge 1$ 自协方差 $\mu_i\mu_j(\exp(c_i^\top A^k P_\infty c_j)-1)$；
- 因果预测 NLL：在 $T_{\mathrm{test}}=200$ 留出轨迹上运行确定性系统重采样 Bootstrap 粒子滤波（`P=1024`）。

### 2.3 R5 升级体制（零静默 jitter + 拆分失败码 + 精确网格解析梯度）

1. **`lm_exact_hess_laplace`**：搜模阶段采用自适应 Levenberg-Marquardt 阻尼精确牛顿（仅当 $H_{\mathrm{exact}}$ 非正定或 Armijo 失败时加对角阻尼 $\mu$，收敛后必须做无阻尼牛顿抛光），在模点强制检验**无阻尼**精确 Hessian 正定性与统一 Mode 误差证书；仅在无阻尼 $H_{\mathrm{exact}}\succ 0$ 时接受并计算 $\frac12\log\det H_{\mathrm{exact}}$，绝不使用 Fisher 回退或 jitter。显式记录 `failure_code` $\in\{\text{ok},\text{eval\_overflow},\text{mode\_hessian\_not\_spd},\text{mode\_backtrack},\text{mode\_maxiter}\}$、`n_lm_damped_steps` 与 `n_mode_indef_during_opt`。
2. **`lm_explicit_fisher_fallback`**：相同 LM 阻尼精确牛顿搜模；仅当已收敛驻点处的无阻尼精确 Hessian **确实不定**（`rc==2`）时，才显式标注 `indefinite_at_mode=True, used_fisher_logdet=True` 并采用 $\frac12\log\det H_{\mathrm{Fisher}}$，从而将“搜模不收敛”与“真实模点非正定”彻底剥离。
3. **`exact_grid`**：精确 1D HMM 网格 MLE，补全三链接对 $(A, C, b, \log r, \log\mathrm{gain}, \tau)$ 的精确 Fisher 恒等式解析梯度。

---

## 3. 实验矩阵（`SEEDS = (400, 401, 402, 403, 404)`，共 `340` 条拟合）

- **P3-R0（预言机校验）**：
  1. `d=2` 精确 $O(T)$ $\mathrm{Sym}^3(\mathbb{R}^2)$ `Laplace-2` vs 稠密 $O(T^2)$ `np.linalg.inv(H)`（`Exp-Poisson` 与 `Exp-NB`，误差 $\le 10^{-12}$）；
  2. `d=2` 解耦系统上 `Laplace-1` vs `Laplace-2` vs 两路精确 1D 网格似然之和（同时测试 `hi_snr` 与 `d1_sparse`）；
  3. `d=2 Exp-NB` `Laplace-1` PyTorch float64 autograd（$\le 10^{-7}$）+ `200,000` 样本 MC 闭式矩（$\le 0.05$）；
  4. `R5` 三链接精确网格解析梯度 vs 中心 FD（$\le 10^{-6}$）+ LM 阻尼牛顿无阻尼模点证书核验。
- **P3-A（`100` 条，`d=2 Exp-Poisson`）**：`2 anchors (hi_snr, d1_sparse) × 5 configs [(M=3,T=200,truth), (M=3,T=200,local), (M=3,T=1000,local), (M=8,T=200,local), (M=8,T=1000,local)] × 2 engines (lap1_2d, lap2_2d) × 5 seeds`。
- **P3-B（`60` 条，`d=2 Exp-NB`）**：`2 anchors (hi_snr, d1_sparse) × 3 configs [(M=3,T=1000,local), (M=8,T=200,local), (M=8,T=1000,local)] × 2 engines (lap1_2d_nb, lap2_2d_nb) × 5 seeds`。
- **P3-C（`180` 条，`R5` 非对数凹 NB）**：`3 links (softplus_nb, gain_softplus_nb, exp_linear_nb) × 2 anchors × 2 inits (local, hard) × 3 engines (lm_exact_hess_laplace, lm_explicit_fisher_fallback, exact_grid) × 5 seeds`。

---

## 4. 门控与停止边界

- **五层保护门**：`V1-PRESERVE`、`P0-PRESERVE`、`D1-PRESERVE`、`D1R1-PRESERVE`、`D1R2-PRESERVE`（全部 38 份既有文件 SHA-256 严格不变）。
- **结构/预言机/数值门**：`D1R3-PROTOCOL`、`D1R3-COMPLETE`（精确 340 条唯一拟合 + `P3-R0` 全项）、`D1R3-R0-ORACLE`、`D1R3-CONCAVE-NUMERIC`（`P3-A + P3-B` 共 160 条严格对数凹 2D 拟合全过证书）、`D1R3-VALIDATION`（含 `r5_no_silent_fisher_fallback: leak=0` 与 `r5_valid_failure_codes`）。
- **停止边界**：完成 Phase 3 正式运行、独立校验、评分与 `docs/MAGI_HG_ETGI_V2_D1R3_RESULTS.zh-CN.md` 后停止，不执行 git commit/push，等待用户评审。
