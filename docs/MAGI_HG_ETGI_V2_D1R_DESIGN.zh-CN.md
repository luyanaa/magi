# MAGI-HG ETGI v2 D1-R Phase 1 设计文档（冻结前稿）

**阶段名称**：`D1-R Phase 1 — d=1 Exp-Poisson 恢复机制隔离`  
**状态**：待冻结执行；非正式 score；不 promotion；不运行 Phase 2 / P1 / P2 / 真实面板联合拟合。  
**前置保护**：严格保留 `v1`、`P0` 与 `D1` 全部既有产物只读不变（`v1_preserved_failed=true`、`d1_preserved_failed=true`）。

---

## 1. 背景与科学问题

在原 `ETGI v2 D1`（`results/magi_hg/etgi_v2_d1_score.json`，`0/90` 恢复通过）的独立只读审计中，定位到以下相互混杂的失败来源：

1. **严格 Mode 验收存在 float64 死代码瓶颈**：`etgi_v2_laplace.py` 中 `require_converged=True` 使 `MODE_ACCEPT_MAX_GRAD=1e-10` 成为死代码，且 `mode_solve` 忽略 `step_tol`、重复追加牛顿方向；76 条 `max_iter` 中 61 条梯度已达 `<=1e-10`、中位步长 `8.06e-16`（float64 机器精度极限），而 `fit_laplace` 内部容差为 `1e-7` 导致内外精度失配。
2. **初始化扰动爆炸与参数化缺陷**：`0.05 * (hi - lo) * N(0, I)` 在 `C in [-50, 50]` 下产生中位步长 `7.752`；`A` 缺少谱稳定性约束 $\rho(A)<1$ 导致冷启动溢出与 Lyapunov 报错；`canonical` 规范锁死 $C_0=1$ 在低发放神经元 0 下易诱发 $Q\to 10^{-4}, C_j\to \pm 50$ 坍缩。
3. **低信噪比（Ultra-Low SNR）与初态不可辨识**：D1 真值平稳平均计数中位数仅 `0.237` spikes/bin，Poisson 潜态方差占比中位数仅 `3.26%`；单条轨迹（$N=1$）释放 $(\mu_0, V_0)$ 必然诱发 `V0 -> 1e-4`（`d=1` 下 `25/28 = 89.3%`）。
4. **测试 NLL 条件化语义失配**：原 `predictive_nll_stationary_v2` 仅为逐神经元单变量静态边际 NLL，未利用时间动态 $A$、跨神经元协方差或历史观测 $y_{1:t-1}$。
5. **非对数凹 NB 连接的真实 Hessian 不定问题**：留待 Phase 2（R5）单独隔离处理；Phase 1 聚焦严格对数凹的 `d=1 Exp-Poisson`。

本阶段目标是将误差概念分解中的五个分量干净拆开（研究框架）：
$$\mathcal{E}_{\mathrm{total}} \lesssim \mathcal{E}_{\mathrm{numerical}} + \mathcal{E}_{\mathrm{statistical}} + \mathcal{E}_{\mathrm{inference}} + \mathcal{E}_{\mathrm{optimization}} \quad (\text{正确指定下 } \mathcal{E}_{\mathrm{approximation}} = 0).$$

---

## 2. 生成模型、参数化与规范（Gauge）

### 2.1 生成模型（`d=1 Exp-Poisson`，$N$ 条 i.i.d. 轨迹，$\Delta = 0.25$）

对 $n \in \{0,\dots,N-1\}$、$t \in \{0,\dots,T-1\}$、$j \in \{0,\dots,M-1\}$：
$$z_{n,0} \sim \mathcal{N}(\mu_0, V_0), \qquad z_{n,t}\mid z_{n,t-1} \sim \mathcal{N}(Az_{n,t-1}, Q),$$
$$y_{n,t,j}\mid z_{n,t} \sim \mathrm{Poisson}(\lambda_{n,t,j}), \qquad \lambda_{n,t,j} = \Delta \exp(C_j z_{n,t} + b_j).$$

- **平稳初始模式**（`R2`、`R3`、`S1`）：$\mu_0 \equiv 0$，$V_0 \equiv P_\infty(A, Q) = Q / (1 - A^2)$。
- **自由初始模式**（`R4`）：$\mu_0, V_0$ 在全部 $N$ 条轨迹间共享并自由估计。

### 2.2 严格稳定参数化与盒界

- 严格平稳：$A = \rho_{\max}\tanh(\alpha)$，$\rho_{\max} = 0.99$，$\alpha \in [-4.0, 4.0]$（$|A| \le 0.9893 < 1$）。
- 方差与发射盒界：
  - $\log\sigma_Q \in [\log(0.01), \log(5.0)]$，即 $Q = \sigma_Q^2 \in [10^{-4}, 25.0]$（刻意保留下界 $10^{-4}$ 以暴露真实坍缩）；
  - $\log\sigma_{V_0} \in [\log(0.01), \log(5.0)]$，即 $V_0 = \sigma_{V_0}^2 \in [10^{-4}, 25.0]$；
  - $\mu_0 \in [-6.0, 6.0]$；
  - 自由载荷 $C_j \in [-10.0, 10.0]$；`unit_pinf` 锚定符号锁 $C_0 \in [0.05, 10.0]$；
  - 偏置 $b_j \in [-10.0, 10.0]$。

### 2.3 双规范（Gauge）对照

1. **`canonical_c0`**（与 D1 兼容）：固定 $C_0 \equiv 1.0$；自由参数为 $(\alpha, \log\sigma_Q, C_{1:M-1}, b_{0:M-1})$（非平稳时加 $\mu_0, \log\sigma_{V_0}$）。平稳模式下必须包含 $V_0 = Q/(1-A^2)$ 对 $A, Q$ 的链式求导。
2. **`unit_pinf`**（单位平稳方差规范）：固定 $P_\infty \equiv 1.0$，自动约束 $Q(A) = 1 - A^2$；自由参数为 $(\alpha, C_{0:M-1}, b_{0:M-1})$（非平稳时加 $\mu_0, \log\sigma_{V_0}$）。必须包含 $Q(A) = 1-A^2$ 对 $\alpha$ 的链式求导 $\partial Q/\partial \alpha = -2A \cdot dA/d\alpha$。

两种规范在真值处满足严格观测等价变换 $\tilde z = z/\sqrt{P_\infty}, \tilde C = C\sqrt{P_\infty}, \tilde\mu_0 = \mu_0/\sqrt{P_\infty}, \tilde V_0 = V_0/P_\infty$，共享完全相同的模拟计数数据 $Y$。

---

## 3. 双信噪比锚点（$\Delta = 0.25$）

1. **`hi_snr`（高信噪比健康锚点）**：
   - `unit_pinf` 真值：$A=0.80, Q=0.36, P_\infty=1.0$；平稳初态 $(0, 1)$；R4 非平稳初态 $(\mu_0, V_0) = (0.70, 0.40)$。
   - $M=3$：$C_{\mathrm{unit}} = [0.75, -0.60, 0.50]$，$b = [2.00, 2.40, 2.15]$（平稳均值约 $[2.45, 3.30, 2.44]$ spikes/bin，潜态方差占比约 $41\%\text{--}65\%$）。
   - $M=8, 16$：严格嵌套保留前 3 个神经元，确定性种子 `ETGI_V2_D1R|truth_ext|hi_snr` 追加 $|C_{\mathrm{unit},j}|\in[0.45,0.80]$（正负交替）、$b_j\in[1.80,2.60]$。
   - 等价 `canonical_c0`：$c_0=0.75$ 缩放。
2. **`d1_sparse`（D1 匹配低计数稀疏锚点）**：
   - `unit_pinf` 真值：$A=0.50, Q=0.75, P_\infty=1.0$；平稳初态 $(0, 1)$；R4 非平稳初态 $(\mu_0, V_0) = (0.60, 0.45)$。
   - $M=3$：$C_{\mathrm{unit}} = [0.60, 0.39, -0.36]$，$b = [-0.20, -0.80, 0.70]$（平稳均值约 $[0.245, 0.121, 0.537]$ spikes/bin，中位 `0.245` 对齐 D1 `0.237`；潜态方差占比约 $2\%\text{--}10\%$）。
   - $M=8, 16$：严格嵌套追加 $|C_{\mathrm{unit},j}|\in[0.30,0.65]$（正负交替）、$b_j\in[-0.90,0.80]$。
   - 等价 `canonical_c0`：$c_0=0.60$ 缩放（$C=[1.0, 0.65, -0.60], Q=0.27, P_\infty=0.36$）。

---

## 4. 预注册 Mode 误差证书与统一容差

自研 `d=1` SPD 三对角求解器（Numba 加速），精确执行三对角 Cholesky 分解（零 jitter、零 fallback）、$\log\det H$、Takahashi 递归求 $(H^{-1})_{tt}$ 与 $(H^{-1})_{t,t+1}$、伴随解 $H w_{\mathrm{adj}} = \ell_z$ 与 Armijo 回溯牛顿迭代（修复重复 append 与 `eta>500` 溢出防护）。

每次 mode 求解（**内部 L-BFGS-B、FD 检查、最终评估统一标准**）必须同时满足：
1. `hess_spd_ok == True`（精确三对角 Cholesky 成功，零 fallback）；
2. 二次残余目标误差证书 $\frac12 g_z^\top H^{-1} g_z \le 10^{-20}$ 且牛顿步长 $\|H^{-1} g_z\|_\infty \le 10^{-11}$；
3. 尺度归一梯度 $\|g_z\|_\infty / \max(1.0, \max_t H_{tt}) \le 10^{-12}$。

---

## 5. 精确一维网格参考与评价体系

### 5.1 精确 HMM 前后向与 Fisher 恒等式精确梯度

- 固定均匀网格 $z \in [z_{\min}, z_{\max}]$，默认节点数 $M_{\mathrm{grid}}=251$（R0 校验 $\{161, 251, 401\}$ 收敛）。
- 完整保留 $-\sum_{n,t,j}\log(y_{n,t,j}!)$ 常数项，确保 $\Delta_{\mathrm{Laplace}}(\theta) = \ell_{\mathrm{Lap}}(\theta) - \ell_{\mathrm{ref}}(\theta)$ 在绝对 nat 尺度对齐。
- `unit_pinf` 固定网格 $[-10, 10]$；`canonical_c0` 固定网格 $[-12 s_{\mathrm{ref}}, +12 s_{\mathrm{ref}}]$（$s_{\mathrm{ref}}=\sqrt{P_\infty^{\mathrm{true}}}$）。
- **边界质量护栏**：优化期间固定网格不移动；拟合后检查 `max_boundary_mass = max_{n,t}(\alpha_{n,t}[0] + \alpha_{n,t}[-1])`，若 $>10^{-6}$ 则在 `2x` 宽度、`401` 节点网格上重跑一次并标记 `grid_widened=True`。
- 通过前后向平滑边际 $\gamma_{n,t}$ 与单次 BLAS 矩阵乘累积的成对转移期望 $\Xi_{\mathrm{sum}}$ 实现离散 HMM Fisher 恒等式精确解析梯度（含平稳 $V_0=P_\infty$、`unit_pinf` $Q=1-A^2$、$A=\rho_{\max}\tanh(\alpha)$ 链式法则）。

### 5.2 预测 NLL、精确闭式矩/自协方差与 CRLB

- **三项测试 NLL**（留出测试轨迹 $T_{\mathrm{test}}=200$）：
  1. `causal_joint_nll`：$-\frac{1}{T_{\mathrm{test}}M}\log p_\theta(y_{0:T_{\mathrm{test}}-1})$（主指标，精确网格滤波）；
  2. `causal_marginal_nll`：$-\frac{1}{T_{\mathrm{test}}M}\sum_{t,j}\log p_\theta(y_{t,j}\mid y_{0:t-1})$（预测分布边际）；
  3. `stationary_univariate_nll`：遗留单变量平稳边际 NLL（GH-128，仅作与 D1 的向后对照）。
- **精确闭式矩与滞后协方差**（零积分误差）：
  - 平稳均值 $\mu_i = \Delta\exp(b_i + \frac12 C_i^2 P_\infty)$；滞后 $k\in\{0,1,2,4\}$ 协方差 $\mathrm{Cov}_k(i,j)=\delta_{k,0}\delta_{ij}\mu_i + \mu_i\mu_j(\exp(C_i C_j A^k P_\infty)-1)$；
  - 初始 ($t=0$) 均值与协方差同理（将 $\mu_0, V_0$ 代入）。
- **CRLB**：在 $\theta^\star$ 处由 $-\ell_{\mathrm{ref}}(\theta)$ 中心二阶差分 Hessian 估计观测 Fisher 信息并报告标准误下界与条件数。

### 5.3 三档自然尺度初始化

- `init_truth`：精确真值 $\theta^\star$；
- `init_local`：自然尺度约 $\pm 10\%$ 扰动（$A\pm 0.08\varepsilon$, $\log\sigma_Q\pm 0.10\varepsilon$, $C_j(1+0.10\varepsilon)$ 保持符号, $b_j\pm 0.10\varepsilon$, $\mu_0\pm 0.15\varepsilon$, $\log\sigma_{V_0}\pm 0.10\varepsilon$，$\varepsilon\sim\mathcal{N}(0,1)$ 截断至 $[-2,2]$）；
- `init_hard`：宽范围困难扰动（$A\pm 0.35\varepsilon_u$, $\log\sigma_Q\pm 0.70$, 非锚点 $C_j\pm 0.80$ 允许变号, 锚点 $C_0\cdot\exp(\pm 0.60)$, $b_j\pm 0.80$, $\mu_0\pm 1.0$, $\log\sigma_{V_0}\pm 0.70$）。

每次拟合记录初值相对于真值的参数误差、因果 NLL 差距与平稳矩相对误差。

---

## 6. Phase 1 实验矩阵（`seeds = (200, 201, 202, 203, 204)`）

- **R0（Numerical & Reference Oracle）**：
  - `mpmath` 50 位精度核验 Mode 误差证书（3 例：`hi_snr`、`d1_sparse`、刚性 `Q=1e-4`）；
  - 解析 Laplace 梯度核验 vs PyTorch float64 autograd（`<=1e-7`）与中心 FD（`<=1e-5`）（3 配置：`canonical_c0` 平稳、`unit_pinf` 平稳、`unit_pinf` R4 $N=5$ 自由初态）；
  - 精确网格收敛性（`161 -> 251 -> 401`）、Grid Fisher 解析梯度 vs 中心 FD（`<=1e-6`）、`200,000` 样本蒙特卡洛闭式矩验证（(a) 原始 Poisson 平稳均值与滞后 0 协方差相对误差 `<=0.05`；(b) 原始 Poisson 滞后 $1,2,4$ 自协方差逐元素 z-score `<=4.5`（以 $(Y_{0,i}-\bar Y_i)(Y_{k,j}-\bar Y_j)/\sqrt{K_{\mathrm{mc}}}$ 经验标准误归一化）；(c) Rao-Blackwellized 条件强度 $\mathrm{Cov}_{\mathrm{MC}}(\lambda_0, \lambda_k)$ 相对 Frobenius 误差 `<=0.05`（因 $k\ge 1$ 时 $\mathrm{Cov}(Y_0, Y_k)=\mathrm{Cov}(\lambda_0, \lambda_k)$））、以及两锚点 $\Delta_{\mathrm{Laplace}}(\theta^\star)$ 基线。
- **R1（Observed Latent Oracle）**：`2 anchors × 5 seeds = 10`（给定真实 $z$，精确 Poisson GLM 拟合 $C, b$）。
- **R2（Hidden Latent / Fixed Dynamics）**：`2 anchors × 2 inits (truth, local) × 2 engines (laplace, grid) × 5 seeds = 40`（`unit_pinf`，固定真值 $A,Q$，拟合 $C,b$，附 5 点路径 $\Delta_{\mathrm{Laplace}}$）。
- **R3（Stationary Dynamics Recovery + Gauge Ablation）**：`2 anchors × 2 gauges (canonical_c0, unit_pinf) × 3 inits (truth, local, hard) × 2 engines (laplace, grid) × 5 seeds = 120`（完整三分解：统计误差 / 推断偏差 / 优化误差、边界撞击、CRLB、lag 1/2/4 与三项测试 NLL）。
- **R4（Multi-Trajectory Initial Distribution Recovery）**：`2 anchors × 3 N ∈ {1, 10, 50} × 2 engines (laplace, grid) × 5 seeds = 60`（`unit_pinf`，`init_local`，自由 $\mu_0, V_0$；拆分报告 `init` 与 `stationary` 恢复及 `V0->1e-4` 坍缩率）。
- **S1（单轴 Scaling 消融，`unit_pinf`，`init_local`，双引擎，5 seeds）**：
  - `S1-T`：$T \in \{1000, 5000\}$（$M=3, N=1$，`40` 条；`T=200` 对齐 R3）。
  - `S1-M`：$M \in \{8, 16\}$（$T=200, N=1$，`40` 条；`M=3` 对齐 R3）。

总拟合记录数：`10 + 40 + 120 + 60 + 40 + 40 = 310` 条。

---

## 7. 门控体系（结构/数值门与科学诊断分离）

1. **不可变保护门**：`V1-PRESERVE`、`P0-PRESERVE`、`D1-PRESERVE`（全部 SHA-256 严格一致）。
2. **协议与完整性门**：`D1R-PROTOCOL`、`D1R-COMPLETE`（精确 310 条唯一拟合记录 + R0 全项齐全）、`D1R-VALIDATION`（递归严格有限、零 NaN/Infinity、独立复算一致）。
3. **数值与预言机门**：`D1R-R0-ORACLE`（`mpmath`、PyTorch、FD、网格收敛、Grid Fisher 梯度、MC 矩全部通过）、`D1R-NUMERIC`（全部 310 条拟合均有限且 Mode 证书/网格边界护栏与优化器状态完整记录；明确统计 `optimizer_success` 与严格 Mode 证书通过率）。
4. **科学诊断指标（不隐藏任何失败）**：按 `(experiment, anchor, gauge, init, engine, N/T/M)` 汇报恢复通过率（沿用 D1 参考阈 `mean<=0.10, var<=0.25, cov<=0.35, nll_gap<=0.03` 同时并列 lag-1/2/4 与 `causal_joint_nll`）、三分解误差中位数、$\Delta_{\mathrm{Laplace}}(\theta)$ 分布与边界坍缩率。

---

## 8. 停止边界

完成 Phase 1 文档、协议冻结、正式运行、独立验证、评分及 `docs/MAGI_HG_ETGI_V2_D1R_RESULTS.zh-CN.md` 后停止，等待用户评审结果后再决定是否启动 Phase 2（`d=2, 4`、`Exp-NB` 与 `R5`）及 git 提交推送。
