# MAGI-HG ETGI v2 Real-Mouse Phase 3 (`etgi_v2_real3`) 预注册设计文档

状态：预注册设计（无抵消 NB `log_r` 修复 + 统一一般维数 $d \in \{1, 2, 4, 8\}$ 精确 $O(T d^4)$ `Laplace-2` 反向梯度引擎 + 共享 Hessian Laplace-Proposal SMC + **`P2` 预测 vs 生成双 Scaling 曲线**）；仅新增 `etgi_v2_real3_*` 文件与产物。

## 0. 科学表述约束、治理与 9 层只读保护链

- **严谨表述规范**：
  1. 既有 `Laplace-1` 偏差结果严格表述为「有限规模实验提供了强烈的渐近偏差经验证据」，不宣称已完成数学证明。
  2. 严格区分「精确 $O(T d^4)$ 计算四阶修正项 $c_2$ 及梯度 $\nabla_\theta c_2$」与「精确边际似然」：`Laplace-2` 仍属近似推断方法。
  3. 非对数凹发射函数继续禁止裸一阶 Laplace MLE 正式部署；风险表述严格为「存在显著幻象峰经验风险」，而非「必然失败」。
  4. **离散计数对数边际似然健全性门**：包含完整归一化常数时，任何离散计数序列均必须满足 $\log p_\theta(y_{1:T}) \le 10^{-9}$（`positive_count_ll_anomaly = (ll > 1e-9)` 要求 `0` 违规）。
  5. **双曲线独立评判**：严禁仅凭 NLL 判断模型优劣或宣称生成能力已解决；同时报告预测曲线（1/4/8 步 NLL、PIT）与生成曲线（平稳协方差、非对角协方差、方差过冲比、`N=200` 自由生成回滚、PSD、95% 包络覆盖、零率与尾概率）。
- **顶层治理标志**：`scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=true`（仅严格对数凹 `Exp-Poisson / Exp-NB`）、`real_panel_joint_fit_executed=true`、`nonlogconcave_nb_deployment_authorized=false`、`p2_dim_scaling_executed=true`、`real2_preserved=true`。
- **队列与窗口声明**：
  - `cohort_caveat`：7 只封存 IBL Neuropixels 小鼠（`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`）与历史 ETGI v1 的 6 只小鼠不重叠，但曾在 M6/M7/M8/Real1/Real2 开发阶段使用；本轮为统一未来评估窗（`+60.0 s` 间隔）上的严格外推评估，非未触碰外部确认队列。
  - `clock_and_covariate_note`：7/7 动物通过 AP 时钟门且 `gcons_status="no_overlap_all_windows"`；3/7（`PL033, PL050, UCLA048`）通过全部 wheel 覆盖门（无行为协变量输入）。所有汇总分别报告 **All-7 全队列**、**Wheel-3 子集** 与 **Target-Pair（`CSH_ZAD_025, DY_009`）**。
- **9 层只读 SHA-256 保护链**：
  - `v1`、`P0`、`D1`、`D1-R Phase 1–3`、`real1`、`real2`（4 个 JSON 产物，基线提交 `8a8f733`），以及 `artifacts/magi_hg/m8/manifest.json` + 全部 **35 个封存 `.npy` 计数文件**（共 36 个 M8 文件）。

---

## 1. 数值底座升级与 `P3_ORACLE` 预言机验收

### 1.1 无抵消 NB 数据似然与高阶 `log_r` 导数修复（解决 Phase 2 `G7`）

Phase 2 的 50 位 `mpmath` 审计证实，`G7` 超差（`1.341e-8 > 1e-10`）100% 源自 NB `log_r` 数据负对数似然导数在接近 Poisson 边界（$r \in [10^3, 10^5]$）处 `digamma(r) - digamma(y+r)`、`lgamma(r) - lgamma(y+r)` 与 `r*(log_q + p)` 的 `float64` 灾难性抵消。本轮同时在 Numba 引擎与独立 PyTorch `float64` 参考实现中采用无抵消等价形式（设 $u = \lambda/r$, $p = \sigma(\log\lambda - \log r)$, $q = 1-p$, $f_y = y/(y+r)$）：

1. **无抵消计数归一化常数**（$y \le 1024$ 时）：
   $$
   y_c = \log\Gamma(y+1) - \sum_{m=0}^{y-1} \log(r + m).
   $$
2. **无抵消 $\partial(-\log p)/\partial\log r$**：
   $$
   -\sum_{m=0}^{y-1} \frac{r}{r+m} + r\left(\log(1+u) - \frac{u}{1+u}\right) + y q,
   $$
   当 $u < 10^{-3}$ 时使用泰勒展开 $\log(1+u) - \frac{u}{1+u} = \sum_{k=2}^{8} (-1)^k\left(1 - \frac1k\right) u^k$，消除 $O(u)$ 项大数抵消。
3. **无抵消高阶观测导数对 $\log r$ 偏导**：
   $$
   \frac{\partial d_1}{\partial\log r} = p(rp - yq),\quad
   \frac{\partial d_2}{\partial\log r} = d_2(2p - f_y),
   $$
   $$
   \frac{\partial d_3}{\partial\log r} = d_2\big(2p(3q-1) - f_y(1-2p)\big),\quad
   \frac{\partial d_4}{\partial\log r} = d_2\big(2p(1+3q(1-4p)) - f_y(1-6pq)\big).
   $$
   （预探测 50 位 `mpmath` 验证在 $r \in [1.2, 10^5]$ 上最大相对误差 `6.881e-15`。）

### 1.2 统一一般维数 $d \in \{1, 2, 4, 8\}$ 精确 $O(T d^4)$ `Laplace-2` 反向梯度引擎

- **精确平稳 $P_\infty = I_d$ Cayley 正交规范**（消除旋转/尺度不可辨识与 Lyapunov 求解开销）：
  - 奇异值：$s_k = \rho_{\max}\tanh(u_k)$，$k = 1, \dots, d$（$\rho_{\max} = 0.99$）。
  - 正交旋转矩阵：由严格上三角反对称参数 $K = -K^\top$（共 $\frac{d(d-1)}{2}$ 个自由度，`K_BOUNDS = (-5.0, 5.0)`）构造 $W = (I_d + K)^{-1}$，$R = 2W - I_d \in \mathrm{SO}(d)$，其精确 VJP 为 $G_K = -2 W^\top G_R W^\top$。
  - 动力学矩阵：$A = \operatorname{diag}(s) R$，$Q = \operatorname{diag}(1 - s^2)$，$V_0 = I_d$（严格满足 $A I_d A^\top + Q = I_d$）。
  - 载荷与发射参数：$C \in \mathbb{R}^{M \times d}$，$b \in \mathbb{R}^M$，$\log r \in \mathbb{R}^M$（`Exp-NB`）。
- **精确 $O(T d^4)$ 结构化正向与反向微分**：
  - 模点求解器：一般 $d$ 块三对角 Cholesky + Newton-Armijo，沿用统一 Mode 误差证书容差（`max_iter=150, newton_dec_err<=1e-20, step_inf<=1e-11, scaled_grad_inf<=1e-12`）。
  - 完整 $(d, d, d)$ 对称三阶张量递推（3 次顺序 mode-1/2/3 收缩，复杂度 $3 d^4$ 正向、$6 d^4$ 反向）计算 $B_{32}$ 及精确 VJP；结合前代回代 $B_{31}$ 与四阶对角项 $B_4$ 得到精确 $c_2$。
  - 反向传播依次经过：mode-1/2/3 张量递推 VJP、前代回代 VJP、$d\times d$ 块 Takahashi 逆协方差递推 VJP、Murray 精确 $d\times d$ Cholesky VJP（$\bar M = \frac12(P+P^\top),\, P = L^{-\top}\Phi(L^\top \bar L)L^{-1}$）以及统一模点隐式伴随 $H w_{\mathrm{tot}} = g_{\mathrm{Lap1}, z} - \partial_z c_2$。
  - 外层优化沿用 `1/(T*M)` 目标缩放与 `nan` 域拒点（`L-BFGS-B`, `maxiter=400, maxcor=30, ftol=1e-12, gtol=1e-7`），记录有效秩参与比 $\mathrm{PR}(C^\top C) = (\sum \lambda_k)^2 / \sum \lambda_k^2$ 与奇异值谱 $|s_k|$。

### 1.3 共享 Hessian Laplace-Proposal SMC（严格无偏重要性采样）

针对高维（$d=4, 8$）与高观测数（$M=16$）下普通 Bootstrap Particle Filter（BPF）的 ESS 坍塌（预探测中 `M=16, d=8` 时 BPF `min_ESS = 2.9/2048`），引入共享 Hessian Laplace 提议分布：
- **严格因果评估顺序**：在观测 $Y_t$ 之前，先从上一时刻滤波粒子推进先验预测粒子 $Z_{\mathrm{pred}} \sim \mathcal{N}(\mu_p, P_{\mathrm{prior}})$，用其计算 1 步条件预测协方差、残差 z-score 方差、随机化离散 PIT、条件零率/尾概率误差以及 `H = 1, 4, 8` 开环多步联合评分与累计 `H=8` 总和协方差。
- **精确无偏滤波更新**：在均值 $\bar\mu_t$ 处执行单次 $d$ 维牛顿迭代（至多 5 步）求共享 Hessian $\Lambda_q = P_{\mathrm{prior}}^{-1} + H_{\mathrm{obs}}$ 与 $\Sigma_q = \Lambda_q^{-1}$，对每个粒子计算闭式提议均值 $m_p = \Sigma_q(P_{\mathrm{prior}}^{-1}\mu_p + H_{\mathrm{obs}} m^\star - g_{\mathrm{obs}})$ 并按精确权重 $\log w_p = \log p(z_p \mid \mu_p) + \log p(Y_t \mid z_p) - \log q(z_p \mid m_p, \Sigma_q)$ 更新边际对数似然并重采样（显式记录 `min_ess` 与 `mean_ess`）。
- 预探测验证：`M=16, d=8` 时 `min_ESS` 从 `2.9` 跃升至 `136.8/2048`，`|NLL_4096 - mean_2048|` 从 `0.00179` 降至 `0.00001`。

### 1.4 `P3_ORACLE` 数值预言机验证门

1. **`P3_ORACLE_HIGH_R`**：复核 Phase 2 真实高 $r$ 拟合终点（`CSH_ZAD_025:G0/G5_T880` 与 `DY_009:G0/G5_T880`，`T60` 切片）vs 无抵消稠密 PyTorch `float64` AD **`<= 1e-10`**，且核心 `data`/`logdet` 项 vs 50 位 `mpmath` **`<= 1e-12`**。
2. **`P3_ORACLE_ND_GRAD`**：$d \in \{1, 2, 4, 8\} \times \{\text{poisson}, \text{nb}\}$ 全组合 vs 稠密 PyTorch `float64` AD **`<= 1e-10`**、中心 FD **`<= 1e-5`**；`G5` 正则项 FD **`<= 1e-7`**；$d=4 = 2 \oplus 2$ 块对角退化恒等 **`<= 1e-12`**；精确平稳 Lyapunov 残差 $\|A A^\top + Q - I_d\|_\infty \le 10^{-14}$。
3. **`P3_ORACLE_SMC`**：验证共享 Hessian Laplace-Proposal SMC 相对精确 1D `Grid`（`d=1`）及 `BPF`（`d=2`）误差 **`<= 1e-3`**，且在真实 `M={8,16} × d={4,8}` 上满足 `|NLL_4096 - mean_3x2048| <= 0.005`。
4. **`P3_RUNTIME_BENCH`**：记录 $T \in \{100, 440, 1760\} \times d \in \{1, 2, 4, 8\}$（`M=8, NB`）及 $M \in \{8, 16\} \times d \in \{4, 8\}$（`T=440, NB`）的单次梯度耗时。

---

## 2. `P2` 维数 Scaling 实验矩阵（预测 vs 生成双曲线）

全部采用 `Exp-NB`、$P_\infty = I_d$ Cayley 正交规范、无抵消精确梯度、`2` 个确定性盲初始化起点（`fit-only` SVD-AR1 + 阻尼扰动），在严格未见统一 `eval_counts.npy`（720 仓，180 s，`+60 s` 间隔）上全量评估（`3×P=2048 + 1×P=4096` SMC、`H=1,4,8`、`N=200` 自由生成回滚、闭式平稳矩、PIT、零率与尾概率）。同时计算静态基线 **`d=0` (`H0_NB`)**（`M=8` 与 `M=16`）。

| 实验组 | 观测维数 $M$ | 训练窗口 $T$ | 正则配置 $(\lambda_C, \lambda_s, \lambda_r, \lambda_{r0})$ | 潜态维数 $d$ | 拟合数（7 鼠 × 2 起点） | 获胜模型评估数 |
|---|---:|---:|---|---|---:|---:|
| `P2_A_Unreg` | 8 | `110 s` | `(0, 0, 0, 0)` | `{1, 2, 4, 8}` | 56 | 28 |
| `P2_A_Reg` | 8 | `110 s` | `(2.0, 0.25, 0.5, 0.1)` | `{1, 2, 4, 8}` | 56 | 28 |
| `P2_B_M16_Reg` | 16 | `110 s` | `(2.0, 0.25, 0.5, 0.1)` | `{1, 2, 4, 8}` | 56 | 28 |
| `P2_C_T880_RegTscaled` | 8 | `880 s` | `(16.0, 2.0, 4.0, 0.8)`（精确 `8×` 随 $T$ 缩放） | `{1, 2, 4, 8}` | 56 | 28 |
| **总计** | — | — | — | — | **`224`** | **`112`** |

注：`M=16` 严格按 `fit_counts_T110.npy` 活跃单元（`sum>=20`）沿 `nested_unit_order` 盲选前 16 个神经元，`M=8` 为其严格前缀；全部 7 只小鼠至少具备 35 个活跃单元。`P2_C` 检验随 $T$ 线性缩放的 `8×` 正则化能否救回 Phase 2 中 `PL050 T880` 的平稳协方差爆炸（`G1_T880: 14,551.244`、`G5_T880: 3,766.869`）。

---

## 3. 预注册硬工程门（`G1–G7`）与科学评判维度（`S1–S5`）

- `G1_preserve_9layer_and_m8_35_ok`：9 层历史冻结 SHA（含 Phase 2）与 36 个 M8 文件 SHA 全部一致。
- `G2_protocol_and_strict_finite_ok`：协议体与代码 SHA 匹配、零 `NaN`/`Infinity` token、零 `RuntimeWarning`。
- `G3_p3_oracle_grad_and_high_r_ok`：`P3_ORACLE_HIGH_R`（含 `r=1e5`）与 `P3_ORACLE_ND_GRAD`（`d=1,2,4,8`、`G5`、退化、Lyapunov）全部通过冻结容差（`<=1e-10` AD, `<=1e-5` FD, `<=1e-12` `mpmath`）。
- `G4_p3_oracle_smc_ok`：共享 Hessian Laplace-Proposal SMC 通过精确 `Grid`/`BPF` 参考与 `M=8,16 × d=4,8` 稳定性检验。
- `G5_count_ll_sanity_and_certs_ok`：`224 / 224` 拟合全部 `log_marg_lik <= 1e-9`（`0` 异常）且 `224 / 224` 通过统一 Mode 证书。
- `G6_complete_224_fits`：拟合总数（`224`）与获胜评估总数（`112`）完整，无静默丢弃。
- `G7_independent_validation_ok`：独立验证对真实拟合终点（`CSH_ZAD_025 P2_A_Unreg d=1,2,4,8` 及 `PL050 P2_C d=2,4,8`，`T=24` 切片）复跑无抵消 `Structured` vs `PyTorch float64 AD` 相对误差 **`<= 1e-10`**，且全部 `112` 个获胜模型 SMC `|NLL_4096 - mean_3x2048| <= 0.01`。

`S1–S5`（描述性科学评判）：
- `S1`：双 Scaling 曲线最优维数分离——统计逐鼠 $d^\star_{\mathrm{pred}}$（最小 `nll1`、`nll8`）vs $d^\star_{\mathrm{gen}}$（最小 `stat_cov`、`roll_cov`、`stat_offdiag`）及二者不一致的小鼠数。
- `S2`：有效容量利用——对比名义维数 $d$ 与拟合载荷有效秩 $\mathrm{PR}(C^\top C)$ 及最大奇异值 $s_{\max}$。
- `S3`：正则化对维数缩放的保护作用（`P2_A_Unreg` vs `P2_A_Reg`）。
- `S4`：观测可观性扩容效应（`P2_B M=16` vs `P2_A_Reg M=8`）。
- `S5`：长窗口与 $T$ 缩放正则效应（`P2_C T=880 Reg_Tscaled` vs `P2_A_Reg` 及 Phase 2 `PL050 T880`）。
