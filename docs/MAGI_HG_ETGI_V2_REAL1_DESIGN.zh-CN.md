# MAGI-HG ETGI v2 Real-Mouse Phase 1 (`etgi_v2_real1`) 预注册设计文档

状态：预注册设计（100% 离线真实小鼠验证）；仅新增 `etgi_v2_real1_*` 文件与产物。所有历史冻结文件（`v1`、`P0`、`D1`、`D1-R Phase 1–3`、`m6*`、`m7*`、`m8*`、`hnu1_r*` 及 `artifacts/magi_hg/m8/*`）严格只读，零修改。

## 0. 治理、队列声明与不可变链

- **顶层标志**：
  - `scored=false`、`promotion="none"`。
  - `real_panel_joint_fit_authorized=true`（仅针对经 D1-R Phase 1–3 通过验证的**严格对数凹**发射族 `Exp-Poisson` / `Exp-NB`）。
  - `nonlogconcave_nb_deployment_authorized=false`（`R1-C` 严格标记为 `diagnostic_phantom_audit_only=true`，严禁将裸一阶 Laplace MLE 部署于非对数凹 NB 真实数据）。
- **队列与窗口声明（`cohort_caveat` & `clock_and_covariate_note`）**：
  - 使用 `artifacts/magi_hg/m8/` 中已封存的 **7 只 IBL Neuropixels 真实小鼠**：`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`。
  - 与历史 ETGI v1 的 6 只小鼠（`UCLA034, ZFM-02373, ZM_2241, ZM_2240, CSH_ZAD_029, KS094`）**完全不重叠**，但曾在 M6/M7/M8 开发阶段使用，因此属于**开发期封存队列的严格未来外推评估**（非首次未触碰外部确认队列）。
  - 7/7 动物全部通过 AP 时钟门与 `gcons_status="no_overlap_all_windows"`；训练窗 `fit_counts_T110.npy`（110 s）与留出评估窗 `eval_counts.npy`（180 s）之间存在严格的 **`+60 s` 隔离间隔**。
  - 3/7 动物（`PL033, PL050, UCLA048`）通过全部 wheel 覆盖门；其余 4 只存在 `wheel_max_gap` 失败（无行为协变量输入，本实验为纯神经计数自回归/潜变量建模）。所有主结果必须**同时单独报告 7/7 全队列与 3/7 wheel-complete 子集**。
- **7 层只读 SHA-256 保护链**：
  - `v1`（11 项）、`P0`（15 项）、`D1`（4 项）、`D1-R Phase 1`（4 项）、`D1-R Phase 2`（4 项）、`D1-R Phase 3`（4 项：`protocol/results/validation/score`），加 `artifacts/magi_hg/m8/manifest.json` 及全部 14 个加载的 `.npy` 计数文件（`7 × {fit_counts_T110.npy, eval_counts.npy}`）。

## 1. 数据构建与盲选单元规则（严格 fit-only）

1. 读取 `artifacts/magi_hg/m8/manifest.json`，校验其 SHA-256 与 14 个 `.npy` 文件的 SHA-256、`ap_pass` 以及 `eval_start - fit_end == 60.0 s`（容差 `1e-6 s`）。
2. **盲选活跃单元（绝不读取 `eval_counts`）**：
   - 严格按 `manifest["animals"][animal]["nested_unit_order"]` 顺序，仅保留满足 `fit_counts_T110.sum(axis=0) >= 20`（`ACTIVE_FIT_MIN_SPIKES = 20`，约 `>= 0.18 Hz`）的单元。
   - 取前 `M=3` 个作为 `sparse_50ms_M3` / `sparse_250ms_M3` 面板；取前 `M=8` 个作为 `pop_250ms_M8` 面板。
3. **时间分辨率与守恒**：
   - 原生 `50 ms`：`DT = 0.05`，`T_fit = 2200`（110 s），`T_eval = 3600`（180 s）。
   - 聚合 `250 ms`：严格 5-bin 整数求和，`DT = 0.25`，`T_fit = 440`（110 s），`T_eval = 720`（180 s），断言总脉冲守恒误差为 `0`。
4. **三种对齐机制子体制（regimes）**：
   - `sparse_50ms_M3`：`T_fit=2200, T_eval=3600, M=3, DT=0.05`（低计数高稀疏，对标 D1-R `d1_sparse`）。
   - `sparse_250ms_M3`：`T_fit=440, T_eval=720, M=3, DT=0.25`（相同 3 神经元在粗时间窗下的对照）。
   - `pop_250ms_M8`：`T_fit=440, T_eval=720, M=8, DT=0.25`（多神经元联合潜变量面板）。
5. **显式 `dt` 率参数化**：所有 `1D`、`2D` 与 `R5` 模型的观测线性预测均为 $\log \lambda_{t,j} = \log(\Delta t) + \log g(\eta_{t,j})$，其中对数发射 $\log g(\eta) = \eta$。

## 2. 模型族与无特权规范规范（Gauge）

### 2.1 静态基线（fit-only MLE）
- `H0_Pois`：$\hat\lambda_j = \max(\bar y_{\mathrm{fit}, j}, 10^{-12})$。
- `H0_NB`：固定均值 $\hat\mu_j = \max(\bar y_{\mathrm{fit}, j}, 10^{-12})$，逐神经元对 $\log r_j \in [\log 10^{-2}, \log 10^5]$ 执行 `L-BFGS-B` 精确解析梯度 MLE。
- 评估：严格留出 `eval_counts` 上的每 `(bin × neuron)` 平均 NLL 以及理论 `mean/var/fano/zero_rate/tail_ge_k`。

### 2.2 `d=1` 严格对数凹模型（`R1-A`）
- 规范（`unit_pinf`）：$V_0 = 1,\ \mu_0 = 0,\ A = \rho_{\max}\tanh(\alpha),\ Q = 1 - A^2$（$\rho_{\max}=0.99$）。
- 参数边界（**零特权神经元**）：$\alpha \in [-4, 4]$，$C \in [-10, 10]^M$，$b \in [-12, 8]^M$，NB 追加 $\log r \in [\log 10^{-2}, \log 10^5]^M$。
- 三种推断引擎：
  1. `lap1`：一阶 Laplace（精确解析梯度 + 统一 Mode 误差证书 `nd_err <= 1e-20, step_inf <= 1e-11, scg <= 1e-12`，零 jitter）。
  2. `lap2`：精确 $O(T)$ Edgeworth `Laplace-2`（`B4 + B31 + B32` 复用 D1-R Phase 2 Numba 核，base-mode warm-start 中心差分 `eps=1e-5`）。
  3. `grid`：精确 1D HMM 网格 MLE（`zmax=8.0, G=161`，若边界质量 `> 1e-6` 自动加宽至 `zmax=16.0, G=321`；精确 Fisher 恒等式解析梯度）。
- 对称多起点：3 个确定性起点（$A_0 \in \{0.55, 0.85, 0.96\}$，$C_0$ 来自 $\log(Y_{\mathrm{fit}}+0.5)$ SVD 主方向加确定性微扰，$b_0 = \log(\max(\bar y_{\mathrm{fit}}/\Delta t, 10^{-3}))$，$r_0$ 来自经验矩估计裁剪至 $[0.5, 20.0]$）。严格按**训练集 `ok=true` 最大边际似然**选优，同时完整归档全部 3 起点以揭示多峰性。
- 矩阵规模：`7 × 3 × 2 × 3 × 3 = 378` 次拟合。

### 2.3 `d=2` 严格对数凹模型（`R1-B`，精确 $P_\infty = I_2$ 正交规范）
- 规范证明：令 $s_1 = \rho_{\max}\tanh(u_1),\ s_2 = \rho_{\max}\tanh(u_2)$，旋转矩阵
  $$R(\phi) = \begin{bmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{bmatrix}, \quad A = \operatorname{diag}(s_1, s_2) R(\phi), \quad Q = \operatorname{diag}(1-s_1^2, 1-s_2^2), \quad V_0 = I_2,\ \mu_0 = 0.$$
  则对任意 $(u_1, u_2, \phi)$ 严格满足：
  $$A I_2 A^\top + Q = \operatorname{diag}(s_1,s_2) R(\phi)R(\phi)^\top \operatorname{diag}(s_1,s_2) + \operatorname{diag}(1-s_1^2,1-s_2^2) = I_2,$$
  且 $\|A\|_2 = \max(|s_1|,|s_2|) < 0.99$，$Q \succ 0$，无需 Lyapunov 求解、**零特权神经元**。
- 链式法则梯度：$\partial R/\partial \phi = J R$（$J=\begin{bmatrix}0&-1\\1&0\end{bmatrix}$），故
  $$\frac{\partial \mathcal{L}}{\partial \phi} = \langle G_A, \operatorname{diag}(s_1,s_2) J R \rangle, \quad \frac{\partial \mathcal{L}}{\partial u_k} = \left(\sum_j G_{A,kj} R_{kj} - 2 s_k G_{Q,kk}\right) \rho_{\max}(1-\tanh^2 u_k).$$
- 参数边界：$u_1, u_2 \in [-4, 4]$，$\phi \in [-\pi, \pi]$，$C \in [-10, 10]^{M\times 2}$，$b \in [-12, 8]^M$，NB 追加 $\log r \in [\log 10^{-2}, \log 10^5]^M$。
- 推断引擎：`lap1_2d`（精确解析梯度 + 统一 Mode 证书）与 `lap2_2d`（复用 D1-R Phase 3 精确 $O(T)$ $\mathrm{Sym}^3(\mathbb{R}^2)$ `Laplace-2` 核，base-mode warm-start 中心差分 `eps=1e-5, maxiter=150`）。
- 2 个确定性多起点：$(s_1, s_2, \phi) \in \{(0.85, 0.55, 0.15),\ (0.95, 0.40, -0.25)\}$，载荷取 $\log(Y_{\mathrm{fit}}+0.5)$ 前二 SVD 奇异向量。
- 矩阵规模：`pop_250ms_M8` 上 `7 × 2 × 2 × 2 = 56` 次拟合。
- 评估：留出 `eval_counts` 上采用确定性系统重采样 Bootstrap 粒子滤波（`3 seeds × P=2048` + `1 × P=4096` 稳定性核验）；闭式平稳矩 + `N_mc = 50000` 固定种子平稳抽样计算 `zero_rate` 与 `tail_ge_k`（`MC_RATE_CAP = 15.0` 仅作数值保护并显式记录 `n_rate_capped`）。

### 2.4 `R1-C`：真实数据非对数凹 NB 幻象峰护栏审计（仅诊断）
- 仅在 `d=1`、`sparse_50ms_M3` 与 `pop_250ms_M8` 上比较两种非对数凹 NB 链接：`softplus_nb` 与 `exp_linear_nb`（`width = 0.05`），显式 `log(dt)` 参数化。
- 参数边界：同 `R1-A`（`C in [-10, 10]^M`，零特权神经元），`exp_linear_nb` 追加 `tau in [-4, 6]`。
- 两种引擎：`lm_exact_hess_laplace`（复用 `_solve_r5_mode_lm`，强制无阻尼 $H_{\mathrm{exact}} \succ 0$ 证书，零静默 Fisher 回退）与 `exact_grid`（`G=161`，精确 Fisher 恒等式解析梯度）。
- 2 个确定性多起点：`A0 in {0.65, 0.90}`（`exp_linear_nb` 对应 `tau0 in {1.5, 0.5}`，使起点 2 落入活跃发放区以压力测试负曲率）。
- 幻象峰判据：对每个收敛的 `lm_exact_hess_laplace` 终点计算精确网格边际对数似然 `LL_grid(theta_hat)` 与 `min_diag_H_exact(theta_hat)`，定义 `phantom_gap = LL_lm_lap1 - LL_grid(theta_hat)`；若 `phantom_gap > 5.0 nats`，标记 `is_phantom = true`。
- 矩阵规模：`7 × 2 × 2 × 2 × 2 = 112` 次拟合（总计 `378 + 56 + 112 = 546` 次拟合）。

## 3. 数值预言机 `R1-R0`

1. `R0-DATA-SEAL`：验证 7 只小鼠 14 个 `.npy` SHA-256、AP 时钟门、`+60 s` 间隔、5-bin 整数守恒误差 `0`、以及盲选单元均 `fit_sum >= 20`。
2. `R0-1D-DT-GRAD-LAP2`：在 `dt=0.05` 与 `dt=0.25`、`poisson` 与 `nb` 全组合上，验证 `Laplace-1` 解析梯度与中心 FD 误差 `< 1e-5`、`O(T)` `Laplace-2` 与稠密 `np.linalg.inv(H)` 误差 `< 1e-12`、`Grid` 解析梯度与 FD 误差 `< 1e-6`。
3. `R0-2D-PINF-GAUGE`：验证 Lyapunov 恒等式 `||A I_2 A^T + Q - I_2|| < 1e-14`、`Laplace-1` 解析梯度 vs 中心 FD `< 1e-5`、`O(T)` $\mathrm{Sym}^3(\mathbb{R}^2)$ `Laplace-2` vs 稠密参考 `< 1e-12`，以及秩-1 退化 `2D` vs `1D` 在 `Laplace-1`、`Laplace-2` 边际似然上的误差 `< 1e-10` 与 `SMC (P=4096)` vs `Grid` 误差 `< 0.005`。
4. `R0-R5-DT-GRAD`：在 `dt=0.05` 与 `dt=0.25`、`softplus_nb` 与 `exp_linear_nb` 上验证 `exact_grid` 解析梯度 vs 中心 FD `< 1e-5`。

## 4. 过度离散区分与预注册门（`G1–G6`）及科学假设（`H1–H5`）

### 4.1 合法泊松边界 vs 病理方差盗窃
- **合法泊松边界**：`r >= 9.5e4` 且 `Fano_fit <= 1.05`（数据本身欠离散/等离散，NB 自然退化至 Poisson 边界）。
- **病理方差盗窃（variance theft）**：`Fano_fit > 1.2` 且 `r_grid < 1e3`，但近似引擎 `r_lap >= 9.5e4`。

### 4.2 硬工程验收门（`G1–G6`）
- `G1` (`preserve_7layer_and_m8_ok`)：7 层历史冻结 SHA 与 M8 manifest + 14 个 `.npy` SHA 全部逐位匹配。
- `G2` (`protocol_and_strict_finite_ok`)：协议体/文件 SHA、设计/计划 SHA 一致，全部产物零 `NaN`/`Infinity` token，零 `RuntimeWarning`。
- `G3` (`r0_oracle_ok`)：`R1-R0` 全部四组数值预言机通过。
- `G4` (`complete_546_fits`)：7 只小鼠 `R1-A=378`、`R1-B=56`、`R1-C=112` 记录完整，零静默丢弃。
- `G5` (`concave_mode_certs_ok`)：全部严格对数凹拟合（`R1-A` 中 `lap1`/`lap2` 共 252 次 + `R1-B` 共 56 次 = 308 次）100% 通过统一 Mode 证书且零非 SPD。
- `G6` (`independent_validation_ok`)：独立验证脚本对 `DY_009`、`UCLA048` 复算 `H0_Pois`/`H0_NB`/`1D Grid eval NLL` 最大绝对误差 `<= 1e-10`，且全部 28 个 `R1-B` 优胜模型 `SMC P=4096` 与 `P=2048` 均值差 `<= 0.01`。

### 4.3 预注册科学假设（`H1–H5`，描述性判决，不阻断归档）
- `H1`（低计数稀疏下 `Laplace-2` 近似误差大幅优于 `Laplace-1`）：在 `sparse_50ms_M3` 上 `|LL_lap2(theta_lap2) - LL_grid(theta_lap2)|` 与 `|LL_lap2(theta_grid) - LL_grid(theta_grid)|` 中位数显著低于 `Laplace-1`。
- `H2`（真实小鼠 `Exp-NB` 方差盗窃检验）：统计并对比 `lap1` vs `lap2` vs `grid` 在过离散神经元（`Fano_fit > 1.2`）上的 `r >= 9.5e4` 击顶次数与 `|log(r_lap) - log(r_grid)|`。
- `H3`（留出未来窗口预测增益）：对比 `d=1/d=2 Exp-Poisson/Exp-NB` 相对 `H0_Pois`/`H0_NB` 的留出 `eval` 因果联合 NLL 改善（报告 7/7 与 3/7 wheel-complete 子集）。
- `H4`（`d=2` 相对 `d=1` 的生成矩与预测收益）：在 `pop_250ms_M8` 上比较 `d=2` 与 `d=1` 的留出因果 NLL、协方差/滞后协方差 Frobenius 相对误差、零率误差与尾概率误差。
- `H5`（真实神经脉冲上的非对数凹 NB 幻象峰审计）：报告 `R1-C` 中 `lm_exact_hess_laplace` 的 `is_phantom` 检出率（`LL_lm - LL_grid > 5.0`）、最大 `phantom_gap`，并对比 `exact_grid` 非对数凹 NB 与严格对数凹 `Exp-NB` 的留出因果 NLL。

## 5. 产物命名空间
- 文档：`docs/MAGI_HG_ETGI_V2_REAL1_{DESIGN,EXPERIMENT_PLAN,RESULTS}.zh-CN.md`
- 冻结脚本：`scripts/magi_hg_etgi_v2_real1_freeze_protocol.py`
- 代码：`experiments/magi_hg_round/etgi_v2_real1_{common,models,runner,validation,score}.py`
- 结果：`results/magi_hg/etgi_v2_real1_{protocol,results,validation,score}.json`
