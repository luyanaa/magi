# MAGI-HG ETGI v2 Real-Mouse Phase 2 (`etgi_v2_real2`) 预注册设计文档

状态：预注册设计（`P0` 精确结构化 `Laplace-2` 反向梯度引擎与优化修复 + `P1` 真实小鼠生成协方差归因 `G0–G5`）；仅新增 `etgi_v2_real2_*` 文件与产物。`P2`（$d \in \{1,2,4,8\}$ 维数 Scaling，须先通过 $d=4$ $\mathrm{Sym}^3(\mathbb R^4)$ 独立参考测试）留待 Phase 3，不在本轮执行。

## 0. 科学表述约束、治理与 8 层只读保护链

- **严谨表述规范**：
  1. 对 `Laplace-1` 偏差的既有结论严格表述为「有限规模实验提供了强烈的渐近偏差证据」，不宣称已完成数学证明。
  2. 严格区分「精确计算四阶修正项 $c_2$」与「精确计算边际似然」：`Laplace-2` 仍属近似推断方法。
  3. 非对数凹发射函数在本轮停止扩展，仅继续禁止裸一阶 Laplace MLE 正式部署；风险表述严格为「存在显著幻象峰风险」，而非「必然失败」。
  4. **离散计数对数边际似然健全性门（`P0-COUNT-LL-SANITY`）**：包含完整归一化常数时，任何离散计数序列均必须满足 $\log p_\theta(y_{1:T}) \le 10^{-9}$；本轮将 `positive_count_ll_anomaly = (ll > 1e-9)` 设为硬工程门（要求 `0` 违规）。
- **顶层标志**：`scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=true`（仅严格对数凹 `Exp-Poisson / Exp-NB`）、`nonlogconcave_nb_deployment_authorized=false`、`p2_dim_scaling_executed=false`。
- **队列与窗口声明**：
  - `cohort_caveat`：7 只封存 IBL Neuropixels 小鼠（`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`）与历史 ETGI v1 的 6 只小鼠不重叠，但曾用于 M6/M7/M8/Real1 开发；本轮为统一未来评估窗（`+60.0 s` 间隔）上的开发队列外推评估，非未触碰外部确认队列。
  - `clock_and_covariate_note`：7/7 通过 AP 时钟门且 `gcons_status="no_overlap_all_windows"`；3/7（`PL033, PL050, UCLA048`）为 wheel-complete。所有主汇总分别报告**目标过冲对（`CSH_ZAD_025, DY_009`）**、**全 7/7 鼠** 与 **3/7 wheel-complete 子集**。
- **8 层只读 SHA-256 保护链**：
  - `v1`、`P0`、`D1`、`D1-R Phase 1`、`D1-R Phase 2`、`D1-R Phase 3`、`Real-Mouse Phase 1`（4 产物），加 `artifacts/magi_hg/m8/manifest.json` 及全部 **35 个封存 `.npy` 文件**（`7 × {T110, T220, T440, T880, eval}`）。

---

## 1. P0：精确 $O(T)$ `Laplace-2` 反向微分梯度引擎与优化修复

### 1.1 数学推导：$\nabla_\theta \ell_{\mathrm{Lap2}} = \nabla_\theta \ell_{\mathrm{Lap1}} + \nabla_\theta c_2$

给定潜态模点 $z^\star(\theta)$ 满足 $\nabla_z f(\theta, z^\star) = 0$ 与精确块三对角 Hessian $H = \nabla_{zz}^2 f(\theta, z^\star) = L L^\top \succ 0$，以及 $c_2(\theta, z^\star, H) = B_4 + B_{31} + B_{32}$：

1. **观测 5 阶导数与 NB 离散度导数恒等式**（`loglam = log(dt) + C z + b`）：
   - `Exp-Poisson`：$d_1 = \lambda - y$，$d_2 = d_3 = d_4 = d_5 = \lambda$。
   - `Exp-NB`：令 $p = \sigma(\log\lambda - \log r)$，$q = 1-p$，则
     $$d_1 = (y+r)p - y,\quad d_2 = (y+r)pq,\quad d_3 = d_2(1-2p),\quad d_4 = d_2(1-6pq),\quad d_5 = d_2(1-2p)(1-12pq).$$
     且对 $k \ge 1$ 有严格恒等式：
     $$\frac{\partial d_1}{\partial \log r} = p\big(r - (y+r)q\big),\qquad \frac{\partial d_k}{\partial \log r} = \frac{r}{y+r} d_k - d_{k+1}\quad (k=2,3,4).$$
     （验证：$\frac{\partial}{\partial \log r}[(y+r) f(p)] = r f(p) + (y+r) f'(p)(-pq) = \frac{r}{y+r} d_k - d_{k+1}$，因 $\partial_\eta d_k = d_{k+1} = (y+r)f'(p)pq$。）
2. **结构化 $O(T)$ 反向传播（1D 标量 & 2D $\mathrm{Sym}^3(\mathbb R^2)$）**：
   - 依次反向微分：
     - $B_{32}$ 的半可分递推（2D 中为 $\mathrm{Sym}^3(\mathbb R^2)$ 上 $M_t^{\otimes 3}$ 与 $S_t^{\otimes 3}$ 的精确 VJP）；
     - $B_{31} = \frac18 \|L^{-1} v\|^2$ 的前代回代（同时产生 $\bar v, \bar L_d, \bar L_s$）；
     - $B_4 = -\frac18 \sum_{t,j} d_{4,tj} s_{tj}^2$；
     - Takahashi 块对角逆协方差递归（精确反传 $\bar S_t \to (\bar L_d, \bar L_s)$）；
     - 块三对角 Cholesky 分解 $H = L L^\top$（精确反传 $(\bar L_d, \bar L_s) \to (\bar H_{\mathrm{diag}}, \bar H_{\mathrm{off}})$）。
   - 由 $(\bar H_{\mathrm{diag}}, \bar H_{\mathrm{off}}, \bar g_3, \bar g_4, \bar s)$ 汇总出 $\partial_\theta c_2$ 的显式部分及对模点的显式导数 $v_z = \partial_z c_2$。
3. **统一模点隐式伴随**：
   - 因 $\ell_{\mathrm{Lap2}} = \ell_{\mathrm{Lap1}} + c_2 = -f - \frac12 \log\det H + c_2 + \text{const}$，模点总隐式灵敏度只需一次额外 $O(T)$ 解 $H u_2 = v_z$，并直接合并至 `Laplace-1` 的伴随变量 $w_{\mathrm{tot}} = w_1 - u_2$（即 $\nabla_\theta \ell_{\mathrm{Lap2}} = -\partial_\theta f - \frac12 \partial_\theta \log\det H + \partial_\theta c_2 + w_{\mathrm{tot}}^\top \partial_\theta g_z$，其中 $w_1 = \frac12 H^{-1} \partial_z \log\det H$）。
   - 同时支持**精确平稳 $P_\infty = I_d$ 正交规范**（1D `unit_pinf`；2D $A = \operatorname{diag}(s_1, s_2) R(\phi),\ Q = \operatorname{diag}(1-s_1^2, 1-s_2^2),\ V_0 = I_2$）与**一般自由 `(A, Q, V0 = P_inf)` Lyapunov 伴随规范**。
4. **三方数值验证门（`P0_GRAD_VERIFY`）**：
   - 对比 `Structured O(T) Numba Adjoint` vs `独立稠密 PyTorch float64 Autograd`（无任何手写 Cholesky/Takahashi/`Sym^3` 反传公式，要求相对误差 **`<= 1e-10`**）vs `中心有限差分`（要求相对误差 **`<= 1e-5`**）。
   - 覆盖：`d in {1, 2}` × `gauge in {pinf, free_lyap}` × `family in {poisson, nb}` × `dt in {0.05, 0.25}`（1D），并验证 `G2/G3/G4/G5` 正则化项解析梯度 vs FD（`<= 1e-7`）。
5. **运行时缩放基准（`P0_RUNTIME_BENCH`）**：
   - 记录单次梯度求值耗时：$T \in \{100, 440, 1760, 3520\}$（`d=1, 2`, `M=8`, `nb`）及 $M \in \{3, 8, 16\}$（`d=2`, `T=440`, `nb`），对比 `Structured O(T)`、`Dense PyTorch AD`（$T \le 440$）与 `Outer Central FD`。

### 1.2 `d=2 Exp-Poisson` `nit=1` 停滞根因修复（`P0_POISSON_OPT_FIX`）
- Real1 诊断已定位根因：初始梯度 $\|g_0\|_2 \approx 999$，未缩放目标导致 `L-BFGS-B` 首步单位步长直接越界冲击 $C = \pm 10$，触发 `(1e300, zeros)` 返回，使 Fortran `dcsrch` 线搜索在第 1 步终止。
- 修复方案：外层最小化目标统一除以 $T \cdot M$（使 $\|g_0\| = O(1)$）；在 `L-BFGS-B` 中对数值越界/域拒点返回严格递增的可导惩罚或 `nan` 而非 `(1e300, zeros)`，并在最终点严格复算未缩放目标与 Mode 证书。
- 验收：全 7 鼠 `pop_250ms_M8`、`d=2 Exp-Poisson`、`{lap1_2d, lap2_2d}` × 2 起点（共 28 次拟合），要求 **`nit=1` 停滞次数 = `0 / 28`** 且 `308 -> 全部` 严格通过 Mode 证书。

### 1.3 `d=1` 精确梯度 `Laplace-2` 平坦高原复核（`P0_1D_PLATEAU`）
- 在全 7 鼠 `pop_250ms_M8`、`d=1 Exp-NB`、`{lap1, lap2}` × 3 起点（共 42 次拟合）上，检验采用 `P0` 精确解析梯度后的 `lap2` 是否消除 Phase 1 中因 FD 精度导致的 Poisson 边界高原（`r = 23k–95k`）早停，同时报告 `PL050 j=4`（`Fano_fit = 1.794`）方差盗窃救援是否保持。

---

## 2. P1：真实小鼠生成协方差归因（`G0–G5`）

### 2.1 多窗口数据核验（已实测确认）
- 7 只封存小鼠全部具备 `fit_counts_T110.npy`（110 s）、`fit_counts_T220.npy`（220 s）、`fit_counts_T440.npy`（440 s）、`fit_counts_T880.npy`（880 s）及统一未来留出窗 `eval_counts.npy`（180 s）：
  - 全部通过 SHA-256、AP 时钟门、`gcons_status="no_overlap_all_windows"`；
  - 全部严格右对齐嵌套（逐位校验 `T880[-8800:] == T440`、`T440[-4400:] == T220`、`T220[-2200:] == T110`）；
  - 全部至统一 `eval_counts` 严格间隔 **`+60.0 s`**；
  - 严格复用 Phase 1 仅依据 `fit_T110` 盲选的 `M=8` 活跃单元（5-bin 整数求和守恒误差 `0`）。

### 2.2 实验臂（全部 `d=2 Exp-NB`、$P_\infty = I_2$ 正交规范、`P0` 精确解析梯度、2 对称起点）

| Arm | 训练窗 | loading 正则 $\lambda_C$ | 动力学谱正则 $\lambda_s$ | NB 离散度收缩 $(\lambda_r, \lambda_{r0})$ | 范围 |
|---|---:|---:|---:|---|---|
| `G0` | `110 s` | 0 | 0 | `(0, 0)` | 全 7 鼠 |
| `G1_T220` | `220 s` | 0 | 0 | `(0, 0)` | 全 7 鼠 |
| `G1_T440` | `440 s` | 0 | 0 | `(0, 0)` | 全 7 鼠 |
| `G1_T880` | `880 s` | 0 | 0 | `(0, 0)` | 全 7 鼠 |
| `G2` | `110 s` | **2.0** | 0 | `(0, 0)` | 全 7 鼠（目标对另扫 `{0.5, 5.0}`） |
| `G3` | `110 s` | 0 | **0.25** | `(0, 0)` | 全 7 鼠（目标对另扫 `{0.05, 1.0}`） |
| `G4` | `110 s` | 0 | 0 | `(0.5, 0.1)` | 全 7 鼠 |
| `G5_T110` | `110 s` | 2.0 | 0.25 | `(0.5, 0.1)` | 全 7 鼠 |
| `G5_T880` | `880 s` | 2.0 | 0.25 | `(0.5, 0.1)` | 全 7 鼠 |

正则项显式定义：
- $\mathcal{P}_{\mathrm{load}}(C) = \frac{\lambda_C}{2}\sum_{j=1}^M \|c_j\|_2^2$
- $\mathcal{P}_{\mathrm{spec}}(u_1, u_2) = \frac{\lambda_s}{2}\sum_{k=1}^2 \frac{s_k^2}{1 - s_k^2}$（惩罚 $s_k \to 1$ 引发的平稳指数方差放大）
- $\mathcal{P}_{\mathrm{disp}}(\log r) = \frac{\lambda_r}{2}\sum_{j=1}^M (\log r_j - \overline{\log r})^2 + \frac{\lambda_{r0}}{2}(\overline{\log r} - \log 5)^2$

拟合总数：`P0_POISSON_OPT_FIX` `28` + `P0_1D_PLATEAU` `42` + `P1` 主矩阵 `7 × 9 × 2 = 126` + 目标对敏感性 `2 × 4 × 2 = 16` = **`212` 次拟合**。

### 2.3 全面生成与预测联合评估套件（禁止仅看 NLL）
所有 `P1` 优胜模型均在严格未见的统一 `eval_counts.npy`（720 仓，180 s）上评估：
1. **1 步因果 SMC BPF NLL**：`3 × P=2048` + `P=4096` 稳定性检验（要求 `|NLL_4096 - mean_2048| <= 0.01`）。
2. **多步联合评分（`H = 1, 4, 8`）**：在 84 个无重叠起点 $t_0 = 40, 48, \dots, 704$ 上开环推进并计算联合 $H$-step NLL 及累计 `H=8` 总和协方差 Frobenius 相对误差（`cum8_cov_frob_rel`, `cum8_var_med_rel`）。
3. **1 步条件预测协方差校准**：平均条件预测协方差 $\mathbb E[\operatorname{Cov}(Y_t\mid y_{1:t-1})]$ 对比实现残差协方差（`cond_cov_frob_rel`, `cond_var_ratio_med`, `cond_zscore_var_med`）。
4. **闭式平稳矩**：`cov_frob_rel`、`offdiag_cov_frob_rel`、`var_ratio_max_vs_eval`、`var_ratio_max_vs_fit`、`fano_med_rel`、`fano_mae`、滞后 `{1, 2, 4}` 协方差误差。
5. **长程自由生成回滚（`N_roll = 200` 条，`T_eval = 720`）**：无条件平稳生成（`MC_RATE_CAP = 15.0` 并显式记录 `rollout_n_rate_capped`），报告回滚中位 `cov_frob_rel`、`offdiag_cov_frob_rel`、`lag1_frob_rel`、`fano_med_rel`、归一功率谱对数误差 `psd_log_mae`，以及真实 `eval` 方差与非对角协方差落入回滚 `[2.5%, 97.5%]` 包络的覆盖率（`env95_var_cov`, `env95_offdiag_cov`）。
6. **随机化离散 PIT**（Czado et al., 2009）：基于 1 步粒子混合 CDF 计算 `pit_ks_stat`、`pit_hist10_l1`、`pit_cov90`、`pit_mean`、`pit_std`。
7. **零率与尾概率（`k in {5, 10, 20}`）MAE**：同时报告平稳 Rao-Blackwellized 与 1 步条件误差。

---

## 3. 预注册硬工程门（`G1–G7`）与科学评判维度（`S1–S5`）

- `G1_preserve_8layer_and_m8_35_ok`：8 层历史冻结 SHA 与 M8 manifest + 35 个 `.npy` SHA 全部一致。
- `G2_protocol_and_strict_finite_ok`：协议 SHA 一致、零 `NaN`/`Infinity` token、零 `RuntimeWarning`。
- `G3_p0_grad_verify_ok`：`Structured O(T)` vs `PyTorch float64 AD` 全组合最大相对误差 `<= 1e-10`，vs `FD` `<= 1e-5`，正则梯度 `<= 1e-7`。
- `G4_p0_poisson_opt_fix_ok`：28/28 `d=2 Exp-Poisson` 拟合通过 Mode 证书且 `0/28` `nit=1` 停滞。
- `G5_count_ll_sanity_and_certs_ok`：`212/212` 拟合全部 `log_marg_lik <= 1e-9`（`0` 正值异常）且 `212/212` 通过统一 Mode 证书。
- `G6_complete_212_fits`：拟合总数与全部子块完整，无静默丢弃。
- `G7_independent_validation_ok`：独立验证脚本对 `CSH_ZAD_025` 与 `DY_009` 的真实 `G0`/`G5_T880` 终点复跑 `Structured O(T)` vs `PyTorch AD` 相对误差 `<= 1e-10`，且全部 `P1` 优胜模型 `SMC P=4096 vs P=2048 <= 0.01`。

`S1–S5`（描述性归因）：对比 `G0` 与 `G1–G5` 在目标过冲对、全 7 鼠及 Wheel-3 上的（1）1 步与多步 NLL；（2）平稳与回滚协方差误差；（3）方差过冲比与谱参数 $(s_1, s_2)$ 移动；（4）PIT/PSD/零率/尾概率校准；（5）预测-生成 Pareto 前沿。
