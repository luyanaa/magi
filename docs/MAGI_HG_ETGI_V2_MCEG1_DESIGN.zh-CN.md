# MAGI-HG ETGI v2 Moment-Constrained Emission Geometry (`etgi_v2_mceg1`) 设计文档

> 状态：`scored=false`，`promotion=none`，`nonlogconcave_nb_deployment_authorized=false`，`hnu1_deferred=true`  
> 基线提交：`399595c`（`exp/magi-v2-sync-objective`，已归档 `etgi_v2_ext1_*`）  
> **数据范围与独立性边界**：`ext6`（6 只 IBL Brain-Wide Map 未见小鼠：`ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094`）与 `dev7`（7 只既有开发小鼠：`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`）**严格分离评价、绝不合并统计**；二者均属同一公开 IBL Brain-Wide Map release。`HNU1-R` 按指令暂缓；`Z-P0-C1..C5/D1/E2` 已归档不重复执行；本轮完成后推进斑马鱼外部迁移（`Z-External-E1`）。

## 1. 目标：关闭两项剩余 P0 阻碍

`etgi_v2_ext1`（`399595c`，`7/7` 门控 PASS，`E1` `6/6` G5 挽救）暴露了两项阻止最终生成模型冻结的 P0 缺陷：

1. **P0-1（`H=8` 开放环路路径权重退化）**：`CSH_ZAD_029 Ext_A_Reg d=8 gap240` 出现 `h8_abs_diff_4096_vs_2048 = 0.038045`、`h8_path_ess_min = 1.0`、`h8_path_ess_med = 1.376`（前五名全部为 `d=8`，`0.0268–0.0380`）。
   - **修复方案**：采用精确链式法则顺序条件分解
     $$\log p(y_{t:t+7}\mid\mathcal{H}_{t-1}) = \sum_{k=0}^{7} \log p(y_{t+k}\mid\mathcal{H}_{t-1}, y_{t:t+k-1})$$
     在每个起点 $t$ 主滤波更新**之前**克隆独立分支粒子 `Z_br = Z.copy()` 与独立 CRN 随机数流 `rng_br`（键仅含 `(cohort, animal, M, d, seed_idx, n_particles, t)`），逐步执行 2 分量防御混合 SMC（`0.85 Lap + 0.15 Prior`，权重比上界 `6.667`），并将 `etgi_v2_real4_eval._defensive_mix_update` 中无阻尼 5 步牛顿模点求解升级为独立模块内的 Armijo 回溯阻尼牛顿（`max_iter=15, max_bt=12, armijo_c1=1e-4, step_cap=5.0, stop_tol=1e-8`，消除极端突发放电下的周期 2 振荡），分支结束后丢弃 `Z_br`，绝不污染主滤波状态或引入未来信息泄漏。将 **`h8_seq_abs_diff_4096_vs_2048 <= 0.01`** 升级为全部 `150/150` 模型的硬门控。开放环路累积预测协方差（`cum8_pred_cov` 等）保持不变。

2. **P0-2（指数发射极端平稳方差爆炸）**：`CSH_ZAD_029` 神经元 `j=3` 在拟合窗内具有高 Fano（`mu=1.5955, var=17.1227, Fano=10.7322`）。`Ext_A_Unreg d=2` 得到 `max K_jj = 95.4213`（`||C||=9.7684, stat_cov=1.8515e+73, cap_lik=8508`）；即使 `G5` 将 `cap_lik` 压至 `0`，仍有 `Ext_A_Reg d=2`: `K_jj=14.3657, stat_cov=6.3600e+07`，`Ext_B_M16_Reg d=2`: `K_jj=21.0838, stat_cov=7.6535e+11`，而 `nll1` 表现完全正常（`1.4647 / 1.2988`）。
   - **修复方案**：在冻结 `REG_G5_BASE` + `Laplace-2` 底座上构建**规范不变（`GL(d)`-invariant）**的解析矩约束家族 `M0–M5`，约束直接作用于投影协方差 $K_{jj} = C_j P_\infty C_j^\top$（在 Cayley 正交规范下 $P_\infty = I_d$，通用规范由离散 Lyapunov 方程解得）、平稳均值 $\mu_j = \Delta \exp(b_j + K_{jj}/2)$、平稳方差 $V_j = \mu_j + \mu_j^2[(1+1/r_j)e^{K_{jj}}-1]$、Fano $F_j = V_j/\mu_j$ 与 `N=50000` 普通 MC 相对标准误差 $\operatorname{RSE}_{50k,j} = \sqrt{(e^{4K_{jj}}-1)/50000}$。

## 2. 十二层不可变 SHA-256 链

在既有 11 层历史链（`v1, P0, D1, D1R1, D1R2, D1R3, real1, real2, real3, real4` + `m8` 36 文件 + `p1_ext` 4 文件 + `etgi_v2_ext1/manifest.json` SHA `ab3b0082904863693d85606e3c605dddacbf65b19f4c7b8ee7f063dfb811508d` 及 18 个 `.npy`）之上追加锁定 `etgi_v2_ext1` 四个归档 JSON（提交 `399595c`）：

- `results/magi_hg/etgi_v2_ext1_protocol.json`: `a5d96ce13c24d19034c33e2ef759b3af549f1dcf07fa69ace9d0b16276be6a9c`
- `results/magi_hg/etgi_v2_ext1_results.json`: `0443c4c10f23ebb78c8291768f232230d05a3e60d9efc2c08173e38da1693ec5`
- `results/magi_hg/etgi_v2_ext1_validation.json`: `2175570a3e3c4f0094ca15992950bf40e2635df3d340a16a25e34af5df77b7db`
- `results/magi_hg/etgi_v2_ext1_score.json`: `a1e96198aac29d1849d8478bf978c1eb580d083a113d362b0db84cc16e970951`

历史文件全部只读不改；`etgi_v2_mceg1` 仅新增独立模块与产物。

## 3. 训练期分块 Bootstrap 矩预算与 `M0–M5` 公式

仅使用 `T=110 s` 拟合窗计数（`440` bins = `11` 个无重叠 `40`-bin / `10 s` 分块），以固定确定性种子执行 `N_BOOT = 2000` 次有放回分块 Bootstrap（`ddof=0`）：
- $\hat\mu_{j,\mathrm{fit}} = \max(\bar{y}_j, 10^{-6})$，$\hat V_{j,\mathrm{fit}} = \operatorname{Var}(y_j)$，$\hat F_{j,\mathrm{fit}} = \hat V_{j,\mathrm{fit}} / \hat\mu_{j,\mathrm{fit}}$；
- $F_{j,95}$ 为 Bootstrap Fano 95 分位数，$F_{\max,j} = \max(1.25,\; 1.5 \cdot \max(\hat F_{j,\mathrm{fit}}, F_{j,95}))$；
- $m_{j,5}, m_{j,95}$ 为 Bootstrap 均值 5/95 分位数，$\mu_{\mathrm{lo},j} = \max(10^{-4},\; \min(0.8\,m_{j,5},\; 0.8\,\hat\mu_{j,\mathrm{fit}}))$，$\mu_{\mathrm{hi},j} = \max(1.25\,m_{j,95},\; 1.25\,\hat\mu_{j,\mathrm{fit}})$（确保 $\hat\mu_{j,\mathrm{fit}}$ 严格位于可行区间内）。

以 $\ell_{\mu,j} = \log\Delta + b_j + \frac12 K_{jj}$、$s_j = \operatorname{logaddexp}(0, -\log r_j)$、$w_j = s_j + K_{jj} > 0$：
- **自适应 Fano 硬约束（无裁剪、联合优化 $(C, b, \log r)$）**：
  $$g_j^{\mathrm{fano}}(\theta) = K_{jj} + \operatorname{logaddexp}(0, -\log r_j) - \operatorname{logaddexp}\big(0,\; \log(F_{\max,j}-1) - \ell_{\mu,j}\big) \le 0$$
  若初始化或终点出现 $\log(1+1/r_j) > \log(1+(F_{\max,j}-1)/\mu_j)$（即 $K_{jj}=0$ 时仅由 $r_j$ 亦不可行），显式计入 `n_r_infeasible_at_init` / `n_r_infeasible_final`，严禁静默裁剪 $K$。
- **溢出安全对数方差**：
  $$q_j = \log(e^{w_j}-1),\quad \log V_j(\theta) = \operatorname{logaddexp}(\ell_{\mu,j},\; 2\ell_{\mu,j} + q_j)$$
  ($w_j > 30$ 用 $w_j + \operatorname{log1p}(-e^{-w_j})$；否则 $\log\operatorname{expm1}(w_j)$)，其对 $w_j$ 的梯度 $\exp(\ell_{\mu,j}+w_j-\operatorname{logaddexp}(0,\ell_{\mu,j}+q_j))$ 在全实域无除零、无抵消。

| 实验臂 | 约束/惩罚（全部叠加于 `REG_G5_BASE` + `Laplace-2`） | 求解方式 |
| --- | --- | --- |
| `M0_G5` | 冻结 `G5` 基线（无额外矩约束） | 单次 L-BFGS-B |
| `M1_K_Hard` | $g_j^K = K_{jj} - 2.0 \le 0$（对应 $\mathrm{RSE}_{50k}\le 0.244$） | 光滑 AL（$M$ 维） |
| `M2_Fano_Hard` | $g_j^{\mathrm{fano}}(\theta) \le 0$ | 光滑 AL（$M$ 维） |
| `M3_Var_Soft` | 未缩放软惩罚 $\frac{\lambda_V}{2}\sum_j(\log V_j - \log\hat V_{j,\mathrm{fit}})^2$，$\lambda_V=20.0$ | 单次 L-BFGS-B |
| `M4_MeanFano_Hard` | $g_j^{\mathrm{fano}} \le 0$，$\ell_{\mu,j} - \log\mu_{\mathrm{hi},j} \le 0$，$\log\mu_{\mathrm{lo},j} - \ell_{\mu,j} \le 0$ | 光滑 AL（$3M$ 维） |
| `M5_MultiObj` | $g_j^{\mathrm{fano}} \le 0$ + 未缩放 $\lambda_V=10.0$ + 非对角 $\frac{\lambda_{\mathrm{off}}}{2}\frac{\|\mathrm{off}(\Sigma_\theta-\hat\Sigma_{\mathrm{fit}})\|_F^2}{\|\hat\Sigma_{\mathrm{fit}}\|_F^2}$，$\lambda_{\mathrm{off}}=20.0$ | 光滑 AL（$M$ 维） |

- **未缩放 vs 缩放口径**：与既有 `REG_G5_BASE` 一致，`M3`/`M5` 软惩罚项加在未缩放负对数似然目标 `obj_unscaled = -ll_use + pen_g5 + pen_mceg` 上；光滑 Rockafellar–Wets 增广拉格朗日项 $\Phi_{\mathrm{AL}}(\theta;\lambda,\rho) = \frac{1}{2\rho}\sum_m([\lambda_m+\rho g_m]_+^2-\lambda_m^2)$ 加在缩放后目标 `J_base = obj_unscaled / (T*M)` 上。`M5` 在线搜索试探点若 `max(log_mu + K_diag) > 100` 或 `max(2*log_mu + K_diag) > 150` 则返回 `NaN` 以触发安全回溯。
- **AL 调度**：`AL_MAX_OUTER=10`, `AL_RHO_INIT=20.0`, `AL_RHO_MULT=4.0`, `AL_RHO_MAX=1e7`, `AL_VIOL_TOL=1e-4`, `AL_INNER_MAXITER=250`，硬可行性门控 `FEAS_HARD_GATE_TOL=1e-3`。

## 4. 三大严格分离切片（合计 `300` 拟合 / `150` 评估）

| 切片 | 队列 | `M` | `d` | 臂数 | 起点 | 拟合数 | 获胜评估数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ext6_M8_d2_d8` | `ext6` | `8` | `2, 8` | `6` | `2` | `144` | `72` |
| `ext6_M16_d2` | `ext6` | `16` | `2` | `6` | `2` | `72` | `36` |
| `dev7_M8_d2` | `dev7` | `8` | `2` | `6` | `2` | `84` | `42` |
| **合计** | **严禁混池** | — | — | `6` | `2` | **`300`** | **`150`** |

同切片内 `M0–M5` 严格共享相同的 2 个初始点与相同的 CRN 种子键（含主滤波、`pred`、`pit` 与全部 `h8_branch` 分支起点）。

## 5. 硬门控（`G1–G7`）与科学评估维度（`S1–S4`）

1. `G1_preserve_12layer_and_data_pins_ok`：12 层历史 SHA 链 + `ext1` 18 `.npy` + `m8` 35 `.npy`。
2. `G2_protocol_and_strict_finite_ok`：规范协议哈希、设计/计划/代码 SHA 与零非有限 token。
3. `G3_mceg_oracle_gauge_grad_and_h8seq_ok`：`GL(4)` 规范不变性 `<= 1e-13`；`M1–M5` 解析梯度对 FD `<= 1e-7`、对 PyTorch AD `<= 1e-10`；`r=0.05` 不可行测试 `d(AL)/d(log_r) < 0`；`H=8` 顺序分解对精确 1D Grid `H=8` 误差 `<= 1e-3`（`ZM_2240` 与 `CSH_ZAD_029`）；主滤波零污染 `== 0.0`；`CSH_ZAD_029 Ext_A_Reg d=8 gap240` 修复前后对比满足 `h8_seq_abs_diff <= 0.005` 且 `h8_seq_ess_med >= 500.0`。
4. `G4_count_ll_sanity_and_certs_ok`：`300` 拟合 `0` 正计数边际似然异常、`0` Mode 证书失败。
5. `G5_complete_300_fits_and_150_evals`。
6. `G6_fitted_endpoint_torch_ad_and_feasibility_ok`：6 个实际拟合端点（保存 `al_lam`/`al_rho`，覆盖 `M1–M5`、`M=8,16`、`d=2,8`、`ext6/dev7`）PyTorch AD `<= 1e-10`，且全部约束臂（`M1, M2, M4, M5`）获胜解 `al_max_violation <= 1e-3` 且 Fano 约束臂（`M2, M4, M5`）`n_r_infeasible_final == 0`。
7. `G7_def_smc_1step_and_h8seq_stability_ok`：全部 `150/150` 模型同时满足 `smc_abs_diff_4096_vs_2048 <= 0.01` 与 `h8_seq_abs_diff_4096_vs_2048 <= 0.01`，统一 `cap=20.0`。

科学评估维度 `S1–S4`（均对称如实报告，不改动硬门控）：
- `S1`：`CSH_ZAD_029` 极端方差灾变消除（`M8 d=2`, `M8 d=8`, `M16 d=2`）。
- `S2`：各切片 CRN 配对预测安全（`M_k - M0` 的 `Δnll1`, `Δnll8_seq`, `|Δ| <= 0.005` 比例）。
- `S3`：各切片生成协方差、非对角协方差、自由生成、最大方差比与 `RSE_50k` 改善。
- `S4`：规范不变几何与可行性统计（`max K_jj`, `max RSE_50k`, `al_max_violation`, `n_r_infeasible_init -> final`, `PR`, `n_r_at_hi`）。
