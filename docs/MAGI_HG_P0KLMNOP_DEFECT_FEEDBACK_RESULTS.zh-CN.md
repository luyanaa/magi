# MAGI-HG P0-K–P0-O 与 P0-D v2：缺陷反馈下一轮结果报告（zh-CN）

日期：2026-12-18  
分支：`exp/magi-v2-sync-objective`  
协议：`results/magi_hg/p0klmnop_protocol.json`  
协议 SHA-256：`688c8b66dd0132a9f7576bbe760f79508e916a6660f6b250dc6c5eb31380a873`  
设计文档：`docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_DESIGN.zh-CN.md`  
设计 SHA-256：`da6bbbe49ac781bcf1968e9035f882c417c65b4e4d6a03e83d2d7e4616ac3c20`  
冻结文件数：27（`p0klmnop_common.EXPECTED_FROZEN` 与协议 `frozen_actual` 一致）；只读引用数：37。

## §0 边界、状态与旧归档保护

- 所有新结果 JSON 顶层均为 `scored=false`、`promotion="none"`。
- 真实 6 鼠联合漂移拟合保持 HOLD：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`。
- **数据范围边界**：本轮所有“真实 6 鼠”结果均来自同一 6 只小鼠（`CSH_ZAD_029`、`KS094`、`UCLA034`、`ZFM-02373`、`ZM_2240`、`ZM_2241`），只是**同一 6 鼠上的不同端点/不同维度审计**，不是独立队列复现。
- 旧归档全部只读，27 个冻结文件 SHA-256 未变；旧阈值未放宽、旧 FAIL 未改写、未重跑旧归档来改变 verdict。
- 旧 P0-D 只读校验：旧 score SHA `4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36`，旧 validation SHA `d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230`；旧 verdict=FAIL，旧 6 个 cell 全 FAIL（旧 gh/quad/tail 全 false；旧 archive 仅 KS094、ZM_2240 通过）。
- 禁止项检查：未扩大潜态维数；未新增旧 P0-A 种子；未以 P0-A 积分解码器替代解码器；未把 `0.20` 改为 `0.201`；P0-D v2 未导入/调用旧 `p0d_quadrature_tail_audit.py` 的 `_Quadvals`/`_quad_tail_scalar`/`_sb_tail`/`quadrature_tail_batch`。

### 0.1 总结论

| 缺陷项 | 模块 | verdict | 未通过门 |
|---|---|---|---|
| 5.1 | P0-K `p0k_nb_joint_r.py` | **FAIL** | `K-JOINT-GAIN=false`（其余四门 true） |
| 5.2 | P0-L `p0l_variance_decomposition.py` | **FAIL** | `L-GH=false`（`L-PROTO/DATA/IDENTITY/DIAG=true`） |
| 5.3 | P0-M `p0m_stationary_generation_audit.py` | **FAIL** | `M-GH=false`、`M-MC=false`、`M-SLOW=false`（`M-PROTO/DATA/OLD/FINITE=true`） |
| 5.4 | P0-N `p0n_gauge_whitening.py` | **FAIL** | `N-EQUIV=false`、`N-WHITEN-GAIN=false`（`N-PROTO/DATA/FINITE/HESSIAN=true`） |
| 5.5 | P0-O `p0o_gradient_mode_audit.py` | **FAIL** | `O-PROFILE=false`（其余七门 true） |
| 5.6 | P0-D v2 `p0d_v2_quadrature_tail_audit.py` | **FAIL** | `D2-GH/QUAD/TAIL/ARCHIVE=false`（其余五门 true；6 鼠中仅 ZM_2240 PASS） |

---

## §1 P0-K（5.1）：NB 离散度 $r_i$ 联合估计

### 1.1 预注册门与阈值（冻结）

- 主科学门 `K-JOINT-GAIN`：两合成面板同时满足
  1. `r_mean_abs_log_err` 相对 K0 降低 ≥10%（`joint_r_error_rel_reduction_min=0.1`）；
  2. `K0_obs` 相对 Frobenius 误差增量 ≤ `+0.02`；
  3. 滞后协方差（$h\in\{1,2,4,8\}$）平均相对 Frobenius 误差增量 ≤ `+0.02`；
  4. eval NLL 增量 ≤ `+0.02`。
- `K-SOLVER`：E-step 最终 `newton_converged` 比例 ≥0.95；历史有限；`F_final - F_initial ≥ -1e-6`；K1 `r` 在 `[0.05,200]` 且至少更新一次；K1/K0 初值 diff=0。
- 初值相同；`r_true=[0.8,1.2,2.0,3.5,6.0,10.0,18.0,30.0]`；`r_bounds=[0.05,200]`；max EM 25 次；预测 GH 64 阶。

### 1.2 数值结果

| 面板 | 臂 | mean $|\log(\hat r/r_{\text{true}})|$ | max $|\log(\hat r/r_{\text{true}})|$ | cov0 相对 Frobenius | 滞后协方差平均 | eval NLL | $F_{\text{init}}$ | $F_{\text{final}}$ | conv / iters | r_updated | filter Newton conv frac |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k_sim_a | K0 | 0.150747 | 0.299855 | 390.118 | 18.7917 | 2.597642 | -5084.900464 | -5010.468513 | false / 5 | false | 0.5904 |
| k_sim_a | K1 | 1.612663 | 5.521461 | 215.098 | 9.21443 | 2.573546 | -5084.900464 | -4928.039496 | false / 4 | true | 0.8511 |
| k_sim_b | K0 | 0.219398 | 0.724980 | 428.693 | 6.33623 | 2.607656 | -5063.252929 | -4989.238735 | false / 4 | false | 0.6064 |
| k_sim_b | K1 | 1.546941 | 5.521461 | 234.899 | 12.5618 | 2.587824 | -5063.252929 | -4940.024004 | false / 5 | true | 0.9202 |

K1 $r$ 估计与比值：

- `k_sim_a` K1：`r_hat=[199.999972, 199.999974, 3.05868, 4.64707, 8.03072, 12.69421, 22.20349, 13.27146]`；`r_ratio=[250.0, 166.6666, 1.52934, 1.32773, 1.33845, 1.26942, 1.23353, 0.44238]`。前两个 probe 顶到 `r=200` 上界。
- `k_sim_b` K1：`r_hat=[199.999975, 199.999973, 1.88765, 2.80486, 7.59014, 11.43034, 45.04263, 25.23829]`；`r_ratio=[250.0, 166.6666, 0.94383, 0.80139, 1.26502, 1.14303, 2.50237, 0.84128]`。同样前两个 probe 顶到上界。

联合增益分解：

| 面板 | cov0 delta (ok) | lag cov delta (ok) | eval NLL delta (ok) | r 误差相对降低 (ok) |
|---|---|---|---|---|
| k_sim_a | -175.0202 (true) | -9.57726 (true) | -0.024096 (true) | **-9.69780 (false)** |
| k_sim_b | -193.7943 (true) | **+6.22554 (false)** | -0.019832 (true) | **-6.05085 (false)** |

### 1.3 判定与限制

- `K-JOINT-GAIN=false` 是如实失败：K1 虽改善 `cov0` 与 eval NLL（k_sim_a 的滞后协方差也改善），但两面板 $r$ 误差大幅恶化（约 $0.15\to1.61$、$0.22\to1.55$），且 `k_sim_b` 滞后协方差增差 `+6.2255`；两面板均 `converged=false`（分别停在第 4/5 次迭代）。
- `K-SOLVER=true` 基于冻结门的可观测事实：两臂 E-step 最终均收敛且比例 1.0，历史有限，$F_{\text{final}}>F_{\text{initial}}$，K1 $r$ 在界内且已更新、初值 diff=0；这不代表 EM 已满足收敛判据。
- 未通过放宽阈值或遮蔽失败项改写结论；真实 6 鼠联合拟合未执行，保持 HOLD。

---

## §2 P0-L（5.2）：方差口径审计与全方差分解

### 2.1 口径审计结论

旧 P0-H `variance_metrics` 把两件事直接比较：
- `cond_var_*` 是 GH 混合预测条件方差 $\mathbb E[\mathrm{Var}(Y\mid z)\mid\mathcal F_t]+\mathrm{Var}(\mathbb E[Y\mid z]\mid\mathcal F_t)$；
- 旧 `emp_var` 是**每个 horizon 跨 48 个 origins 的样本方差**，既不是 pooled 无条件方差，也不是平稳解析无条件方差。

本轮独立分解把模型方差拆成平稳解析无条件方差、条件/平稳差、horizon 取样/选窗差与 pooled 差。所有 6 鼠×6 臂：

- `repro_diff_max=0.0`（旧 `variance_metrics` 精确复现）；
- 全方差恒等式残差最大 `~1e-15`（阈值 `1e-8`），`L-IDENTITY=true`；
- 36 个动物×臂的 2D pair 协方差 `pair_psd_ok=true`、`pair_rho_ok=true`；
- 旧 P0-H verdict=FAIL、旧阈值未变；`L-DIAG=true` 只表示分解可完整计算，不自动关闭旧 `H-VAR-ABS` FAIL；
- 旧归档 SHA 未变。

预注册 GH 阈值：平稳解析 512→1024 相对差 ≤`1e-6`；预测混合（最高 1024 可用）512→1024 相对差 ≤`1e-5`。`L-GH` 要求每个动物×臂全部通过；实际 `L-GH=false`。

### 2.2 GH 未通过臂（stationary mean/var, predictive mean/var；最后阶相对差）

所有臂的阶数网格均为 `[64,128,256,512,1024]`；下表列出未通过或需说明的臂，其余臂通过（H4 全动物通过；E3 在 KS094/ZFM/ZM_2240/ZM_2241 通过；KS094 H2/H3 通过；ZFM H3 通过；ZM_2240 H3 通过；ZM_2241 H3 通过）。

| 动物 | 臂 | 平稳 mean / var | 预测 mean / var | 判定 |
|---|---|---|---|---|
| CSH_ZAD_029 | E3 | 5.24e-6 / 4.52e-6 | 1.077e-5 / 6.90e-6 | 两项均 fail |
| CSH_ZAD_029 | H0 | 1.139e-6 / 3.187e-6 | 1.921e-6 / 3.773e-6 | stat fail, pred pass |
| CSH_ZAD_029 | H1 | 1.955e-6 / 3.984e-6 | 2.848e-6 / 4.218e-6 | stat fail, pred pass |
| CSH_ZAD_029 | H2 | 3.463e-4 / 9.917e-5 | 8.268e-4 / 1.472e-4 | 两项均 fail |
| CSH_ZAD_029 | H3 | 1.580e-5 / 7.066e-6 | 2.462e-5 / 1.058e-5 | 两项均 fail |
| KS094 | H0 | 2.164e-4 / 3.945e-5 | 3.376e-4 / 7.806e-5 | 两项均 fail |
| KS094 | H1 | 1.767e-4 / 4.350e-5 | 5.184e-4 / 1.064e-4 | 两项均 fail |
| KS094 | H2 | 1.375e-7 / 4.699e-7 | 2.822e-7 / 6.461e-7 | pass |
| UCLA034 | E3 | 2.595e-6 / 1.065e-6 | 4.338e-6 / 1.285e-6 | stat fail, pred pass |
| UCLA034 | H0 | 9.946e-6 / 7.406e-6 | 2.671e-5 / 9.929e-6 | 两项均 fail |
| UCLA034 | H1 | 3.172e-5 / 8.797e-6 | 4.353e-5 / 8.945e-6 | 两项均 fail |
| UCLA034 | H2 | 6.478e-7 / 2.420e-6 | 2.329e-6 / 4.831e-6 | stat fail, pred pass |
| UCLA034 | H3 | 3.740e-7 / 1.732e-6 | 9.832e-6 / 2.693e-6 | stat fail, pred pass |
| ZFM-02373 | H0 | 4.865e-6 / 1.431e-6 | 6.410e-6 / 2.044e-6 | stat fail, pred pass |
| ZFM-02373 | H1 | 7.599e-6 / 2.107e-6 | 8.077e-6 / 2.347e-6 | stat fail, pred pass |
| ZFM-02373 | H2 | 3.118e-5 / 4.833e-6 | 4.946e-5 / 1.207e-5 | 两项均 fail |
| ZM_2240 | H0 | 5.995e-7 / 1.971e-6 | 2.246e-6 / 3.613e-6 | stat var fail, pred pass |
| ZM_2240 | H1 | 1.855e-6 / 2.646e-6 | 2.940e-6 / 4.143e-6 | stat fail, pred pass |
| ZM_2240 | H2 | 2.187e-6 / 5.451e-6 | 4.385e-6 / 8.195e-6 | stat fail, pred pass |
| ZM_2241 | E3 | 8.0e-12 / 9.0e-12 | 1.9e-11 / 1.9e-11 | pass |
| ZM_2241 | H0 | 2.616e-5 / 7.097e-5 | 7.015e-5 / 1.142e-4 | 两项均 fail |
| ZM_2241 | H1 | 3.808e-5 / 6.125e-5 | 9.762e-5 / 1.273e-4 | 两项均 fail |
| ZM_2241 | H2 | 2.744e-5 / 1.130e-5 | 4.533e-4 / 4.468e-4 | 两项均 fail |
| ZM_2241 | H3 | 2e-12 / 3e-12 | 1.2e-11 / 1.4e-11 | pass |

### 2.3 全方差分解（动物×臂 H0/E3）

`components` 为记录的三个误差量（`old_cond_vs_horizon_emp`、`cond_vs_pooled_emp`、`horizon_emp_vs_pooled_emp`）；`shares%` 为记录的 `stationary_vs_pooled / cond_vs_stationary / pooled_vs_horizon` 份额；`signed means` 为记录的 `(stationary_vs_pooled, cond_vs_stationary, pooled_vs_horizon)` 有符号均值；`sum_abs` 为记录的绝对和。

| 动物 | 臂 | components（三量） | shares%（三份额） | signed means | sum_abs |
|---|---|---|---|---|---|
| CSH_ZAD_029 | H0 | 1.7679 / 1.3680 / 1.2271 | 42.77 / 14.21 / 43.02 | -0.259 / -0.386 / -0.083 | 2.853 |
| CSH_ZAD_029 | E3 | 20.4700 / 20.5471 / 1.2271 | 69.51 / 28.00 / 2.49 | 34.297 / -13.750 / -0.083 | 49.341 |
| KS094 | H0 | 1.2910 / 1.2191 / 0.5641 | 58.68 / 15.68 / 25.64 | 0.937 / -0.345 / -0.031 | 2.200 |
| KS094 | E3 | 0.6959 / 0.5809 / 0.5641 | 48.85 / 3.34 / 47.81 | 0.139 / -0.039 / -0.031 | 1.180 |
| UCLA034 | H0 | 3.9220 / 3.5892 / 1.6097 | 60.17 / 16.89 / 22.95 | 1.884 / -0.642 / -0.017 | 7.015 |
| UCLA034 | E3 | 11.1841 / 10.9102 / 1.6097 | 80.91 / 7.59 / 11.50 | 10.926 / -0.489 / -0.017 | 13.999 |
| ZFM-02373 | H0 | 1.4198 / 1.0969 / 0.6412 | 62.21 / 1.78 / 36.01 | 0.510 / -0.026 / -0.018 | 1.781 |
| ZFM-02373 | E3 | 1.1431 / 0.9945 / 0.6412 | 60.39 / 0.67 / 38.95 | -0.405 / -0.008 / -0.018 | 1.646 |
| ZM_2240 | H0 | 1.4215 / 1.1633 / 0.8104 | 51.50 / 11.32 / 37.18 | 0.443 / -0.246 / -0.067 | 2.179 |
| ZM_2240 | E3 | 1.2441 / 0.7718 / 0.8104 | 48.46 / 1.23 / 50.31 | 0.124 / -0.000 / -0.067 | 1.611 |
| ZM_2241 | H0 | 9.0142 / 8.7654 / 1.3811 | 72.88 / 14.26 / 12.86 | -6.483 / -1.480 / -0.200 | 10.738 |
| ZM_2241 | E3 | 4.0284 / 3.8434 / 1.3811 | 66.24 / 15.20 / 18.56 | -2.858 / 0.960 / -0.200 | 7.439 |

解释要点：
- `stationary_vs_pooled` 份额在多数动物×臂占主导（如 UCLA034 E3 80.91%、ZM_2241 H0 72.88%、CSH E3 69.51%）；旧 `old_cond_vs_horizon` 误差同时叠加了 pooled/horizon 取样差与条件/平稳口径差，不能直接当作“模型无条件方差失配”。
- 但分解通过不关闭旧 `H-VAR-ABS` FAIL：旧比较口径、旧阈值和旧 verdict 均保持 FAIL。

### 2.4 长轨迹验证（2048 步确定性平稳轨迹）

数值为相对误差：`mean_rel_max / var_rel_max / cov0_fro_rel / [lag1, lag2, lag4, lag8 cov_fro_rel]`。

| 动物 | 臂 | mean max | var max | cov0 | lag 1/2/4/8 |
|---|---|---|---|---|---|
| CSH_ZAD_029 | H0 | 0.0867 | 0.1485 | 0.0377 | 0.0633 / 0.1242 / 0.5644 / 2.9621 |
| CSH_ZAD_029 | E3 | 0.2059 | 0.2293 | 0.1069 | 0.2343 / 0.3124 / 0.2990 / 0.8438 |
| KS094 | H0 | 0.2358 | 0.3316 | 0.0546 | 0.0886 / 0.1223 / 0.3545 / 1.2686 |
| KS094 | E3 | 0.1216 | 0.1899 | 0.0598 | 2.1578 / 4.7716 / 6.8146 / 85.332 |
| UCLA034 | H0 | 0.0781 | 0.1131 | 0.1197 | 0.1819 / 0.2480 / 0.4773 / 0.6950 |
| UCLA034 | E3 | 0.0619 | 0.1881 | 0.0770 | 0.2778 / 0.4601 / 1.1172 / 1.762 |
| ZFM-02373 | H0 | 0.1401 | 0.1419 | 0.0542 | 0.2504 / 0.5108 / 1.7481 / 28.0657 |
| ZFM-02373 | E3 | 0.2322 | 0.2626 | 0.0949 | 2.8648 / 11.0342 / 52.3926 / **1315.1973** |
| ZM_2240 | H0 | 0.0524 | 0.0828 | 0.0466 | 0.1042 / 0.1726 / 0.5980 / 9.6709 |
| ZM_2240 | E3 | 0.1193 | 0.1964 | 0.0868 | 2.6243 / 5.3014 / 19.8815 / **380.2236** |
| ZM_2241 | H0 | 0.2949 | 0.3462 | 0.0307 | 0.0423 / 0.0533 / 0.0764 / 0.1581 |
| ZM_2241 | E3 | 0.0448 | 0.0971 | 0.0515 | 0.8766 / 1.2877 / 8.3111 / 12.0618 |

E3 的均值/方差相对误差多为中等（~0.02–0.26），但慢模态相关动物的 lag8 自协方差相对误差可放大到 85–1315 倍量级（ZFM E3 1315.2、ZM_2240 E3 380.2、KS094 E3 85.3）；说明仅靠均值/方差指标会掩盖多阶自协方差失配。

补充：ZM_2241 E3 conditional reliability 示例中，旧口径与 stable order256 的 NLL 为 `1.444790694` vs `1.444790742`（`old_minus_stable` 极小），条件均值相对误差因分母极小而可放大到 $10^9$ 量级；P0-L score 的 `caveat` 明确该门仅作诊断，旧 P0-H verdict/阈值未变。

---

## §3 P0-M（5.3）：平稳解析均值/方差 vs 自由生成审计

### 3.1 设置与门

- 12 个配置 = 6 鼠 × {H0(E1), E3_frozen(E3)}；只读 P0-H 参数，不修改 $A,Q,V_0,C,b,r$，不增强动力学。
- 每配置 `draws=128`、`seeds=3`、`steps=1024`（初态即平稳，无 burn-in）；新种子前缀 `p0m_stationary_v1`。
- 解析参考：稳定 GH，阶数 `[128,256,512,1024]`；门阈值 `gh_rel_tol=1e-6`（512→1024 均值/方差）、`z_tol=3.0`、`half_window_z_tol=3.0`、`spectral_radius_max=0.999`。
- 旧 P0-H 记录（16 draws×280 steps）另用同生成器估计 `z_old` 并报告是否落在 3σ 内。
- `M-MC` 要求全部 12 配置×3 seeds 的 `max|z_mean|, max|z_var| ≤ 3`；`M-SLOW` 要求 $\rho(A)<0.999$ 且所有配置前后半窗均值差 `max|z|≤3`；`M-GH` 要求 12 配置全过解析 GH 收敛门。

### 3.2 12 配置结果

`GH` 列为 512→1024 均值/方差相对差；`pooled max|z|` 为跨 seeds pooled 均值/方差最大 z；`max seed z` 为 3 seeds 中最大均值/方差 z；`old max|z|` 为旧 16×280 记录均值/方差最大 z。门列顺序为 `M-GH/M-MC/M-SLOW`。

| 配置 | mc_explained | GH / MC / SLOW | GH 最后阶 mean/var | pooled max&#124;z&#124; mean/var | max seed z mean/var | old max&#124;z&#124; mean/var | old_within_3 | rho | tau | half_window_ok |
|---|---|---|---|---|---|---|---|---|---|---|
| CSH_ZAD_029_E3_frozen | true | F / T / T | 5.24e-6 / 4.52e-6 | 1.255 / 1.345 | 2.405 / 2.322 | 2.155 / 1.731 | true | 0.8268 | 5.26 | true |
| CSH_ZAD_029_H0 | true | F / T / T | 1.14e-6 / 3.19e-6 | 1.397 / 1.907 | 2.060 / 1.960 | 1.191 / 1.495 | true | 0.6081 | 2.01 | true |
| KS094_E3_frozen | false | T / T / F | 6.22e-16 / 1.62e-15 | 1.510 / 1.251 | 2.454 / 1.837 | 2.975 / 3.725 | false | 0.6135 | 2.05 | false（seed1 half z 3.25） |
| KS094_H0 | true | F / T / T | 2.16e-4 / 3.94e-5 | 2.255 / 2.204 | 2.971 / 2.543 | 1.859 / 1.266 | true | 0.6667 | 2.47 | true |
| UCLA034_E3_frozen | false | F / T / F | 2.59e-6 / 1.06e-6 | 2.841 / 2.257 | 2.824 / 2.178 | 3.222 / 2.940 | false | 0.8025 | 4.54 | false（seed0 half z 3.601） |
| UCLA034_H0 | false | F / F / T | 9.95e-6 / 7.41e-6 | 1.409 / 2.498 | **3.625 / 3.134** | 1.781 / 2.401 | true | 0.8362 | 5.59 | true（seed2 z >3） |
| ZFM-02373_E3_frozen | false | T / F / T | 1.26e-15 / 2.56e-15 | 2.284 / 2.330 | **3.446 / 3.197** | 1.751 / 1.521 | true | 0.4330 | 1.19 | true（seed0/2 z >3） |
| ZFM-02373_H0 | true | F / T / T | 4.87e-6 / 1.43e-6 | 2.195 / 2.254 | 2.562 / 2.081 | 3.283 / 1.311 | false | 0.5246 | 1.55 | true |
| ZM_2240_E3_frozen | false | T / T / F | 5.37e-16 / 1.86e-15 | 1.244 / 1.103 | 2.349 / 1.879 | 1.947 / 1.889 | true | 0.5248 | 1.55 | false（seed1 half z 3.207） |
| ZM_2240_H0 | false | F / T / F | 5.99e-7 / 1.97e-6 | 0.795 / 1.232 | 1.341 / 1.570 | 2.355 / 2.692 | true | 0.4653 | 1.31 | false（seed2 half z 3.329） |
| ZM_2241_E3_frozen | true | T / T / T | 8.14e-12 / 9.23e-12 | 1.889 / 1.637 | 2.502 / 1.833 | 1.979 / 2.371 | true | 0.7533 | 3.53 | true |
| ZM_2241_H0 | false | F / F / T | 2.62e-5 / 7.10e-5 | 1.553 / 2.930 | **2.506 / 3.141** | 3.112 / 2.251 | false | 0.8836 | 8.08 | true（seed1 z var >3） |

- 仅 `ZM_2241_E3_frozen` 一个配置全门通过并 verdict=PASS；其余 11 个配置 FAIL，整体 `M-GH/M-MC/M-SLOW=false`、verdict=FAIL。
- `mc_explained=false` 的配置：`KS094_E3_frozen`、`UCLA034_E3_frozen`、`UCLA034_H0`、`ZFM-02373_E3_frozen`、`ZM_2240_E3_frozen`、`ZM_2240_H0`、`ZM_2241_H0`。即使部分配置 pooled z 不超 3，单 seed 最大 z 仍超 3（UCLA_H0、ZFM_E3、ZM_2241_H0），因此不能归因为蒙特卡洛抽样误差。
- 所有配置 $\rho(A)<0.999$，`M-SLOW` 失败均来自前后半窗均值差 z>3，而非谱半径超限。
- `M-GH` 失败是解析参考本身 512→1024 未收敛（例如 KS094 H0 2.16e-4、CSH E3 5.24e-6、ZM_2241 H0 7.10e-5），不是生成/解析实现异常；未放宽收敛阈值。
- 旧 P0-H `H-VAR-ABS` 失配**不能**被本轮结果解释为单纯 MC 误差；旧 FAIL、旧阈值与旧自由生成记录均保留，未修改动力学。

---

## §4 P0-N（5.4）：潜态坐标 gauge 白化证伪实验

### 4.1 门与等价性

白化变换：$z'=L^{-1}z,\ A'=L^{-1}AL,\ Q'=L^{-1}QL^{-\top},\ C'=CL,\ b'=b,\ \mu_0'=L^{-1}\mu_0,\ V_0'=L^{-1}V_0L^{-\top}$，应有 $P_\infty'=I$、$Q'=I-A'A'^\top$。

冻结阈值：`equiv_abs_tol_laplace=1e-6`、`equiv_abs_tol_logjoint=1e-8`、`equiv_abs_tol_obs=1e-10`、`equiv_abs_tol_pinf=1e-8`、`equiv_abs_tol_q_identity=1e-8`、`flat_tol=1e-8`、`cond_ratio_max=0.8`、`opt_f_allow_drop=1e-4`。冻结实现要求 Laplace F 的绝对与相对差均 ≤`1e-6`。

真实 12 配置等价性（`lap_abs / lap_rel / logjoint_abs / logjoint_rel / obs_max / pred_nll_max / stat_mean_abs / stat_var_abs / flat_max_F_rel / min_eig_Q_whiten / logdet_L`）：

| 配置 | lap_abs | lap_rel | logjoint_abs | obs_max | pred_nll_max | stat_mean_abs | stat_var_abs | flat_max_F_rel | min_eig_Q_w | logdet_L |
|---|---|---|---|---|---|---|---|---|---|---|
| CSH_E3 | 1.59e-7 | 2.24e-11 | 9.09e-13 | 2.84e-14 | 1.78e-15 | 8.88e-16 | 4.26e-14 | 2.94e-11 | 0.297 | -3.7485 |
| CSH_H0 | 3.08e-8 | 4.57e-12 | 3.18e-12 | 1.42e-14 | 1.07e-14 | 1.78e-15 | 2.13e-14 | 9.38e-12 | 0.607 | -4.5588 |
| KS094_E3 | 1.04e-10 | 1.81e-14 | 1.42e-12 | 3.55e-15 | 1.78e-15 | 1.11e-16 | 8.88e-16 | 1.59e-16 | 0.604 | 0.3522 |
| KS094_H0 | 1.00e-7 | 1.77e-11 | 2.27e-12 | 2.84e-14 | 7.99e-15 | 5.55e-16 | 4.44e-15 | 3.22e-11 | 0.506 | -3.9964 |
| UCLA034_E3 | **3.70e-5** | 3.86e-9 | 1.19e-12 | 1.42e-14 | 2.66e-15 | 1.78e-15 | 4.97e-14 | 8.85e-10 | 0.352 | -0.4278 |
| UCLA034_H0 | 1.99e-8 | 2.15e-12 | 4.55e-13 | 2.84e-14 | 3.91e-14 | 1.33e-15 | 2.84e-14 | 4.12e-12 | 0.277 | -3.1685 |
| ZFM_E3 | 7.88e-10 | 1.40e-13 | 2.02e-12 | 7.11e-15 | 1.78e-15 | 8.88e-16 | 7.11e-15 | 2.68e-13 | 0.763 | 0.4274 |
| ZFM_H0 | 3.97e-10 | 6.83e-14 | 2.10e-12 | 7.11e-15 | 2.66e-15 | 8.88e-16 | 7.11e-15 | 1.56e-16 | 0.695 | -0.3923 |
| ZM_2240_E3 | 1.79e-9 | 2.53e-13 | 1.14e-13 | 3.55e-15 | 1.78e-15 | 8.88e-16 | 5.33e-15 | 2.70e-13 | 0.615 | 1.3182 |
| ZM_2240_H0 | 7.20e-10 | 1.06e-13 | 1.59e-12 | 1.42e-14 | 2.66e-15 | 4.44e-16 | 7.11e-15 | 1.32e-11 | 0.576 | -2.7944 |
| ZM_2241_E3 | 4.07e-7 | 5.93e-11 | 5.68e-14 | 1.42e-14 | 1.78e-15 | 8.88e-16 | 2.84e-14 | 7.48e-11 | 0.430 | 0.9030 |
| ZM_2241_H0 | 1.91e-8 | 2.86e-12 | 4.55e-12 | 2.84e-14 | 1.78e-14 | 2.78e-16 | 5.68e-14 | 1.15e-11 | 0.212 | -4.3214 |

所有真实配置 logjoint_abs ≤2.27e-12、obs ≤2.84e-14、预测 NLL ≤3.91e-14、平稳方差 ≤5.68e-14、`flat_max_F_rel` ≤2.94e-11；`Pinf_whiten` 与 $I$ 差、`Q_whiten` 与 $I-A'A'^\top$ 差均在 `~1e-15` 量级。唯一等价失败是 `UCLA034_E3_frozen`：Laplace F 绝对差 `3.698292e-5` > `1e-6`（相对差 `3.864424e-9` 远小于阈值），因此 `N-EQUIV=false`；`flat_all_ok=true`。

### 4.2 合成 Hessian 与优化证伪

合成 `n_synth_e1`（E1，$k=2$，$n=4$，$T=120$）：`params_initial_norm_C=0.8839015`（生成值 1.53818）。平坦方向检验 `flat_all_ok=true`（max F 相对差 2.16e-16，logjoint 相对差 1.18e-16）；编码保真 `F_init_abs_diff=1.14e-13`、`logdet_L=-0.0`。

| 量 | 原始坐标 | 白化坐标 |
|---|---|---|
| Hessian 维数 | 24 | 21 |
| 数值零模数 | 0 | 0 |
| rank | 24 | 21 |
| min nonzero abs eig | 7.251e-3 | 1.519e-3 |
| max abs eig | 10.0095 | 9.9706 |
| 有效条件数 | 1380.390 | **6563.996** |
| 条件数比 white/raw | — | **4.75517**（要求 ≤0.8） |
| 优化 $F_{\text{init}}$ | -525.1272534 | 同初值映射 |
| 优化 $F_{\text{final}}$ | -512.9942229 | **-516.2339814** |
| nit / nfev | 200 / 263 | 200 / 214 |
| projected_grad_inf | 3.4232732 | 0.0102618 |
| grad_norm_final | 4.8576 | 0.02045 |

- gauge 维数记录：`gl_dim=4`、`whitened_orth_dim=1`、`raw_Cnorm_fixed_remaining_dim=3`。
- 白化使有效条件数从 1380.390 **恶化**到 6563.996（比值 4.755>0.8）；虽然白化投影梯度更小（0.01026 vs 3.42327），最终 F 比原始低 `3.2397585`，违反不劣化判据（允许最多下降 `1e-4`）。
- 因此 `N-HESSIAN=true`（计算成功）、`flat_all_ok=true`，但 `cond_ok=false`、`opt_criterion_ok=false`、`all_equiv_ok=false`，主科学门 `N-WHITEN-GAIN=false`：**白化候选被证伪/无优势**，旧归档 `old_archives_unchanged=true`。未放宽阈值。

---

## §5 P0-O（5.5）：P0-I 梯度/mode 独立审计

### 5.1 范围、门与阈值

- 审计 13 个位置：`ZM_2241:{I0,I1,I2,init}`、另外 5 只真实鼠 `:{init}`、`sim_d2:{I0,I1,I2,init}`；另设 1 个参考位置 `sim_d2:ref:I3`（不计入门）。
- 门：`O-MODE`（严格 mode `gz_inf≤1e-10` 且 `iters≤200`；$F_{\text{ref}}\ge F_{\text{base}}-10^{-6}$）、`O-BLOCK`（Fisher/exact 两套 dense-vs-block `logdet`/solve/cov 差 ≤1e-8）、`O-FIXEDZ`（至少一个 floor-safe eps，逐参数 fixed-$z$ 梯度相对误差 ≤1e-4、logdet 相对误差 ≤1e-4、8 随机方向 max rel ≤1e-4）、`O-PROFILE`（至少一个 floor-safe eps，warm profile 逐参数相对误差 ≤1e-3；`profile_tol=1e-3`）、`O-BOUNDARY`、`O-FINITE`、`O-PROTO`、`O-DATA`。
- eps 网格：fixed-$z$ `{1e-3,1e-4,1e-5,1e-6,1e-7}`；warm profile `{1e-3,1e-4,1e-5,1e-6}`。cold profile 仅报告，`used_for_gate=false`。
- 全部 13 个审计位置 `block_ok/fixedz_ok/mode_ok/boundary_ok/finite_ok=true`；`O-PROFILE=false` 仅因 `ZM_2241:I0` 与 `ZM_2241:I2` 无通过 eps。

### 5.2 13 个审计位置 + 参考 I3 摘要

| 标签 | strict $F_{\text{ref}}$ | gz_inf | iters | fixed-z 通过 eps | profile 通过 eps / selected | 边界与备注 |
|---|---|---|---|---|---|---|
| ZM_2241:I0 | -6798.432857135 | 3.908e-14 | 19 | 1e-6, 1e-7 | **[] / 1e-4** | $A_\sigma=0.995$ 触顶，b 触界 1（b=40），v0_min=1.474e-4；eps=1e-3 floor 触发，min_v0=-8.20e-4 |
| ZM_2241:I1 | -6700.230790271 | 2.498e-14 | 22 | 1e-5, 1e-6, 1e-7 | 1e-4 | $A_\sigma=0.995$，b 触界 1，v0_min=1.430e-3 |
| ZM_2241:I2 | -6327.148186427 | 1.277e-15 | 22 | 1e-4, 1e-5, 1e-6 | **[] / 1e-3** | $A_\sigma=0.995$，b 触界 0，q_min=9.664，v0_min=0.795，无 floor 触发 |
| ZM_2241:init | -9007.481532244 | 7.057e-13 | 4 | 1e-4,1e-3,1e-5,1e-6 | 1e-3,1e-4,1e-5,1e-6 | $A_\sigma=0.7467$，v0_min=0.8257 |
| CSH_ZAD_029:init | -9127.028645583 | 1.741e-11 | 4 | 全 5 个 eps | 1e-3,1e-4,1e-5 | $A_\sigma=0.8770$，v0_min=0.9314 |
| KS094:init | -6113.648309625 | 5.107e-15 | 4 | 全 5 个 eps | 1e-3,1e-4,1e-5,1e-6 | $A_\sigma=0.6375$，v0_min=0.7532 |
| UCLA034:init | -10674.949423697 | 1.349e-12 | 4 | 全 5 个 eps | 全 4 个 eps | $A_\sigma=0.7037$，v0_min=0.7609 |
| ZFM-02373:init | -6227.486814364 | 3.970e-11 | 3 | 1e-3,1e-4,1e-5,1e-6 | 全 4 个 eps | $A_\sigma=0.4817$，v0_min=0.9539 |
| ZM_2240:init | -8126.588936194 | 2.442e-15 | 4 | 1e-3,1e-4,1e-5,1e-6 | 全 4 个 eps | $A_\sigma=0.8435$，v0_min=1.036 |
| sim_d2:I0 | -5000.785960786 | 1.288e-14 | 7 | 1e-5,1e-6,1e-7 | 全 4 个 eps | $A_\sigma=0.995$，b 触界 0，v0_min=2.216e-3 |
| sim_d2:I1 | -5119.806048225 | 1.976e-14 | 8 | 全 5 个 eps | 全 4 个 eps | $A_\sigma=0.5054$，v0_min=0.3152 |
| sim_d2:I2 | -4974.195512016 | 6.750e-14 | 7 | 1e-6,1e-7 | 1e-4,1e-5,1e-6 | $A_\sigma=0.9947$，v0_min=3.830e-4 |
| sim_d2:init | -5119.806048225 | 1.976e-14 | 8 | 全 5 个 eps | 全 4 个 eps | 同 I1 |
| **sim_d2:ref:I3（参考，不计门）** | -4974.170514266 | 1.569e-9 | 200（未收敛） | **[]** | **[]** | `mode_ok=false`, `fixedz_ok=false`, `profile_ok=false`；$A_\sigma=0.9933$，v0_min=3.608e-8，floor 计数 fixedz=5/profile=4 |

- 所有审计位置严格 mode 的 `gz_inf≤1e-10`，$F_{\text{ref}}-F_{\text{base}}$ 范围 `-2.014e-7`（I0）到 `+3.849e-9`（I2），满足 `-1e-6` 容差；旧 `old_mode` ZM_2241 I0 记录旧 `F_base=-6798.432856933`、旧 `gz_inf=5.263e-6`、旧 Newton iters=65（旧 mode 残差显著大于严格 mode）。
- `O-PROFILE` 失败细节：
  - `ZM_2241:I0`：`profile_fd` 所有 4 个 eps 均 fail。eps=1e-4 时 Q 相对误差 `0.002893`、V0 `0.002458`（均 >1e-3）；eps=1e-3 时 floor 不安全（min_v0=-8.20e-4）且 Q/V0 相对误差 `0.449/0.479`；eps=1e-5 时 b 相对误差 `0.004745`；eps=1e-6 时 C `0.06163`。cold profile（1e-5，仅报告）b 相对误差 `0.003263`。
  - `ZM_2241:I2`：`profile_fd` 所有 4 个 eps 均 fail；eps=1e-3 时 C 相对误差 `0.02127`、A `0.001319`、Q `0.01449`；eps=1e-4 时 Q `0.03169`；eps=1e-5 时 Q `0.694`；eps=1e-6 时 Q `0.1568`。该位置严格 mode 残差极小（`gz=1.277e-15`）、无 floor/边界问题，失败来自 warm profile 参数相对误差，而非 mode 不收敛。
- `ZM_2241:I0` 的 fixed-z 可过 eps 为 1e-6/1e-7；boundary 字段记录 `b_bound_count=1`（b=40）、`floor_triggered_base=false`、fixedz/profile 在 eps=1e-3 的 perturbed `min_v0=-0.0008197`、floor 触发各 1 次。
- Hessian 检查全部 `exact_ok=true`、`fisher_ok=true`；例如 ZM_2241 I0 exact cov max abs `1.67e-15`、solve max abs `2.22e-15`、Fisher logdet 对 block/dense 差 `5.46e-12`；Fisher 协方差与 exact 逆协方差相对 Frobenius 差 `0.08679`、logdet 差 `-59.37`（两者定义不同，不将 Fisher 协方差当作精确逆）。raw-param 审计 `G_logdet_vs_direct_max_abs` 最大 `1.746e-10`；`raw_chain_fd_compat` 仅参考（`used_for_gate=false`）且全部 `ok=true`。
- 参考 `sim_d2:ref:I3`：`fixedz_ok=false`、`profile_ok=false`、`mode_ok=false`（200 次迭代，gz `1.569e-9`），作为参考报告、不纳入审计门；`O-MODE` 的 13 个审计位置全部收敛。

### 5.3 旧 P0-I 只读与 `I-DATA=false` 归因

- 旧 P0-I verdict=FAIL 保持；旧 `old_p0i_checks` 与归档 SHA 只读未改（`read_only=true`）。
- 真实 `ZM_2241` 旧 cell SHA `56b2704b...`：旧 `checks.ok=false`、`fd_ok=false`、`reference_ok=true`；旧 `fd_checks.init` V0 梯度相对误差 `2.09075e-4`、b `6.6602e-5`（旧 tol `1e-4`），A/C/Q ok；严格 mode 重算后 fixed-z/profile 在该 init 位置通过，说明旧 init FD 失败与旧 mode/口径有关，但旧 FAIL 不被改写。
- 合成 `sim_d2` 旧 cell SHA `04b9c7f9...`：旧 `checks.ok=false`、`fd_ok=true`、`reference_ok=false`、旧 `I-DATA=false`。`i_data_attribution` 记录：旧 `I-DATA=false` 是模拟参考推断的 ESS/粒子失败（`min_ess_fraction=0.0076784` < 阈值 `0.05`；3 个 replicate，`logZ_mean=-4974.17857`，`logZ_std=0.29719`，`laplace_error=-0.00805745`；种子前缀 `p0i_pf_v1`），**不是数据加载失败**（`data_loading_ok=true`、`archive_data_checks_ok=true`、`recomputed_data_checks_ok=true`）。
- 真实鼠的 I3 参考推断不适用（`applicable=false`，I3 仅定义于 d=1,2 模拟），旧真实 `I-DATA` 为 true；`O-DATA=true` 满足冻结校验条件（旧 `ok=false`/`reference_ok=false` 如实记录且旧 verdict 保持）。

---

## §6 P0-D v2（5.6）：独立积分与正确上尾重审

### 6.1 独立性与门

- 新模块独立实现积分与上尾，不导入/调用旧 `_Quadvals`/`_quad_tail_scalar`/`_sb_tail`/`quadrature_tail_batch`；上尾使用 `K.poisson_tail_upper=gammainc(k,λ)`、`K.nb_tail_upper=betainc(k,r,λ/(λ+r))`，并用 `scipy.integrate.quad` 对选定 nworst 点独立交叉。
- 稳定 GH 阶数序列 `[16,32,64,128,256,512,1024]`；阈值：`gh_lp_tol=1e-5`、`gh_tail_tol=1e-5`、`quad_tol=1e-6`、`moment_tol=1e-5`、`mean_preserve_tol=1e-6`、`archive_nll_tol=0.005`、`unit_tail_tol=1e-12`、`s3_tie_tol=1e-12`；`tail_thresholds=[10,20,50,100,200]`。
- 6 动物：`D2-PROTO/DATA/UNIT/MOMENT/REPRO` 全动物 true。`D2-GH/QUAD/TAIL/ARCHIVE` 状态见下表（6 鼠中仅 `ZM_2240` 全门 PASS；整体 score verdict=FAIL）。

| 动物 | verdict | D2-GH | D2-QUAD | D2-TAIL | D2-ARCHIVE |
|---|---|---|---|---|---|
| CSH_ZAD_029 | FAIL | false | false | false | false |
| KS094 | FAIL | false | false | false | **true** |
| UCLA034 | FAIL | true | true | true | false |
| ZFM-02373 | FAIL | false | false | false | false |
| ZM_2240 | **PASS** | true | true | true | true |
| ZM_2241 | FAIL | false | false | false | false |

### 6.2 关键数值（归档差、GH 收敛、独立积分、矩/复现）

- `archive_diff` 最大差（S2，旧 `archive_nll_tol=0.005`）与其他臂：CSH S2 `0.00945397`（fail），S0/S1/S3/S4 分别 `6.08e-10/3.96e-10/1.64e-8/8.78e-11`；KS094 S2 `0.00427648`（pass），其余 ≤`3.64e-9`；UCLA S2 `0.01191971`（fail），其余 ≤`1.61e-10`；ZFM S2 `0.01001955`（fail），其余 ≤`3.78e-12`；ZM_2240 S2 `0.00293065`（pass），其余 ≤`2.87e-11`；ZM_2241 S2 `0.01359150`（fail），其余 ≤`1.25e-10`。
- 全动物 S0/S1 的 logprob/tail 为精确闭式（收敛阶 0，refine diff 0）；S2/S3/S4 的自适应 GH 关键结果：

| 动物 | S2 logprob 阶/最后改进差 | S2 tail 阶/最后改进差 | S3 logprob 阶/最后改进差 | S3 tail 阶/最后改进差 | quad max lp / max tail |
|---|---|---|---|---|---|
| CSH_ZAD_029 | 1024 / 3.87849e-5（未收敛） | 1024 / 6.89376e-4（未收敛） | 1024 / 3.87849e-5（未收敛） | 1024 / 6.89376e-4（未收敛） | 2.06069e-8 / 1.72610e-4 |
| KS094 | 256 / 7.82066e-6（收敛） | 1024 / 9.38763e-5（未收敛） | 512 / 2.6098e-6（收敛） | 1024 / 1.34994e-4（未收敛） | 6.4975e-8 / 5.36118e-5 |
| UCLA034 | 128 / 2.3529e-6（收敛） | 128 / 4.4359e-6（收敛） | 512 / 4.6094e-7（收敛） | 1024 / 3.0045e-6（收敛） | 2.7915e-10 / 4.13346e-7 |
| ZFM-02373 | 512 / 1.2261e-6（收敛） | 1024 / 1.4620e-5（未收敛） | 512 / 1.2261e-6（收敛） | 1024 / 1.4620e-5（未收敛） | 6.6669e-12 / 2.76730e-6 |
| ZM_2240 | 256 / 8.4176e-9（收敛） | 128 / 2.4812e-6（收敛） | 512 / 5.9136e-6（收敛） | 1024 / 4.0742e-6（收敛） | 1.3867e-9 / 7.5736e-7 |
| ZM_2241 | 512 / 6.8328e-6（收敛） | 512 / 6.5407e-7（收敛） | 1024 / 8.4088e-4（未收敛） | 1024 / 4.7105e-5（未收敛） | 5.7853e-7 / 3.74223e-6 |

（表中 ZM_2240 的 S2 logprob 收敛阶为 256；S4_uncal 与 S2 数值一致，S4 同 S2。所有动物×臂 tail 概率均在 `[0,1]`，单调非增违例为 0；`D2-TAIL` 失败来自独立 quad 上尾不一致超过 `1e-6`，对应 CSH、KS094、ZFM、ZM_2241。）

矩/均值保真与复现：

| 动物 | moments max_scaled_err | mean_preserve max_abs | repro decoder_max_abs_diff | S0/S1 archive max | S3_match / training_only | unit_max_abs_diff |
|---|---|---|---|---|---|---|
| CSH_ZAD_029 | 1.8624e-14 | 8.8818e-16 | 1.5931e-8 | 6.0815e-10 | true / true | 3.61e-16 |
| KS094 | 1.8419e-14 | 3.5527e-15 | 1.0745e-9 | 4.1536e-11 | true / true | 3.61e-16 |
| UCLA034 | 1.6295e-14 | 7.1054e-15 | 3.2131e-9 | 1.6058e-10 | true / true | 3.61e-16 |
| ZFM-02373 | 1.7875e-14 | 1.7764e-15 | 7.2615e-10 | 2.3954e-11 | true / true | 3.61e-16 |
| ZM_2240 | 1.7689e-14 | 3.5527e-15 | 1.1092e-9 | 2.8717e-11 | true / true | 3.61e-16 |
| ZM_2241 | 1.6321e-14 | 1.0658e-14 | 2.8229e-9 | 4.0026e-11 | true / true | 3.61e-16 |

所有矩门、均值保持门（≤1e-6）、decoder 复现门（≤1e-6）、S0/S1 归档门（≤5e-3）、单位上尾门（≤1e-12）通过；`D2-MOMENT=true`、`D2-REPRO=true`、`D2-UNIT=true`、`D2-DATA=true`、`D2-PROTO=true`。

### 6.3 旧问题关闭状态（closure_report）

| 字段 | 值 |
|---|---|
| `old_p0d_verdict` / `old_p0d_verdict_unchanged` | FAIL / true |
| `old_gh256_nonconvergence_observed` / `old_gh256_nonconvergence_closed` | true / **false** |
| `old_independent_quadrature_inconsistency_observed` / `..._closed` | true / **false** |
| `old_archive_diff_observed` / `new_archive_diff_persists` | false / **true** |
| `old_tail_failure_observed` / `old_tail_issue_not_automatic_closure` | true / true |
| `tail_issue_evaluated_by_independent_new_gate` | true |
| `new_D2_GH_pass` / `new_D2_QUAD_pass` / `new_D2_TAIL_pass` / `new_D2_ARCHIVE_pass` | false / false / false / false |
| `new_p0d_v2_verdict` | FAIL |

- 旧 GH256 不收敛与旧独立积分不一致在本轮独立实现中**仍未关闭**：多只动物/臂在最高阶 1024 的 logprob 或 tail refine diff >1e-5，且 CSH/KS094/ZFM/ZM_2241 的独立 `quad` tail 差 >1e-6。
- 旧 P0-D 归档差在本轮记录为 `old_archive_diff_observed=false`，但新 v2 的 S2 归档差仍持续存在（最大 `0.01359150`，超过旧 `0.005` 容差），故 `D2-ARCHIVE=false`；未修改旧归档或旧阈值。
- 旧上尾失败不自动关闭，由新独立 `D2-TAIL` 重新评价并如实 FAIL。

### 6.4 队列 NLL（adapted，描述性）

| 臂 | 全窗口 NLL | h=4 NLL | h=8 NLL |
|---|---|---|---|
| S0 | 1.8162443364 | 1.8805712884 | 1.8975739871 |
| S1 | 1.5110122073 | 1.5416646100 | 1.5610996233 |
| S2 | 1.4781028643 | 1.5070428812 | 1.5099879109 |
| S3 | 1.4290390249 | 1.4528575440 | 1.4650317059 |
| S4_uncal | 1.4781028643 | 1.5070428812 | 1.5099879109 |

对比：S0-S1 `0.30523213`；S0-S2 `0.33814147`；S1-S2 `0.03290934`；S2-S3 `0.04906384`。S3 在训练窗选择尺度后在 adapted NLL 上优于 S2，但本轮未通过 GH/QUAD/TAIL/ARCHIVE 门，不能作为晋升证据；所有值均为 `scored=false`、`promotion="none"`。

---

## §7 验证、产物与限制

### 7.1 验证与 SHA

- 在协议 SHA `688c8b66dd0132a9f7576bbe760f79508e916a6660f6b250dc6c5eb31380a873` 下，六模块全部 `aggregate` + `validate` 重跑完成（rc=0）：所有 validation JSON `all_checks_pass=true`，无结构/SHA/有限性/声明一致性失败（P0-D v2 `errors=[]`，P0-L/M/N/O `fails=[]`）；验证门不把科学门 false 改写为验证失败。
- P0-K score SHA `83f73aa2c9180d5e04b47e99cae5dd894b529837a96e288a70578939f9cfbf1b`（validation SHA `67ad4f74d8c812bdcd6239518f8c34d4fe331abcb4fca0e858cfe16b5122c0e5`）；P0-D v2 validation SHA `aad9a0378c55ff7b3175de3c1c6d4e54762b554da2469f14603e5b0d684f84e0`，score SHA `986dab7c4a7470aa2f13d784c898fe8024aa39ab38bd94ab902909a3aaf44b67`。
- 全部 27 个冻结/只读文件 SHA-256 与本轮协议 `EXPECTED_FROZEN` 一致；协议 SHA 与设计 SHA 见文首。
- 新产物路径：
  - P0-K：`results/magi_hg/p0k_nb_joint_r_cells/`、`p0k_nb_joint_r_{score,validation}.json`
  - P0-L：`results/magi_hg/p0l_variance_decomposition_cells/`、`p0l_variance_decomposition_{score,validation}.json`
  - P0-M：`results/magi_hg/p0m_stationary_generation_audit_cells/`、`p0m_stationary_generation_audit_{score,validation}.json`
  - P0-N：`results/magi_hg/p0n_gauge_whitening_cells/`、`p0n_gauge_whitening_{score,validation}.json`
  - P0-O：`results/magi_hg/p0o_gradient_mode_audit_cells/`、`p0o_gradient_mode_audit_{score,validation}.json`
  - P0-D v2：`results/magi_hg/p0d_v2_quadrature_tail_audit_cells/`、`p0d_v2_quadrature_tail_audit_{score,validation}.json`

### 7.2 诚实披露的失败与未关闭项

1. **P0-K**：联合 $r$ 估计未改善 $r$ 恢复误差，两个 probe 撞到 `r=200` 上界；`k_sim_b` 滞后协方差恶化；两臂 `converged=false`（4/5 次迭代）。主科学门失败。
2. **P0-L**：旧 `H-VAR-ABS` 可被口径分解解释，但 `L-GH` 在多个臂/动物未通过（平稳与预测 GH 512→1024 超过冻结阈值），不能宣称模型方差口径校准通过；长轨迹 E3 的 lag8 自协方差误差可放大到 1315 倍。
3. **P0-M**：旧 H-VAR-ABS 失配并非单纯 MC 抽样误差；M-MC、M-SLOW、M-GH 均失败，仅 `ZM_2241_E3_frozen` 单配置通过；未增强动力学。
4. **P0-N**：`UCLA034_E3_frozen` Laplace F 绝对等价差 `3.70e-5` 超 `1e-6`；白化在合成数据上有效条件数恶化 4.755 倍、优化最终 F 低 `3.2398`，主科学门 `N-WHITEN-GAIN=false`（白化被证伪/无优势）。
5. **P0-O**：严格 mode、dense-vs-block、fixed-z、boundary、finite 全部通过；但 `ZM_2241:I0` 与 `ZM_2241:I2` warm profile 无任何 eps 达到 `1e-3` 逐参数相对误差（I0 受 $A_\sigma$ 触顶/b 触界及参数敏感度影响，I2 在 mode 残差极小时仍因 Q/C/A 等参数相对误差失败）；参考 I3 不收敛（200 iters、gz `1.57e-9`）但明确为 reference-only。旧 P0-I FAIL 保留；sim_d2 旧 I-DATA=false 归因为参考 ESS 0.00768<0.05，不是数据加载。
6. **P0-D v2**：GH256 不收敛与独立积分不一致未关闭；S2 归档差最大 `0.01359` 仍超过 `5e-3`；`D2-QUAD/D2-TAIL` 在重尾/高方差配置失败（CSH、KS094、ZFM、ZM_2241）；仅 `ZM_2240` 单动物全门 PASS。旧 P0-D FAIL、旧阈值、旧归档 SHA 全部保持。
7. **范围限制**：真实鼠结果均来自同一 6 鼠、不同端点/维度，非独立队列复现；没有新真实队列、没有新 P0-A 种子、没有提升潜态维数、没有修改解码器或 `0.20/0.201` 设置；所有结果 `scored=false`、`promotion="none"`，真实面板联合拟合仍 HOLD。
