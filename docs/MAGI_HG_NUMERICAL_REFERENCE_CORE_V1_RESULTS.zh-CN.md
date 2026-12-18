# MAGI Numerical Reference Core v1 结果报告（zh-CN）

- 分支：`exp/magi-v2-sync-objective`
- 日期：2026-12-18
- 状态：**Phase 1 通过（8/8）**，**Phase 2 通过（9/9）**，**Phase 3 门控允许但本轮未执行**；`sim_d2:I3` 仅作 reference-only 诊断；真实 6 鼠联合漂移拟合维持 HOLD。
- 所有新结果 JSON 顶层均为 `"scored": false`、`"promotion": "none"`、`"real_panel_joint_fit_authorized": false`、`"real_panel_joint_fit_executed": false`。
- 旧 FAIL、旧档案、旧协议、旧设计、旧冻结脚本、旧结果、旧报告**全部只读未改**；27 个 frozen 文件与 20 个 old readonly 文件 SHA 校验全部通过（`frozen_all_ok=true`、`old_all_ok=true`）。

---

## 0. 冻结基准与约束

| 对象 | SHA-256 |
|---|---|
| `results/magi_hg/nrc_v1_protocol.json` | `dfc42c73c5d08998927f65391340aa887031cf7c8c8a6081b12ac85df9180ce8` |
| `docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md` | `026aa8fd5e0fbbea16b639bed9600680b2b12f13a8eb1c866f8c60155e702760` |
| `scripts/magi_hg_nrc_v1_freeze_protocol.py` | `d5caa04a05491e48fb51507e2564a4d485b6abe87cf5dca23fafe2e1f622ee49` |

- 冻结数量：`frozen_count=27`，`old_readonly_count=20`；各阶段结果中的 `frozen_checks` 均复核通过。
- 冻结阈值未修改；本轮没有重算或改写旧 FAIL。
- 设计文档 §3 写“以上十一项/AND(以上十一项)”为笔误：冻结协议 `gates.phase2` 精确列出 **9 项** Phase 2 门控，本轮实现按协议 9 项执行，并在 `nrc_v1_gates_score.json` 的 `design_doc_erratum_note` 中记录；冻结设计文档未修改。
- 源码审计：未调用旧 `p0d_quadrature_tail_audit.py` 的 `_Quadvals`、`_quad_tail_scalar`、`_sb_tail`、`C.quadrature_tail_batch`，未调用 `p0i._real_setup`、`p0hij_common.fit_slice_prep`、`p1.load_animal_counts`。计数缓存仅使用 `/tmp/magi_p0_counts_cache.npz`。

---

## 1. Phase 1 独立数值参考核心（P1-ALL = true）

验证文件 `results/magi_hg/nrc_v1_phase1_validation.json`：`all_checks_pass=true`、`problems=[]`。

| 门控 | 结果 | 关键数值 / 证据 |
|---|---|---|
| `P1-QUAD-REF` | true | 预测混合 E1/E3：old o512 `4.44e-16 / 2.50e-16`，new o512 `1.11e-16 / 1.11e-16`；平稳矩 d=1/d=2 abs err `<=1.11e-16` |
| `P1-GEN-MOMENTS` | true | 生成矩独立核对；max abs(z)：`E1_d1=0.9594`、`E3_d1=0.7517`、`P_ref_d2_E1=0.5484`、`P_ref_d2_E3=0.9716` |
| `P1-POSTERIOR-GRID` | true | 后验网格 refine 误差 d=1 max `3.33e-16`、d=2 `5.49e-11 / 4.72e-11`；Laplace covariance 4 例 exact/fisher 均 `positive=true, ok=true`；exact `var_diff_max` `1.67e-4~2.01e-3`，Fisher `5.84e-3~5.38e-2` |
| `P1-EMIT-REF` | true | mpmath 50 dps、交叉核对；Poisson 20 点、NB 36 点。max pmf/tail abs err：Poisson new `1.11e-16 / 6.66e-16`、old `2.78e-17 / 2.22e-16`；NB new `3.33e-16 / 9.99e-16`、old `3.33e-16 / 4.44e-16`；scale_rel 均远小于阈值 `1e-9`；交叉 pmf/tail 误差 `<=4.01e-51 / 4.18e-53` |
| `P1-ORACLE` | true | 合成 oracle：`A_hat=0.561207`、`Q_hat=0.221968`、`V0_hat=0.340125`、`mu0_hat=0.183738`；`C_max_abs_bias=0.10956`、`b_max_abs_bias=0.093857`；L-BFGS-B `success=true, nit=8, grad_inf=1.19e-8, hessian_min_eig=57.40` |
| `P1-LAPLACE-AD` | true | fixed-z 直接项与 profile 隐式项 AD/FD 一致；详见 §3 |
| `P1-UCLA-LOCATE` | true | UCLA034 E3 数值定位完成；详见 §3 |
| `P1-I3-DIAG` | true | `sim_d2:I3` reference-only 诊断通过；详见 §4 |

数值实现备注：

- `numpy.polynomial.hermite.hermgauss(512)` 返回 NaN 权重；改用 Golub-Welsch 概率论 Hermite Jacobi 矩阵（`scipy.linalg.eigh_tridiagonal`）实现 `stable_gh_normal`，权重归一化为 1。与旧 `K.stable_gh_nodes` 节点差 `<=2.5e-14`、权重差 `<=2.0e-15`。
- 旧 `K.mixture_predictive_stable(order=512)` 出现 `divide by zero in log` RuntimeWarning（旧零权重 log），与 mpmath 参考差 `<=4.44e-16`，不作为失败。
- 独立参考使用 mpmath、Golub-Welsch GH 与联合网格；旧实现仅用于对比和读取参数，不用新旧互证替代独立参考。

---

## 2. P0-M 统计解释纠错与 bootstrap max-T 联合零分布

### 2.1 旧报告错误句与纠正

旧报告 `docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_RESULTS.zh-CN.md` 第 201 行称：“即使部分配置 pooled z 不超 3，单 seed 最大 z 仍超 3（UCLA_H0、ZFM_E3、ZM_2241_H0），因此不能归因为蒙特卡洛抽样误差。”

该推断不成立：从多个配置/多个统计量中取最大值再固定阈值 `|z|>3`，其零分布最大统计量本身右偏，不能把单 seed 的 `max|z|>3` 直接当作拒绝正常蒙特卡洛抽样波动的证据。本轮不修改旧 FAIL 或旧阈值，而是在新冻结协议下用参数化 bootstrap 构造 `max T` 联合零分布重新校准。

旧逐项门控 `M-MC / M-GH / M-SLOW` 原样保留。旧每个 cell 中 `M-MC` 与 `M-GH` **并非全 false**：`M-MC` 9 个 cell 为 true、3 个为 false；`M-GH` 4 个为 true、8 个为 false（`all_old_M_MC_false=False`、`all_old_M_GH_false=False`）。各 cell 实际值：

| cell | `M-MC` | `M-GH` |
|---|---|---|
| `CSH_ZAD_029_E3_frozen` | true | false |
| `CSH_ZAD_029_H0` | true | false |
| `KS094_E3_frozen` | true | true |
| `KS094_H0` | true | false |
| `UCLA034_E3_frozen` | true | false |
| `UCLA034_H0` | false | false |
| `ZFM-02373_E3_frozen` | false | true |
| `ZFM-02373_H0` | true | false |
| `ZM_2240_E3_frozen` | true | true |
| `ZM_2240_H0` | true | false |
| `ZM_2241_E3_frozen` | true | true |
| `ZM_2241_H0` | false | false |

### 2.2 旧 cell 复核

`nrc_v1_p0m_bootstrap_score.json` 的 `old_cells_check`：12 个 cell SHA 全部匹配，`all_z_counts=864`，逐 cell 与全局 max 误差 `0.0`，全局 `old_max|z|=3.625499126557942`，标签 `UCLA034_H0`，与协议 `observed_T_max` 一致（`T_obs_matches_proto=true`）。

### 2.3 参数化 bootstrap max-T 结果

冻结协议参数：`B=200`、`alpha=0.05`、`draws=128`、`seeds=3`、`steps=1024`、`z_grid_count=864`、`observed_z_count=864`、`observed_T_max=3.625499126557942`、12 个 cell（6 动物 × 2 arm）。

模拟语义与旧实现逐元素核对：`Lp=chol(Pinf)`、`Lq=chol(Q)`、`z0=Lp*eps0`、`zt=A*z_{t-1}+Lq*eps_t`、`eta=z C^T+b`、softplus、`lam=clip(DT*g,0,1e7)`、E1 用 Poisson、E3 用 Gamma(r, lam/r)+Poisson；单次与批量实现相对旧 `_simulate_one` 的 `max_abs_diff=0.0`、`array_equal=True`。

种子规则：`seed_for(prefix, animal, arm, seed_index, global_draw)`，其中 `global_draw = boot_rep*draws + draw`；冻结设计文本无 replicate 维度，使用单一全局 draw 流使 200 个 replicate 相互独立，未改阈值/规模，已写入 score 的 `method`。

| 指标 | 数值 |
|---|---|
| `T_obs` | `3.625499126557942` |
| `count_ge_observed` | `71 / 200` |
| `p_value = (1 + 71) / 201` | `0.3582089552238806` |
| `q95`（linear） | `4.177654731113091` |
| 零分布 `T` 范围 / 均值 / std | `min=2.7339282630527526`、`max=4.715917799315870`、`mean=3.5331373268718216`、`std_ddof1=0.3542386219941423` |
| 高分位 | `q90=3.9806642994085872`、`q99=4.446874136523087` |
| `P2-MAXT` | **true**（`p_value > 0.05` 且 `T_obs <= q95`） |
| 验证 | `results/magi_hg/nrc_v1_p0m_bootstrap_validation.json`：`all_checks_pass=true`、`problems=[]` |

解释边界：

- `P2-MAXT=true` 只说明旧观测 `max|z|` 不能被本参数化联合零分布拒绝，即不能据此把它归因为非抽样误差；**不**反推旧逐项 `M-MC/M-GH/M-SLOW` 门控通过，也**不**重写旧 FAIL。
- 新零分布是独立参数化 bootstrap 联合分布，不是旧逐项门控的同义复算；不得将此结果解释为旧失败项被撤销。

---

## 3. UCLA034 E3 Laplace 等价性定位与隐式微分审计

### 3.1 小例 fixed-z / profile 与隐式项

四例 `E1_d1_T6_n2`、`E1_d2_T4_n2`、`E3_d1_T6_n2`、`E3_d2_T4_n2` 均 `gate_ok=true`、`mode.converged=true`：

| case | fixed-z max diff (`tol=1e-6`) | profile max diff (`tol=2e-5`) | `gz_inf` | implicit/fixed max ratio |
|---|---:|---:|---:|---:|
| `E1_d1_T6_n2` | `1.7878e-9` | `2.1842e-9` | `1.11e-16` | `3.004e-3` |
| `E1_d2_T4_n2` | `2.2991e-9` | `2.3417e-9` | `2.94e-11` | `4.517e-4` |
| `E3_d1_T6_n2` | `3.8754e-9` | `7.3846e-6` | `2.22e-16` | `7.145e-4` |
| `E3_d2_T4_n2` | `3.3665e-9` | `5.8606e-9` | `4.44e-16` | `3.970e-4` |

- fixed-z AD 包含直接项 `∂θH`；profile 用 `dz/dθ = H^{-1} ∂²_{θz}ℓ` 与 `g_impl = -0.5*(∂z logdet H)^T dz/dθ`；隐式项相对直接项非零，且与重解 FD 一致。
- gauge 白化不变量：`F_orig` / `F_white`、`logjoint`、`logdet` 的白化差均 `<=1e-8`；方向导数 AD 差 `<=1e-6`、FD 差 `<=1e-5`（E1/E3 两个 gauge case 均通过）。

### 3.2 UCLA034 E3 数值定位

| 量 | exact observed Hessian | Fisher-Hessian |
|---|---:|---:|
| `logdet` | `3400.824865279794` | `3501.2991305029273`（旧冻结记录 `3501.2992149826264`） |
| `F` at exact mode | `-9519.862737569376` | `-9570.099870180944` |
| `logjoint` | `-9436.782123369703` | 旧 `-9436.78212337032` |
| `logdet_exact - logdet_fisher` | — | `-100.47426522313344` |
| `F_exact - F_fisher` | — | `50.237132611568086` |

- 新 exact mode：`gz_inf=2.0182e-10`、`newton_iters=2`、`converged=true`。
- 旧冻结 Fisher Laplace 记录：`newton_converged=false`、`newton_iters=500`、`laplace_logjoint=-9436.78212337032`、`laplace_loglik=-9570.09991242141`。
- 只读旧 P0-N cell：`results/magi_hg/p0n_gauge_whitening_cells/UCLA034_E3_frozen_p0n_gauge_whitening_cell.json`（SHA `b2458e17e954c6a9a21455d5055c8e44caa0e3d73b47d1b2ffc6e2aff9719594`）。旧记录 `laplace_F_diff_abs=3.698292130138725e-05`、`laplace_F_diff_rel=3.864423740590802e-09`、阈值 `laplace=1e-6`；`laplace_F_orig=-9570.09991242141`、`laplace_F_whiten=-9570.09987543849`。旧 cell `equivalence` 仅含等价性字段与阈值，未包含 `boundary/floor` 字段（新诊断中记录为 null/absent）；旧 Fisher Laplace 500 次 Newton 未收敛，且使用 Fisher 近似而非 exact observed Hessian。
- 新 HVP 校验：`eps=1e-5`、`ok=true`、`rel_fro_diff=1.4358e-10`、`tol=1e-5`。

**结论**：旧 P0-N 的 `3.698e-5` Laplace F 差异定位为**数值模式与收敛精度问题**（旧 Fisher Newton 500 次未收敛 + Fisher 与 exact Hessian 选择差异），不足以作为观测概率律改变的证据；新 exact 白化不变性通过。旧 P0-N 结果保持只读，不据此改写旧判定。

---

## 4. `sim_d2:I3` 仅 reference-only 诊断

- 来源只读 cell：`results/magi_hg/p0i_laplace_direct_cells/sim_d2_p0i_laplace_direct_cell.json`（SHA `04b9c7f9b7f009a889335635e63631fd713c43e38823ad673ad4c5315ecdf7fb`）与 `results/magi_hg/p0o_gradient_mode_audit_cells/sim_d2_p0o_gradient_mode_audit_cell.json`（SHA `4d18524b67434e83e2109ca43b925f3abc8aa365d5f52caf7e227b33b903a67b`）。
- 形状：`T=240, k=2, n=8, model=E0`；位置 `I3`；`reference_only=true`、`is_strict_optimization_truth=false`、`gate_ok=true`。
- `strict_mode`：`converged=false`、`gz_inf=1.5692718235982284e-9`、`iters=200`、`delta_max=7.0753e-16`、`logdet_fisher_ref=1412.4486497216403`、`logjoint_ref=-4709.036685343015`、`w_ex_min=0.9446742691141267`、`w_ex_negative_count=0`。
- 边界：`boundary_ok=true`、`A_sigma_max=0.9933192956732865`、`v0_max_eig=4.3136736750919037e-7`、`v0_min_eig=3.6076065000908796e-8`、`q_min_eig=0.07973609755696194`、fixed-z 扰动触发 eps 数 5、profile 扰动触发 eps 数 4、扰动最小 v0 特征值 `-0.0009999638968848433`（参考诊断，不提升为优化真值）。
- `raw_chain_fd_compat` 仅作 reference 兼容性记录：`used_for_gate=false`，ok=true（`max_abs_err=6.56e-8`）。该诊断不用于优化、不提升 PASS。

---

## 5. Phase 2 九项门控（P2-ALL = true）

| 门控 | 结果 | 关键结果 |
|---|---|---|
| `P2-EMIT-REF` | true | 逐记录复核 Phase 1 emission 参考：Poisson 20 点、NB 36 点；new/old pmf/tail abs err 均 `<=1e-12`，scale_rel 均 `<=1e-9`，交叉核对通过 |
| `P2-QUAD-REF` | true | 复核 predictive mixture `old_o512/new_o512` 与 stationary moments d1/d2 `old_o512/new_o256`：预测 abs err `<=1e-6`（E1/E3 max `4.44e-16/2.50e-16`）；矩 abs err `<=1e-6`（d1）/`<=1e-5`（d2），实测 `<=1.11e-16` |
| `P2-DIRECTIONAL` | true | 四小例 fixed-z `<=1e-6`、profile `<=2e-5`、`gz_inf <= 1e-8`；gauge 两例 AD 差 `<=1e-6`、FD 差 `<=1e-5`；E1/E3 均有非零隐式项比（`3.004e-3`、`7.145e-4`） |
| `P2-WHITEN-LOCATE` | true | exact 白化差 `0.0`（abs/rel 均通过），旧 P0-N SHA 匹配、旧 `3.698292130138725e-05` 与 rel `3.864423740590802e-09` 原样记录；旧 Fisher `newton_converged=false`/`newton_iters=500`；HVP 通过；不声称概率律改变 |
| `P2-I3-REFONLY` | true | `reference_only=true`、`is_strict_optimization_truth=false`、`gate_ok=true`、`model=E0`、`shape={T:240,k:2,n:8}`；源 cell SHA 匹配；`boundary_ok=true`；`raw_chain_fd_compat_ok=true`（仅 reference，`used_for_gate=false`） |
| `P2-MAXT` | true | bootstrap 独立重算：`p=0.3582089552238806`、`q95=4.177654731113091`、`count=71`、`T_obs=3.625499126557942`，`p>0.05` 且 `T_obs<=q95`；旧 `M-MC/M-GH` 非全 false 事实已记录 |
| `P2-RELIABILITY` | true | E1/E3 各 `N=20000`/神经元、20 个等宽概率箱；独立 GH 参考 stationary mixture PMF；随机化 PIT；每箱频率与 0.05 之差 `<=0.05` 且 `abs(z) <= 5`。实测 per-neuron max `abs(freq - 0.05)`：E1 `0.00425`、E3 `0.00350`；max `abs(z)`：E1 `2.758`、E3 `2.271`；max PIT CDF diff：E1 `0.00736`、E3 `0.00513` |
| `P2-RESID-MOM` | true | E1/E3 各 2 神经元 × 5 个等概率 z 分位箱 × 每箱 20000 样本；标准化残差 `(Y-mu(z))/sqrt(v(z))`；每箱 `abs(mean_z) <= 5`、`abs(var_ratio - 1) <= 0.08`、`abs(var_z) <= 5`。E1 max `mean_z=1.897`、`var-1=0.0552`、`var_z=2.877`；E3 max `mean_z=1.600`、`var-1=0.0359`、`var_z=1.760`；未把条件方差与总经验方差直接比较 |

诊断（不门控）：

- Laplace 预测 vs 网格参考的差异作为诊断记录，不要求 Laplace 胜出。E1 grid mean NLL `1.6739464046470853`、Laplace `1.6738515470407191`（差 `-9.49e-5`），max predictive CDF diff `1.40e-4`；E3 grid `2.654843274294963`、Laplace `2.6550163395752056`（差 `1.73e-4`），max predictive CDF diff `8.81e-5`；reliability calibration diff Laplace vs grid：E1 `2.50e-4`、E3 `1.00e-4`。
- 诊断的 grid-on-grid / Laplace-on-grid reliability 均保持小偏差（E1 PIT max diff `0.00535/0.00537`，E3 `0.00743/0.00744`），仅作为 Laplace 近似精度诊断。

---

## 6. Phase 3 门控状态

- `P1-ALL=true`、`P2-ALL=true` ⇒ `phase3_entry_allowed=true`、`phase3.entry_allowed=true`。
- **本轮 Phase 3 仅保留门控逻辑，不执行**：`phase3.executed=false`、`phase3.real_panel_joint_fit_authorized=false`、`phase3.real_panel_joint_fit_executed=false`；没有执行 NB variance-budget 联合估计、H2 再验证、shared-state/independent-drift 可辨识性分析或真实 6 鼠联合漂移拟合。
- 结果 JSON 顶层固定合规字段：`scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`。

---

## 7. 限制与解释边界

1. **旧 FAIL 只读**：旧逐项 `M-GH/M-MC/M-SLOW`、旧 verdict FAIL、旧协议/结果/报告全部保留；新结果不构成旧 FAIL 的改写或撤销。
2. **`P2-MAXT=true` 的边界**：只表示不能拒绝本参数化 bootstrap 联合零分布；不等于旧逐项门控通过，也不等于真实数据模型已正确校准；联合零分布假设与旧逐项阈值不同，需分开解读。
3. **同一 6 鼠 caveat**：全部新旧主分析均基于同一 6 只小鼠的不同端点/维度，不是独立动物队列复制；任何“泛化/复制”结论均不成立。
4. **`sim_d2:I3`**：仅 reference-only 诊断，`strict_mode.converged=false`，不是严格优化真值，不用于优化或提升 PASS。
5. **合成校准**：`P2-RESID-MOM`、`P2-RELIABILITY`、`P2-PROB-SCORE` 使用合成/held-out 短序列（固定种子），不是真实 6 鼠联合拟合，也未授权真实面板联合拟合。
6. **Laplace 诊断**：Laplace vs grid 预测差异仅为诊断，不要求 Laplace 胜出；UCLA034 E3 的旧 F 差定位为数值模式/收敛精度问题，不构成概率律改变证据。
7. **设计文档笔误**：§3 “十一项”为冻结文档笔误，实际按协议执行 9 项 Phase 2 门控；未修改冻结文档。
8. **GH 库问题**：`numpy.polynomial.hermite.hermgauss(512)` 的 NaN 权重问题通过 Golub-Welsch 概率论 Hermite 实现规避，属于数值实现修复记录，不影响冻结阈值。

---

## 8. 新文件与结果 SHA-256

### 8.1 结果 JSON

| 文件 | SHA-256 |
|---|---|
| `results/magi_hg/nrc_v1_protocol.json` | `dfc42c73c5d08998927f65391340aa887031cf7c8c8a6081b12ac85df9180ce8` |
| `results/magi_hg/nrc_v1_laplace_ref_score.json` | `2173dd6247cccbe7019f8985c907646ec7d5a9532cdef2ede1d80cda4281ddd2` |
| `results/magi_hg/nrc_v1_laplace_ref_validation.json` | `09bb50c0efe5c72b05a9169e59ae2679923b650ab8cbbdc8f87066e2c98f398e` |
| `results/magi_hg/nrc_v1_phase1_score.json` | `75c8289b4b4a93d688d8466cae152c91ec66470669538da57ec9ce9c0224edea` |
| `results/magi_hg/nrc_v1_phase1_validation.json` | `6721f63d032dd453a91915e197cf4e63cc4ff7bd071ff35554544129fe242489` |
| `results/magi_hg/nrc_v1_p0m_bootstrap_score.json` | `2cf64b6e6adc6bad432985f9483d4f18bf9ad81419ce59933d33a55b6ef8e6ec` |
| `results/magi_hg/nrc_v1_p0m_bootstrap_validation.json` | `9dff06e057531f3f0e2f6a62229c87aedec22bb6e64a4250e6c07ae3d895b24c` |
| `results/magi_hg/nrc_v1_gates_score.json` | `42095c44eaa52a5ac7862c0296b2a88a2d37e8dba0fd562fce9b90abf41f59fa` |
| `results/magi_hg/nrc_v1_gates_validation.json` | `0586eb8df4d9381e50ba5247ffffdec6433ab295f1bcda075b494b6fdaa5337e` |

### 8.2 代码与文档

| 文件 | SHA-256 |
|---|---|
| `experiments/magi_hg_round/nrc_v1_common.py` | `d4b47930c6ed5801ac7d121bf5c9d18897cdf9586fd69d7eac1f586e433df4af` |
| `experiments/magi_hg_round/nrc_v1_laplace_ref.py` | `d72d118b8c9d460e8e852f6d06abed35618916dee968d7f86af52db401aa3e74` |
| `experiments/magi_hg_round/nrc_v1_phase1.py` | `0a908babefa79de9c2da62bc7b690c65548b69ed1523ae6acec23a0403e7cc5f` |
| `experiments/magi_hg_round/nrc_v1_p0m_bootstrap.py` | `9bb382bef3b8a20276d7ea9c60f30da52b75db8604a1c8b635975db2fcf45761` |
| `experiments/magi_hg_round/nrc_v1_gates.py` | `7be63a20c4abfe57b41d5894a2aea3df2e1d82c62106c6ab4908c13fa6fd7190` |
| `scripts/magi_hg_nrc_v1_freeze_protocol.py` | `d5caa04a05491e48fb51507e2564a4d485b6abe87cf5dca23fafe2e1f622ee49` |
| `docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md` | `026aa8fd5e0fbbea16b639bed9600680b2b12f13a8eb1c866f8c60155e702760` |

结果验证摘要：

- Laplace：`nrc_v1_laplace_ref_validation.json` `all_checks_pass=true, problems=[]`。
- Phase 1：`nrc_v1_phase1_validation.json` `all_checks_pass=true, problems=[]`。
- Bootstrap：`nrc_v1_p0m_bootstrap_validation.json` `all_checks_pass=true, problems=[]`。
- Phase 2 / gates：`nrc_v1_gates_validation.json` `all_checks_pass=true, problems=[]`；`nrc_v1_gates_score.json` `all_finite=true`。
