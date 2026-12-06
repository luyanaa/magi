# Consolidation Round — Batch 2 正式报告（`D5.3 IntegratedMAGIDGenerator`）

_针对“Macro、Meso 与 Observation 三层组合为同一六方程生成系统后是否会相互破坏或重复计数方差”的核心质疑（问题 C），本报告汇总 [`d5_3_integrated_magi_d.py`](d5_3_integrated_magi_d.py) 在统一起点对齐口径（`v2` `d5_path_scoring.py:sampled_origin_scores`）下的完整实证与 10 项门禁裁决。_

* **协议锁（`magi_d.consolidation_d5_3.v1`）**：`d5_3_results.json`（SHA-256：`63163dae333e60ab20ace32d78fc2b40f7dfcabe5fa5b68c0661f6f6da0413ec`）；自发轨使用修复后 `magi_d.consolidation_d5_3_spont.v2`。
* **实现模块**：[`decoder/integrated_magi_d.py`](../../decoder/integrated_magi_d.py)（`IntegratedMAGIDGenerator`）；默认组合 `D5-B` 慢快随机骨干与自适应正交锚、`D3-B SharedGraph` 确定性 1-hop 算子、可选 `D4` Epistemic 成员抽样，以及基于统一残差预算分配的低秩有色残差与观测白噪声。

---

## 一、 10 项门禁总览（`8/10` 通过）

| 门禁名称 | 状态 | 实测结果与判据 |
|---|---|---|
| `spont_zero_u_exact_invariance` | **PASS** | $u=0$ 时与纯自发展开逐元素完全一致（`max_abs_diff = 0.0`） |
| `spont_subspace_orthogonality` | **PASS** | `ALL_41` `macro_orthogonality_leak = 5.10e-31 < 1e-10` |
| `spont_cross_term_bounded` | **PASS** | `ALL_41` `mc_cross_term_frac = 0.00853 < 0.15`（时间交叉项 `0.01057`） |
| `spont_venkat_std_ratio_fixed` | **FAIL** | `Venkatachalam` `Integrated StdR = 1.666`（`Legacy_D5B = 1.642`），未压回 `<= 1.35` |
| `spont_rawrandi_joint9d_cov90_improved` | **FAIL** | `RawRandi J9D90` 由 `0.339` 显著升至 `0.527`，但 `ALL_41 J9D90 = 0.643 < 0.70` |
| `spont_es_no_degradation` | **PASS** | `ALL_41` 相对 `Legacy_D5B` `ES_norm = 0.8350 vs 0.8309`（`+0.49% <= +3%`） |
| `spont_freerun_180s_all_finite` | **PASS** | `41/41` 全轨迹有限，`ALL_41` 中位 `StdR = 0.881`、`VDR = 0.934` |
| `evoked_real_shared_improves_direct_and_1hop` | **PASS** | `RawRandi_top26` 上 `direct_mse 4.1375 -> 3.7848`、`hop1_mse 1.3139 -> 1.2996` |
| `evoked_real_180s_pulsed_freerun_all_finite` | **PASS** | `26/26` 带真实光遗传脉冲 180s 自由运行全有限（中位 `StdR=0.845`, `VDR=0.933`） |
| `evoked_hon_unified_beats_noopto_and_recovers_variance` | **PASS** | `H/on` `hop1_mse 0.01080 -> 0.01055`、`d/o = 19.539`、`totR = 0.670`、`cov90 = 0.747` |

> **关键判决衔接**：`Integrated` 在三层结构兼容性、$u=0$ 零侵入、真实带脉冲 180s 长程稳定性与 `H/on` 诱发恢复上全部过关；未通过的两项均集中在自发轨 9D 校准与通道幅值校准的张力上，直接交由 Batch 3 [`D5.4`](D5_4_RESULTS.zh-CN.md) 做独立外部三折复现，并最终裁决**继续保留 `D5-B` 为默认模型、`Integrated` 保留为候选模型**。

---

## 二、 自发活动兼容性与方差预算拆解（`41/41` 记录 + 组件消融）

### 2.1 `ALL_41`（`W_46` 起点对齐，`M=64`）与四噪声分量消融

| 模型 / 消融臂 | `W46 R2` | `W46 ES` | `W46 VS05` | `W46 ACF` | `W46 Corr` | `W46 Lag1` | `W46 StdR` | `W46 Cov90` | `W46 J9D90` | `180s StdR(med)` / `VDR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Legacy_D5B` | +0.2613 | **0.8309** | **0.1954** | **0.0931** | **0.2921** | 1.3774 | 1.307 | **0.743** | 0.512 | 0.914 / 0.934 |
| **`Integrated_MAGI_D`** | +0.2617 | 0.8350 | 0.1976 | 0.1004 | 0.3030 | 1.2414 | 1.293 | 0.736 | 0.643 | 0.881 / 0.934 |
| `Ablate_no_xi` *(关宏观噪声)* | +0.2627 | 0.8583 | 0.2039 | 0.0972 | 0.2862 | 1.2302 | 1.090 | 0.606 | **0.006** | — |
| `Ablate_no_zeta` *(关正交锚噪声)* | **+0.2656** | 0.8629 | 0.2063 | 0.1013 | 0.3074 | 1.2349 | 1.176 | 0.647 | **0.652** | — |
| `Ablate_no_e` *(关有色残差)* | +0.2625 | 0.8587 | 0.2057 | 0.1359 | 0.3948 | 0.7515 | 0.964 | 0.668 | 0.607 | — |
| `Ablate_no_nu` *(关白噪声)* | +0.2619 | 0.8361 | 0.1979 | 0.1006 | 0.3106 | 1.2414 | 1.270 | 0.733 | 0.646 | — |

### 2.2 分队列结果、校准参数与根因定位

| 队列 (`n`) | 臂 | `ES_norm` | `StdR` | `Cov90` | `J9D90` | 校准参数中位数 (`macro_cov / anchor_b / res_b`) | `180s StdR(med)` / `VDR` |
|---|---|---:|---:|---:|---:|---|---|
| `Toyoshima_Benchmark5` (`5`) | `Legacy` → `Integrated` | `0.6370 → 0.6371` | `1.099 → 1.088` | `0.816 → 0.832` | `0.750 → 0.875` | `2.25 / 0.75 / 0.75` | `1.121/0.973` → `1.127/1.005` |
| `HF_Venkatachalam2024` (`22`) | `Legacy` → `Integrated` | `0.6643 → 0.6714` | `1.642 → 1.666` | `0.728 → 0.717` | `0.568 → 0.665` | `2.25 / 1.00 / 0.875` | `1.009/0.897` → `1.079/0.920` |
| `RawRandi_clean14` (`14`) | `Legacy` → `Integrated` | `1.1621 → 1.1629` | `0.855 → 0.780` | `0.741 → 0.733` | `0.339 → 0.527` | `2.25 / 1.00 / 0.75` | `0.824/0.938` → `0.814/0.957` |

* **方差正交隔离成立**：`ALL_41` 四项方差之和 `mc_sum_component_vars = 1.7408`（`r: 0.2416`, `o⊥: 1.3716`, `e: 0.1204`, `nu: 0.0072`）接近总 MC 方差 `mc_var_y_total = 1.7956`，交叉项占比仅 `0.00853`，正交泄漏 `5.10e-31`。且 `no_xi` 使 `J9D90` 跌至 `0.006`、`no_e` 使 `ACF_MSE/Corr_MSE` 显著恶化（`0.1004→0.1359`, `0.3030→0.3948`），验证四路随机分量职责不可替代。
* **`Venkatachalam StdRatio` 过宽的精确根因**：并非正交泄漏，而是 `cal` 阶段为单独推高 `Joint9D_Cov90`，使 `macro_cov_scale` 在全部三个队列的中位数均顶到了搜索网格上限 **`2.25`**（而 `anchor_budget_scale` 在 `Venkatachalam` 上保持 `1.0`、`res_budget_scale = 0.875`）。在 `PCA3` 方差占比高达 `57%` 的 `Venkatachalam` 上，放大 3D 宏观创新方差 `2.25×` 直接拉高全通道 `StdRatio`。

---

## 三、 真实光遗传诱发兼容与 180s 脉冲自由运行（`RawRandi_top26` Fold 2，`n=26`）

| 臂 | `direct_mse` | `hop1_mse` | `offtarget_mse` | `hop1_kernel_corr` | `target_over_off` | `hop1_nll` | `hop1_es` | `epistemic_90_cov` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Integrated_NoOpto` | 4.1375 | 1.3139 | 2.2216 | 0.3321 | 0.999 | 1.6183 | 5.1594 | 0.9041 |
| `D3B_DetRef` *(无状态随机骨干)* | **3.1326** | **1.1034** | 2.8403 | 0.0189 | 2.457 | 3.0419 | 7.2376 | 0.6850 |
| **`Integrated_SharedGraph`** | 3.7848 | 1.2996 | **2.2211** | **0.3337** | **2.867** | **1.6044** | **5.1306** | 0.9053 |
| `Integrated_SharedPlusD4Epi` | 3.7846 | 1.2991 | **2.2210** | 0.3234 | 2.858 | 1.6046 | 5.1400 | **0.9063** |

* **重要结构发现**：引入自发自主状态机后，全联合模型在真实稀疏单脉冲下的概率评分（`hop1_nll: 1.6044 vs 3.0419`、`hop1_es: 5.1306 vs 7.2376`、`hop1_kernel_corr: 0.3337 vs 0.0189`、`target_over_off: 2.867 vs 2.457`）均优于纯确定性 `D3-B`，且带真实脉冲的 **180s 自主自由运行 `26/26` 全部有限**（中位 `StdRatio = 0.845`，中位 `VDR = 0.933`，平均超限率 `-0.0069`），证明自主动力学与局部因果刺激算子可在同一框架下无冲突协同。

---

## 四、 合成 `H/on` 统一诱导 + 自发闭环兼容性

| 评估对象 / 支撑 | 臂 | `direct_mse` | `hop1_mse` | `direct_corr` / `hop1_corr` | `target_over_off` | `hop1_nll` / `es` | `epistemic_90_cov` |
|---|---|---:|---:|---|---:|---:|---:|
| 脉冲窗口（`n=4` 测试脉冲） | `Integrated_NoOpto` | 0.0835 | 0.01080 | `0.2009 / 0.0243` | 0.218 | `-2.3183 / 0.3624` | 0.9615 |
| 脉冲窗口（`n=4` 测试脉冲） | **`Integrated_H_on_Unified`** | **0.0487** | **0.01055** | **`0.5499 / 0.2811`** | **19.539** | **`-2.3674 / 0.3550`** | **0.9693** |

* **`active_1hop` 嵌套三层方差校验**：`epistemic_var_ratio = 0.2850`（`0.000861 / 0.003019`），`dynamical_var_ratio = 1.1425`（`0.002811 / 0.002461`），`total_mc_var_ratio = 0.6701`（`0.003672 / 0.005480`），`nll = 0.3680`，`cov90 = 0.7469`，ANOVA 分解残差 `4.34e-19`。

---

## 五、 小结与向 Batch 3 交接

Batch 2（`D5.3`）以 `8/10` 门禁证实 `IntegratedMAGIDGenerator` 实现了严格的零输入不变性、正交方差无漏算隔离及自发/诱发双模态 180s 长程兼容；同时精准定位了 `macro_cov_scale` 上限（`2.25`）导致通道 `StdRatio` 过宽的校准矛盾，从而在冻结协议的 Batch 3 [`D5.4`](D5_4_RESULTS.zh-CN.md) 中通过三折三种子外部复现做出审慎仲裁（保留 `D5-B` 默认、`Integrated` 保留候选）。
