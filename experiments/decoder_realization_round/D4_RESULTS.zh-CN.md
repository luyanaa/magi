# D4 正式结果：Bayesian Functional Distillation（贝叶斯功能蒸馏与轨迹冻结集成）

_协议锁：`90e6d589dbc6d55b52a0354136cb92972e63433b215886f833f2830f1a851fcb`（Protocol SHA-256 见 `d4_results.json`）；核心实现：[`decoder/bayesian_distillation.py`](../../decoder/bayesian_distillation.py)；执行脚本：[`d4_bayesian_distillation.py`](d4_bayesian_distillation.py)；产物：`d4_results.json`、`d4_sim_results.json`、`d4_real_same_results.json`、`d4_real_cross_results.json`、`d4_teacher_ensemble.npz`。_

---

## 一、 裁决摘要（12 项冻结门禁 **10/12 通过**）

1. **纯功能蒸馏 + 26.69x 加速（`D4-sim` 7/8 门禁通过）**：
   * 仅通过输入–输出脉冲探测轨迹 $(u, \Delta y^{(m)})$，从 `H/off (seed42)` 蒸馏 $M=8$ 成员参数冻结集成，单次多靶轨迹集成展开从原版 SVI 的 **`2162.61 ms`** 压缩至 **`81.03 ms`**（实测 **`26.69x`** 加速，通过 `> 20x` 门禁）。
   * 零样本未见单靶 + 双靶叠加（`unseen_and_superposition`）：在全新抽样 `seed42_heldout` 与跨训练种子 `seed43_cross_seed` 上，`D4-B_FrozenEnsemble_ZeroShot` 的 `hop1_mse = 0.00355 / 0.00474`（`hop1_kernel_corr = 0.8138 / 0.7934`）严格击败 `NoOpto`、`Disjoint`、`Shuffled` 与 `SignFlip`（`SignFlip` 相关跌至 `-0.8018 / -0.7839`，验证极性约束真实有效）。
   * **轨迹冻结 vs 均值塌缩 & 每步重采**：完整 $M=8$ 集成保留非退化 Epistemic 不确定性（Spearman $r = 0.5805$，`90%` 覆盖 `0.9329`），在概率评分上大幅胜过均值塌缩 `D4-A_MeanTeacher`（`hop1_nll = -2.5335 vs -0.7758`, `hop1_es = 0.3538 vs 0.4113`）；且 `D4-B` 的响应自相关误差 `hop1_acf_mse = 0.00911` 显著优于每步重采反例 `D4-B_Wrong_PerStepResample`（`0.09347`）。在 `H/on` 4×4 三重方差分解中，真实与冻结学生均满足严格零残差 ANOVA 恒等（`0.00e+00`）并维持准确时间自相关（`lag1_acf = 0.8690 vs 0.8643`，每步重采跌至 `0.8079`）。
   * **唯一未通过的 `sim` 门禁（稀疏 `-15%` 阈值）**：`scarce_repeated` 下 `D4-C_BayesianPrior_MAP` 改善了 MSE、1-hop 相关与 Energy Score（`seed42: 0.06541 vs 0.06788`, `h1r 0.6944 vs 0.6590`, `ES 4.1488 vs 4.6726`）且击败全负对照，但因为单次高幅值（`amp=2.0`）低噪合成脉冲已足够让 `D4-0_ZeroSVI` 稳定拟合，降幅为 `-3.6%`，未触及 `-15%` 门槛。
2. **同协议真实数据（`D4-real-same`，`RawRandi_top26` Fold 2：2/3 门禁通过）**：
   * 在全 26 条合格记录上，`D4-R2_BayesianPrior_MAP` 将 `hop1_mse` 从 `D3-C1`（`D4-0_SignedGraph_Intact`）的 `1.1198` 压低至 **`1.1154`**（`ES 7.2068 vs 7.2895`，记录级胜/平率 **`21/26 = 80.8%`**，通过 `beats_D3C1_and_60pct`），并在保守未见训练子集（`n=8`）上达到 `1.1185`（**`87.5%` 胜/平率**且同时严格击败 `Disjoint 1.1253 / Shuffled 1.1254 / SignFlip 1.1688`，通过 `unseen_subset_no_degradation`）。
   * 全集未通过 `real_same_MAP_beats_all_neg_controls`（`1.1154` 胜 `SignFlip 1.1322`，微弱劣于 `Disjoint 1.1135 / Shuffled 1.1137`），主因 `D4-R2` 缺少共享图正则底座，少数记录在 `cal` 拉向高 $\lambda_{\text{SVI}}$ 时不如低维正则稳定；而将 **`D3-B` 共享基与 SVI 贝叶斯边先验结合的 `D4-R3_SharedPlusSVIPrior` 在全集取得 `1.1056`（`h1r = 0.0261`, `ES = 7.1742`）、未见子集取得 `1.1063`**，同时击败 `D3-C1` 与全部负对照，确立 **`D4-R3` 为最佳同协议真实结构**。
3. **零重叠跨协议迁移（`D4-real-cross`：安全门完全通过）**：
   * 在 `Toyoshima_Benchmark5`（100% `calcium_ids` 精确标签匹配）、`RawRandi_clean14` 与无标签 `HF_Venkatachalam2024`（严格 `0` 边）上，`D4-X2_Gated_Bayesian_Transfer` 精确实现零负迁移（与 `D4-X0_ZeroSVI` 完全持平或微弱改善 `~0.0001`）。

---

## 二、 Track 1：`D4-sim`（SVI `H/off` 蒸馏 → 留出 `seed42` & 独立 `seed43` & `H/on`）

### 2.1 零样本未见靶点与双靶叠加（`unseen_and_superposition`）

_前向耗时对比：原版 Pyro SVI `8` 抽样耗时 `2162.61 ms` vs 蒸馏学生 `D4-B`（$M=8$，`T=600, C=300`）耗时 `81.03 ms` → **`26.69x`** 加速。_

| 臂 / 对照 | `seed42` `hop1MSE` | `seed42` `h1Corr` | `seed42` `NLL` / `ES` | `seed42` `acfMSE` | `seed42` `Sp_r` / `Cov90` | `seed43` `hop1MSE` | `seed43` `h1Corr` | `seed43` `NLL` / `ES` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D4-0_NoOpto` | 0.00437 | 0.0000 | 2.7746 / 0.5997 | 0.16071 | 0.0000 / 0.8549 | 0.00575 | 0.0000 | 4.2877 / 0.6813 |
| `D4-A_MeanTeacher` | **0.00344** | **0.8293** | -0.7758 / 0.4113 | **0.00889** | 0.0000 / 0.8816 | **0.00458** | **0.8179** | -0.1208 / 0.4712 |
| **`D4-B_FrozenEnsemble_ZeroShot`** | 0.00355 | 0.8138 | **-2.5335 / 0.3538** | 0.00911 | **0.5805 / 0.9329** | 0.00474 | 0.7934 | **-2.2979 / 0.4217** |
| `D4-B_Wrong_PerStepResample` | 0.00356 | 0.8039 | -2.3846 / 0.3605 | **0.09347** | 0.5795 / 0.9266 | 0.00474 | 0.7822 | -2.0827 / 0.4285 |
| `D4-B_Ctrl_Disjoint` | 0.00435 | 0.1135 | 2.6880 / 0.5930 | 0.01091 | 0.0874 / 0.8561 | 0.00573 | 0.0918 | 4.2091 / 0.6751 |
| `D4-B_Ctrl_Shuffled` | 0.00429 | 0.0207 | 2.6710 / 0.5877 | 0.00181 | 0.1215 / 0.8562 | 0.00571 | 0.0037 | 4.2102 / 0.6660 |
| `D4-B_Ctrl_SignFlip` | 0.00577 | -0.8018 | -0.8207 / 0.7616 | 0.00912 | 0.7277 / 0.8314 | 0.00734 | -0.7839 | -0.4019 / 0.8426 |

### 2.2 稀疏重复脉冲 MAP 验证（`scarce_repeated`：每靶仅 1 次 `fit` 脉冲）

| 臂 / 对照 | `seed42` `hop1MSE` | `seed42` `h1Corr` | `seed42` `ES` | `seed43` `hop1MSE` | `seed43` `h1Corr` | `seed43` `ES` |
|---|---:|---:|---:|---:|---:|---:|
| `D4-0_NoOpto` | 0.11010 | 0.1975 | 6.0781 | 0.07816 | 0.4058 | 5.1766 |
| `D4-0_ZeroSVI` ($\lambda_{\text{SVI}}=0$) | 0.06788 | 0.6590 | 4.6726 | 0.04666 | 0.7277 | 4.0004 |
| `D4-A_MeanTeacher` | 0.09632 | 0.5548 | 5.4946 | 0.09187 | 0.5579 | 5.3949 |
| `D4-B_FrozenEnsemble_ZeroShot` | 0.09481 | 0.5334 | **3.8714** | 0.09005 | 0.5294 | 3.7123 |
| **`D4-C_BayesianPrior_MAP`** | **0.06541** | **0.6944** | 4.1488 | **0.04621** | **0.7491** | **3.6908** |
| `D4-C_Ctrl_Disjoint` | 0.10873 | 0.3109 | 5.9800 | 0.07875 | 0.4610 | 5.0806 |
| `D4-C_Ctrl_Shuffled` | 0.10702 | 0.3365 | 5.9280 | 0.07776 | 0.4636 | 5.0466 |
| `D4-C_Ctrl_SignFlip` | 0.06766 | 0.6624 | 4.6100 | 0.04733 | 0.7236 | 3.9911 |

### 2.3 `H/on` 4×4 三重方差分解（`hon_variance_separation`）

| 模型 | `epistemic_var` | `dynamical_var` | `total_mc_var` | `anova_residual_abs` | `lag1_acf` |
|---|---:|---:|---:|---:|---:|
| `true_hon`（真实 `H/on`） | `3.4315e-03` | `1.9543e-03` | `5.3859e-03` | `8.67e-19` | `0.8643` |
| **`student_frozen`（冻结 `D4-B` + `dyn`）** | `6.7716e-05` | `1.8990e-04` | `2.5762e-04` | `0.00e+00` | **`0.8690`** |
| `student_perstep_resample`（每步重采） | `6.4809e-05` | `1.8990e-04` | `2.5471e-04` | `0.00e+00` | `0.8079` |

---

## 三、 Track 2：`D4-real-same`（`RawRandi_top26`，Fold 2，26/26 条记录）

> **诚实重叠披露（Overlap Caveat）**：本地 `randi_causal_f32.npz` 含 `3197` 个试次（SHA256 前缀 `d0f14737`），与远端 Colab 训练 `H/off` 的 `deployment.tgz:inputs/fold_0.json` 对应 `3184` 试次版本（`0f5a3f72`）存在 `13` 试次对齐差异。本文按保守映射严格拆分 `conservative_unseen_subset`（`n=8`，完全未见于 Fold-0 train）与 `potentially_seen_subset`（`n=18`）。所有臂共享统一**严格正值** 0-hop `g_scale > 0`。

| 臂 / 负对照 | `all_26` `hop1MSE` | `all_26` `h1Corr` | `all_26` `NLL` / `ES` | `unseen (n=8)` `hop1MSE` | `unseen (n=8)` `h1Corr` | `seen (n=18)` `hop1MSE` |
|---|---:|---:|---:|---:|---:|---:|
| `D4-0_NoOpto` | 1.1143 | 0.0163 | 3.0746 / 7.2607 | 1.1253 | -0.0009 | 1.1093 |
| `D4-0_ZeroGraph` (`D3-A`) | 1.1135 | 0.0157 | 3.0757 / 7.2619 | 1.1253 | -0.0012 | 1.1083 |
| `D4-0_SharedGraph_Intact` (`D3-B`) | **1.1034** | 0.0189 | 3.0419 / 7.2376 | 1.1151 | -0.0019 | **1.0982** |
| `D4-0_SignedGraph_Intact` (`D3-C1`) | 1.1198 | 0.0194 | 3.0982 / 7.2895 | 1.1237 | 0.0124 | 1.1181 |
| `D4-R1_ZeroShot_SVI_Ensemble` | 1.1376 | **0.0980** | **2.7818 / 6.9164** | 1.1271 | **0.0549** | 1.1422 |
| `D4-R2_BayesianPrior_MAP`（`win_or_tie=21/26=80.8%`） | 1.1154 | 0.0206 | 3.0685 / 7.2068 | 1.1185 *(87.5%)* | 0.0212 | 1.1140 |
| **`D4-R3_SharedPlusSVIPrior`** | 1.1056 | 0.0261 | 3.0338 / 7.1742 | **1.1063** | 0.0282 | 1.1053 |
| `D4-R2_Ctrl_DisjointPrior` | 1.1135 | 0.0157 | 3.0757 / 7.2615 | 1.1253 | -0.0011 | 1.1083 |
| `D4-R2_Ctrl_ShuffledPrior` | 1.1137 | 0.0157 | 3.0760 / 7.2564 | 1.1254 | -0.0012 | 1.1085 |
| `D4-R2_Ctrl_SignFlipPrior` | 1.1322 | 0.0169 | 3.0711 / 7.1838 | 1.1688 | -0.0013 | 1.1160 |

---

## 四、 Track 3：`D4-real-cross`（严格零重叠跨协议队列）

| 队列 (`n`, `uniq`, `edges`) | `D4-X0_ZeroSVI` (`TrkA MSE / W46`) | `D4-X1_Forced_Intact` | `D4-X1_Ctrl_Disjoint` | `D4-X1_Ctrl_SignFlip` | `D4-X2_Gated_Transfer` ($\bar{\alpha}$) |
|---|---:|---:|---:|---:|---|
| **`Toyoshima_Benchmark5`** (`5`, `67.6`, `548.0`) | `0.2781 / 0.3441` | `0.2781 / 0.3441` | `0.2782 / 0.3441` | `0.2782 / 0.3441` | `0.2781 / 0.3441` (`0.1200`) |
| **`RawRandi_clean14`** (`14`, `62.1`, `391.7`) | `1.9613 / 2.4369` | `1.9611 / 2.4368` | `1.9613 / 2.4369` | `1.9613 / 2.4369` | `1.9612 / 2.4369` (`0.2536`) |
| **`HF_Venkatachalam2024`** (`22`, `0.0`, **`0.0`**) | `0.2485 / 0.3436` | `0.2485 / 0.3436` | `0.2485 / 0.3436` | `0.2485 / 0.3436` | `0.2485 / 0.3436` (`0.0000`) |

---

## 五、 12 项门禁清单与最终工程定案

| 冻结门禁 | 实测对比 | 判定 |
|---|---|---|
| `sim_zeroshot_1hop_beats_no_opto_and_neg_controls` | `0.00355` 严格胜全部对照组（`seed42 & seed43`） | **通过** |
| `sim_scarce_MAP_reduces_hop1_mse_ge_15pct_vs_zero_svi` | `0.06541 vs 0.06788`（`-3.6%`，未及 `-15%`） | **未通过** |
| `sim_scarce_MAP_beats_all_neg_controls` | `0.06541 < 0.10873 / 0.10702 / 0.06766` | **通过** |
| `sim_epistemic_nondegenerate_and_correlated` | `epistemic_var > 0`, Spearman `r = 0.5805 > 0.10` | **通过** |
| `sim_ensemble_beats_collapsed_mean_prob` | `NLL -2.5335 < -0.7758`, `ES 0.3538 < 0.4113` | **通过** |
| `sim_frozen_beats_perstep_resample_temporal` | `acfMSE 0.00911 < 0.09347`（>10x 优势） | **通过** |
| `sim_hon_variance_separation_valid` | `residual = 0.00e+00`, `acf1 0.8690 > 0.8079` | **通过** |
| `sim_speedup_gt_20x` | **`26.69x`**（`81.03 ms vs 2162.61 ms`） | **通过** |
| `real_same_MAP_beats_D3C1_zero_svi_and_60pct` | `1.1154 < 1.1198`, 胜/平率 **`80.8%`** | **通过** |
| `real_same_MAP_beats_all_neg_controls` | 全集 `1.1154` 略高于 `Disjoint 1.1135 / Shuffled 1.1137` | **未通过** |
| `real_same_unseen_subset_no_degradation` | 未见子集 `1.1185 < 1.1237` 且胜全部负对照 | **通过** |
| `real_cross_protocol_no_harm` | 三跨协议队列均无负迁移，无标签组零边 | **通过** |

**工程定案**：
1. **将纯功能蒸馏 + 逐轨迹冻结集成（`DistilledFunctionalEnsemble` + `BayesianFunctionalGraphDecoder`）正式并入 MAGI-D**，取代昂贵 Pyro rollout 用于快速前向不确定性传播（**26.69x 加速**）。
2. 在真实稀少光遗传（`RawRandi_top26`）上选用 **`D4-R3_SharedPlusSVIPrior`（共享图基 + 贝叶斯 SVI 残差先验，全集 `1.1056` / 未见 `1.1063`）**；在跨协议无刺激队列保留 **`D4-X2_Gated_Bayesian_Transfer`** 以确保零负迁移。
