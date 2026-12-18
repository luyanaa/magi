# MAGI-HG M8 RW-PLDS Real 审计：U1 分母、分支重排、U3/U5 细节与同观测集 k=4 对照

状态：只读审计（K4-SAME 对照为审计新增后验对照，**未预注册**）；`scored=false`，`promotion="none"`。本审计不修改冻结协议、归档 score、140 个 cell JSON/NPZ 或 U1–U8 的原始门控记录。所有“7 动物”结论均为**同一批 7 只动物的不同端点**，不是独立队列复现。

## 0. 产物与来源

| 项目 | 路径 | SHA-256 |
|---|---|---|
| 协议 | `results/magi_hg/m8_rwplds_real_protocol.json` | `3f40130e7fdc910415a2407b7246b986d4a45601edaeb7acec0e1ca3199d59b7` |
| 归档 score | `results/magi_hg/m8_rwplds_real_score.json` | `1b42df2c7242d0a2e7cc46332e384405790e5e65524d77e2bf5414f4bbb624f4` |
| 归档 cells | `results/magi_hg/m8_rwplds_real_cells/*.json`（140 cells） | 协议核验 0 失配 |
| 审计结果 | `results/magi_hg/p0_rwplds_audit_v1.json` | `4bab1a7b9a896ecb128b9d50011a406408fcf60902c70c44f005e7cb4c9ad239` |
| 审计脚本 | `scripts/magi_hg_p0_rwplds_audit.py` | `faf58558a6d78daa9c183c22ed1b7baa4e9b645d6d648ec0d37edab945cb22c4` |

审计核验：`protocol_sha_verified=true`、`n_cells_expected=140`、`n_cells_loaded=140`、`proto_cell_sha_mismatches=0`、`anomalies=[]`。归档判决为 `overall_verdict="not_usable"`、`n_pass_verdict_gates=3`。审计结论：**在四种 U1 分母变体下判决均为 `not_usable`**。

## 1. U1 分母分解

协议 U1-FIT 字面判据：main 42 cells（7 动物 × 2 臂 × 3 seeds = 42；每臂 21）finite fraction = 1.0 且 converged fraction ≥ 0.90。主臂为 F-CAP。

| 口径 | 收敛 / 总数 | 比例 | 结果 |
|---|---:|---:|---|
| 全部 42 main cells（字面 U1） | 38 / 42 | 0.904762 | PASS（≥0.90） |
| F-CAP 主臂 | 17 / 21 | 0.809524 | **FAIL** |
| F-CAP 剔除 hit-cap cells | 17 / 19 | 0.894737 | FAIL（<0.90） |
| F-FREE 臂 | 21 / 21 | 1.000000 | PASS |
| 两臂合计剔除 hit-cap cells | 38 / 40 | 0.950000 | PASS |

finite fraction 全部 42/42 = 1.0；hit-cap fraction：F-CAP 2/21 = 0.095238，F-FREE 0/21 = 0.0。

4 个非收敛 cell 全在 F-CAP，均耗尽 150 iterations：

| 动物 | seed_idx | a_hat | fit loglik (Laplace) | hit_cap | 备注 |
|---|---:|---:|---:|---|---|
| CSH_ZAD_025 | 1 | 0.995 | −7523.812 | true | cap 边界 |
| KS043 | 1 | 0.995 | −3407.906 | true | cap 边界 |
| PL033 | 0 | 0.992781 | −6433.726 | false | 非 cap，近单位 |
| PL033 | 1 | 0.993292 | −6433.913 | false | 非 cap，近单位 |

判决恒定性：字面口径下 U1、U2、U4 共 3/5 通过；但 `partially_usable` 规则要求 U1 通过且 U2–U5 至少 3 项通过，实际 U2–U5 仅 U2、U4 两项通过（2/4 < 3），U3 与 U5 失败，故各 U1 变体下均 `not_usable`（`verdict_unchanged_under_all_u1_variants=true`）。注意：按臂拆分的 F-CAP 收敛率 0.8095 不满足字面 U1 的 0.90 阈值；字面 PASS 依赖把 F-FREE 的 21/21 合并进分母，属于口径张力，不能解读为 F-CAP 主臂拟合稳定。

## 2. max-ll 分支重排（F-CAP 每动物 3 seeds）

归档主报告采用 median 分支；本审计改按 `fit_loglik_laplace` 最大选 seed，检查 a_hat 分带是否翻转。F-CAP 汇总：`best_ll_band_changes_F_CAP=2`（PL033、UCLA048），best-ll 分支无 hit_cap、全部收敛；F-FREE 的 best seed / a / band 与 F-CAP 逐动物相同（7/7）。

| 动物 | 归档 median a（band） | best-ll seed | best-ll a | best-ll band | 翻转 | best-ll conv / iter | best-ll loglik |
|---|---:|---:|---:|---|:---:|---|---:|
| CSH_ZAD_025 | 0.7722（fast_lt_0.90） | 2 | 0.7540 | fast_lt_0.90 | 否 | T / 9 | −7487.47 |
| DY_009 | 0.8160（fast_lt_0.90） | 0 | 0.8160 | fast_lt_0.90 | 否 | T / 13 | −9028.57 |
| DY_016 | 0.6644（fast_lt_0.90） | 2 | 0.6636 | fast_lt_0.90 | 否 | T / 5 | −14328.99 |
| KS043 | 0.8920（fast_lt_0.90） | 2 | 0.8784 | fast_lt_0.90 | 否 | T / 10 | −3390.75 |
| PL033 | 0.9928（near_unit_ge_0.985） | 2 | **0.5331** | **fast_lt_0.90** | **是** | T / 8 | −6370.72 |
| PL050 | 0.9428（moderate_ou_0.90_0.965） | 1 | 0.9433 | moderate_ou_0.90_0.965 | 否 | T / 15 | −16014.65 |
| UCLA048 | 0.9944（near_unit_ge_0.985） | 2 | **0.5837** | **fast_lt_0.90** | **是** | T / 4 | −4181.58 |

PL033 与 UCLA048 的 median 分支近单位（0.9928 / 0.9944）来自两个高 loglik 的非收敛或近边界 seed；其最大 loglik seed 均为 fast 带（a≈0.53 / 0.58）且收敛。KS043 与 CSH 的 hit-cap seed（seed 1）不是 max-ll seed；其 best-ll seed 为 seed 2（a=0.8784 / 0.7540，收敛）。因此“近单位”分带在 2/7 动物上对 seed 分支敏感，PL050 稳定在 moderate_ou 带；median 分支本身不能作为唯一的动力学时间尺度证据。

## 3. U3 / U5 细节（F-CAP）

### 3.1 U3-TRACK：split-unit 载荷相关

归档 U3 使用 `_abs_corr(zA,zB)`（`m8_rwplds_real.py:664`），因此归档值为绝对相关；审计同时报告 signed 相关。复算与归档最大绝对差 0.0。

| 动物 | signed ρ_split | abs ρ_split（归档） | 符号翻转 | 判据 pass | 分支 A a / conv / it / cap | 分支 B a / conv / it / cap |
|---|---:|---:|:---:|:---:|---|---|
| CSH_ZAD_025 | +0.4093 | 0.4093 | 否 | 否 | 0.7969 / T / 7 / F | 0.9849 / F / 150 / F |
| DY_009 | **−0.0312** | 0.0312 | **是** | 否 | 0.9934 / F / 150 / F | 0.4573 / T / 31 / F |
| DY_016 | +0.7855 | 0.7855 | 否 | 否 | 0.5762 / T / 6 / F | 0.9932 / T / 88 / F |
| KS043 | +0.5925 | 0.5925 | 否 | 否 | 0.9950 / F / 150 / T | 0.8425 / T / 11 / F |
| PL033 | +0.0599 | 0.0599 | 否 | 否 | 0.9950 / T / 138 / T | 0.9950 / F / 150 / T |
| PL050 | **−0.4355** | 0.4355 | **是** | 否 | 0.9905 / T / 16 / F | 0.9947 / F / 150 / F |
| UCLA048 | +0.7265 | 0.7265 | 否 | 否 | 0.9950 / T / 60 / T | 0.9950 / F / 150 / T |

0/7 动物达到 |ρ_split| ≥ 0.80。PL050（−0.4355）与 DY_009（−0.0312）的 signed 相关为负：绝对值隐藏了符号翻转，这两个动物的 split 子空间载荷方向相反，不能仅解释为“相关低”。多个分支本身 hit_cap 或非收敛（DY_009 B、CSH B、KS043 A、PL033 A/B、PL050 B、UCLA A/B 等含 cap/未收敛），U3 失败同时受边界与符号问题影响。

### 3.2 U5-TIME：220-bin 窗口时间稳定性

| 动物 | a_w1 | a_w2 | |Δa| | conv w1/w2 | hit_cap w1/w2 | pass | 边界驱动 |
|---|---:|---:|---:|---|---|:---:|:---:|
| CSH_ZAD_025 | 0.9950 | 0.9950 | 0.0000 | F / F | T / T | **true** | true |
| DY_009 | 0.7994 | 0.5792 | 0.2202 | T / T | F / F | false | false |
| DY_016 | 0.7070 | 0.9883 | 0.2813 | T / T | F / F | false | false |
| KS043 | 0.9174 | 0.7331 | 0.1844 | T / T | F / F | false | false |
| PL033 | 0.6201 | 0.9225 | 0.3024 | T / F | F / F | false | false |
| PL050 | 0.9467 | 0.7744 | 0.1723 | F / T | F / F | false | false |
| UCLA048 | 0.9950 | 0.9948 | 0.0002 | T / T | T / F | **true** | true |

仅 CSH 与 UCLA048 满足 |Δa| ≤ 0.05；CSH 为双窗口 hit-cap 且双窗口未收敛的边界驱动通过，UCLA048 为双窗口近单位/一个 hit-cap 的边界驱动通过。其余 5/7 动物失败，|Δa| 范围 0.1723–0.3024。复算 `U5_abs_delta_a_max_abs_diff_vs_archived=0.0`。

## 4. 同观测集 k=4 对照（K4-SAME）

设计（审计新增、未预注册）：每只动物使用归档 F-CAP K1 的同一强单元集 `S_a`（`n_units_strong`）、同一拟合窗 `[0,440)`、同一 seed（`fit_seed_for("main", animal, 0)`），拟合 `k=4` Poisson PLDS；在评估窗 `[440,720)` 用相同滤波/高斯预测流程打 NLL（MC seed 按 `"F-CAP"` 标签配对，使 F-CAP/F-FREE 使用共同随机数）。基线 K1 为归档 K1 seed0 F-CAP；K4-FULL 为归档冻结 bin250 k=4 P-arm full-panel 基线（不重拟合）。K4-SAME vs K1 隔离维度 k=1 vs k=4（同一观测集）；K4-FULL vs K4-SAME 隔离额外观测上下文（full panel vs `S_a`，k=4）。注意 F-FREE 敏感性中的 K4-SAME 是重拟合，而 K4-FULL 仍是归档 F-CAP 冻结值，因此该列差异部分混合拟合配置，不可全部归因于观测集。

### 4.1 F-CAP（与归档 K1 同拟合配置）

NLL 越低越好；`K1−K4SAME > 0` 表示 K4-SAME 更好；`K4SAME−K4FULL > 0` 表示 K4-FULL 更好。

| 动物 | n_units | K1 | K4-SAME | K4-FULL | K1−K4SAME | K4SAME−K4FULL | K4SAME−S0 | K4SAME−EWMA | K4SAME conv / it / max eigs | Δfit loglik K4SAME−K1 | units better / n | bins better frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| CSH_ZAD_025 | 12 | 2.1586 | 1.5043 | 1.5022 | +0.6543 | +0.0021 | −0.7814 | −0.0602 | T / 11 / 0.9742 | +1082.5 | 11/12 | 0.929 |
| DY_009 | 12 | 1.6338 | 1.4834 | 1.4873 | +0.1504 | −0.0040 | −0.5049 | −0.1880 | T / 16 / 0.9543 | +1582.9 | 10/12 | 0.811 |
| DY_016 | 15 | 2.0007 | 1.9224 | 1.9017 | +0.0782 | +0.0208 | −0.5378 | −0.4084 | T / 88 / 0.6324 | +1199.8 | 8/15 | 0.579 |
| KS043 | 4 | 1.8285 | 1.8422 | 1.6888 | **−0.0136** | +0.1534 | −0.3735 | −0.0505 | F / 150 / 0.0028 | −0.5 | 2/4 | 0.382 |
| PL033 | 5 | 2.4385 | 2.2882 | 2.2115 | +0.1502 | +0.0767 | −0.7477 | −0.4121 | F / 150 / 0.0305 | +852.4 | 4/5 | 0.564 |
| PL050 | 19 | 2.0065 | 1.7901 | 1.7890 | +0.2163 | +0.0012 | −0.5623 | −0.1468 | T / 16 / 0.9820 | +2364.3 | 16/19 | 0.711 |
| UCLA048 | 6 | 1.7956 | 1.7687 | 1.6638 | +0.0269 | +0.1050 | −0.4081 | −0.2404 | F / 150 / 0.0049 | +208.0 | 4/6 | 0.546 |

F-CAP 汇总：K4-SAME 优于 K1 **6/7**（仅 KS043 反向，+0.0136 代表 K1 更好；二项符号 p=0.125）；K4-FULL 优于 K4-SAME **6/7**（除 DY_009 外；p=0.125）；K4-SAME 优于 S0 与 EWMA 均 **7/7**。中位 Δ：K1−K4SAME +0.15023，K4SAME−K4FULL +0.02078，K4SAME−S0 −0.53776。F-CAP 下 K4-SAME 有 3/7 非收敛（KS043、PL033、UCLA048 均 150 iterations）。

### 4.2 F-FREE 敏感性（`max_iterations=300, spectral_cap=0.0`；K4-SAME 7/7 收敛）

| 动物 | K4-SAME | max eigs | conv / it | K4SAME−K1 | K4SAME−K4FULL | K4SAME−S0 | units better / n | bins better frac |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| CSH_ZAD_025 | 1.5032 | 0.9853 | T / 12 | +0.6554 | +0.0010 | −0.7825 | 11/12 | 0.929 |
| DY_009 | 1.4834 | 0.9543 | T / 16 | +0.1504 | −0.0040 | −0.5049 | 10/12 | 0.811 |
| DY_016 | 1.8879 | 0.9977 | T / 69 | +0.1127 | −0.0137 | −0.5723 | 8/15 | 0.793 |
| KS043 | 1.6749 | 1.0004 | T / 94 | +0.1536 | −0.0138 | −0.5407 | 3/4 | 0.700 |
| PL033 | 2.2269 | 0.9496 | T / 21 | +0.2116 | +0.0154 | −0.8091 | 5/5 | 0.671 |
| PL050 | 1.7911 | 0.9923 | T / 16 | +0.2153 | +0.0022 | −0.5613 | 16/19 | 0.711 |
| UCLA048 | 1.6288 | 0.9996 | T / 39 | +0.1668 | −0.0349 | −0.5480 | 6/6 | 0.714 |

F-FREE 汇总：K4-SAME 优于 K1 **7/7**（p=0.015625）；K4-FULL 优于 K4-SAME 仅 **3/7**（CSH、PL050、PL033；p=0.125 反向，中位 Δ K4SAME−K4FULL = −0.00395，表示中位上 K4-SAME 反而优于 K4-FULL）；K4-SAME 优于 S0 与 EWMA 均 **7/7**（中位 Δ K4SAME−S0 = −0.5613）。KS043 max eigs=1.0004 略超 1，因 F-FREE `spectral_cap=0.0` 不施加谱上限。

### 4.3 判读

- 在同一 `S_a`、同拟合窗、同 seed 下，k=4 相对 k=1 在 F-CAP 6/7、F-FREE 7/7 动物上降低 NLL；但 F-CAP 下 K4-SAME 有 3/7 非收敛且 KS043 反向（K1 更好），所以“k=4 必然优于 k=1”的表述需携带收敛/配置条件。
- K4-SAME 均优于 S0 与 EWMA（7/7、两臂），说明 U4 中 K1 优于 S0 并不等于 K1 是良好模型：在同一观测集上升至 k=4 还能显著改善，且 k=4 也优于简单基线。
- K4-FULL 相对 K4-SAME 的优势在 F-CAP 为 6/7（中位 +0.0208），但在 F-FREE 仅 3/7（中位 −0.0040），且 F-FREE 列混合了重拟合 K4-SAME 与冻结 F-CAP K4-FULL；因此不能把归档中 K4-FULL 的优势完全归因于“full panel 额外观测上下文”，也不能把它作为 k=1 推广失败的单一证据。K4-SAME 与 K4-FULL 的差距同时受拟合配置、收敛与子集组成影响。
- **归档判决维持 `not_usable`**：U1 按主臂 F-CAP 为 0.8095（按字面合并为 0.9048）；U2 通过、U3/U5 失败，U2–U5 仅 2/4 通过，不足 `partially_usable` 所需的 3/4。U3 的 signed 负相关（PL050、DY_009）与 U5 的边界驱动通过（CSH、UCLA048）均表明原门控证据不支持 k=1 RW-PLDS 可用性。
- 本审计新增的 K4-SAME 仅用于归因诊断，不改变预注册协议，不宣称外部复现；所有 7 动物仍是同一批动物的不同端点，结论不外推到独立队列。
