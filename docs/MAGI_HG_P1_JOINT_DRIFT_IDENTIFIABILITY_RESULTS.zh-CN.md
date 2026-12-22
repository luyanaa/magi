# MAGI-HG P1 共享状态 + 独立漂移联合模型仿真真值辨识结果

本文件归档冻结 P1 协议在四类仿真真值（`T_SHARED`、`T_IND_OU`、`T_SHARED_OU`、`T_SHARED_RW`）上的 6 鼠 × 4 真值 = 24 个正式 cell 结果。所有新 JSON 均为 `scored: false`、`promotion: "none"`，属于辨识性诊断，不是 scorecard。

## 1. 结论摘要

| 项目 | 结果 |
|---|---|
| 正式仿真 cells | 24/24 已归档；24/24 structural pass |
| `G-PROTO` / `G-DATA` / `G-FIN` / `G-OPT` / `G-NO-REAL` | 全部 pass |
| `G-SHARED`（`T_SHARED`） | **pass**（逐动物 6/6，cohort pass） |
| `G-IND-OU`（`T_IND_OU`） | **fail**（逐动物 5/6，cohort pass） |
| `G-SHARED-OU`（`T_SHARED_OU`） | **fail**（逐动物 5/6，cohort pass） |
| `G-SHARED-RW`（`T_SHARED_RW`） | **pass**（逐动物 6/6，cohort pass；非平稳边界） |
| `G-ALL` / `all_four_truth_gates_pass` | **false** |
| `real_panel_joint_fit_authorized` | **false** |
| `real_panel_joint_fit_executed` | **false** |
| `validate` 一致性校验 | `all_pass: true`（22 项检查全 true；24/24 cell 重算一致） |

四类真值门未全部通过：

- `T_IND_OU` 的 `ZM_2241` 逐动物失败两项：`drift_share_med = 0.4105403783 < 0.45`；`spurious_shared_fraction_med = 0.5894596217 > 0.55`。
- `T_SHARED_OU` 的 `ZFM-02373` 逐动物失败一项：`drift_share_mae = 0.2001510471 > 0.20`（超出 `0.0001510471`）。
- 其余两个真值门及其余逐动物/cohort 检查均通过；两个失败门的 cohort 检查均通过。

因此，本协议下**不得**在真实 6 鼠面板上拟合该共享状态 + 独立漂移联合模型，也不得增加大量独立漂移参数。所有门阈值与定义在正式运行前已冻结；失败结果原样归档，未调整阈值、未重跑已归档 cell。

## 2. 冻结工件与校验链

| 工件 | 路径 | SHA-256 |
|---|---|---|
| 设计稿（只读冻结） | `docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md` | `71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc` |
| 协议冻结脚本 | `scripts/magi_hg_p1_joint_drift_identifiability_freeze_protocol.py` | `d36cc77855dc6821052938bcd55cbcd45c79eadb7eb2f1eb8d7f6ce91fd869b7` |
| 冻结协议 | `results/magi_hg/p1_joint_drift_identifiability_protocol.json` | `bfede7ad2d16cfa7e354a3a54384ec49914472b1ec16c31c83027b93bf4ddaba` |
| 模板工件 | `results/magi_hg/p1_joint_drift_identifiability_templates.json` | `f6aa2e135927ff9f708b88d6e4548a3222bc075d1de35ef6d57eadf24d1b3571` |
| 联合模型模块 | `experiments/magi_hg_round/p1_joint_drift_model.py` | `55d0e7130f0f13ebd66f870dc0782e775397cc03294f886b21b1f4ccf3274f98` |
| runner | `experiments/magi_hg_round/p1_joint_drift_identifiability.py` | `5935c10cba70e041d82843352172c0567fe40dc172acb36f9040af534042dbba` |
| score | `results/magi_hg/p1_joint_drift_identifiability_score.json` | `99a08f4e6d0e73e9c507c94885c283a5ed74410d10e30ce332fad5e4aad30be3` |
| validation | `results/magi_hg/p1_joint_drift_identifiability_validation.json` | `65b2fe34a434b7b7930c6e574175bf7e6d6ad45a0970dce49b015dd706b6cf9f` |

24 个 cell 位于 `results/magi_hg/p1_joint_drift_identifiability_cells/<truth>__<animal>.json`。每个 cell 的 SHA-256 已写入 score 的 `cells` 与 validation 的 `cell_sha256`。

协议与工件校验：

- 协议顶层含 `scored: false`、`promotion: "none"`、设计稿 SHA 键 `design_doc_sha256`（值 `71446a8e...`）；cell 顶层含 `protocol_sha256` 与重算协议 SHA 键 `protocol_recalculated_sha256`（值 `bfede7ad...`）。
- `check` 校验协议自身 17 项检查、41 个 reference artifact SHA、模板工件 SHA 与 6 个动物的 counts/source-cell/model_full 绑定，全部通过。
- `validate` 对 24 个 cell 重算仿真 counts SHA、共享/漂移份额、全部指标、structural checks、逐动物门与 score 重建；22 项检查全部为 true。`validate` 的 `all_pass: true` 只表示归档一致性通过，不代表科学门通过；科学状态见 `scientific_status`：`all_four_truth_gates_pass=false`、`real_panel_joint_fit_authorized=false`。

## 3. 冻结协议要点

- 动物顺序：`ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094`；优先动物：`CSH_ZAD_029, KS094`。
- probes（12）：`12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8`。
- pool（28）：`1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24, 25, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39`；与 probes 互斥并覆盖 40 个单元。
- 几何：250 ms bin，`dt=0.25`，`fit_bins=440`，`eval_bins=280`，`total_bins=720`，`k=4`，`lags=4`，`eta_clip=40.0`。
- 真值网格：`PHI_GRID=(0.70,0.80,0.88,0.93,0.96)`、`TAU_GRID=(0.6,0.7,0.8,0.9,1.0)`、`RW_GRID=(0.02,0.03,0.045,0.06,0.08)`。
- 正式仿真 seed 前缀：`magi_hg.p1_joint_drift_identifiability.v1|`；模拟 seed parts 为 `("sim", truth, animal)`；shared-only m6 seed parts 为 `("m6_shared", truth, animal)`；seed 为 SHA-256 前 12 hex 对 `2**31` 取模。
- 似然口径：
  - `ll_drift_only = Σ_j fit_unit_null(Yfit[:, j])`（28 个独立 null，`null_iters=60`）；
  - `ll_shared_only = laplace_estep(Yfit, ps)`，其中 `ps` 来自 `m6_plds.fit_plds(Yfit, 4, 0.25, "poisson", ...)` 的 `A,Q,mu0,V0,C,b` 并设 `phi=0, sigma2=1e-4, v0=1e-4`；
  - `ll_joint = fs["loglik"]`（pre-plugin 选中参数似然）；`ll_joint_final = est_final["loglik"]` 仅报告；
  - `ΔD = ll_joint - ll_drift_only`；`ΔS = ll_joint - ll_shared_only`。
- 份额定义：`drift_stationary_var_hat = sigma2 / max(1 - phi^2, 1e-30)`；`shared_stationary_var_hat` 由离散 Lyapunov 稳态协方差计算；`drift_share_hat = dv / (sv + dv + 1e-30)`；`spurious_shared_fraction_med = median(1 - drift_share_hat)`。`T_SHARED` 的 `share_real` 定义为 0，`T_IND_OU` 的 `share_real` 按公式为 1.0；两者 `share_corr` 不适用（NA）。
- 估计器配置：`max_iterations=40`，`rel_tol=1e-7`，`ridge=1e-6`，`spectral_cap=0.995`，`phi_max=0.995`，`sigma2_floor=1e-4`，`v0_floor=1e-4`，`m_inner=15`，`m_tol=1e-7`，`e_step_max_newton=50`，`e_step_tol=1e-8`，`null_iters=60`，`spec_ridge=1e-3`，`coord_iters=25`，`plugin_iters=50`，`max_newton=40`，`newton_tol=1e-8`；shared-only m6 配置：`max_iterations=150`，`rel_tol=1e-5`，`spectral_cap=0.995`。

### 3.1 四类真值与结构门阈值（已冻结，未事后调整）

| 门 | 逐动物阈值与 cohort 阈值 |
|---|---|
| structural | 所有报告标量/数组有限；A 谱半径 `<= 0.995000001`；`phi in [0, 0.995]`；`sigma2 >= 1e-4`；`v0 >= 1e-4`；pool 数组长度 28；模板 `counts_sha256` 匹配；`coord_stop in {max_coord, rel_tol, no_improvement}`；`coord_steps <= 25`；`converged` 报告但不设门；shared-only 与 joint Laplace E-step 有限 |
| `G-SHARED`（`T_SHARED`） | 逐动物：`ΔD >= 300`、`drift_share_med <= 0.20`、`phi_med <= 0.35`、`phi_cap_fraction <= 0.10`；cohort：`n_animals = 6`；`ΔS` 仅报告不设门 |
| `G-IND-OU`（`T_IND_OU`） | 逐动物：`ΔD <= 150`、`ΔS >= 500`、`drift_share_med >= 0.45`、`spurious_shared_fraction_med <= 0.55`、`phi_mae <= 0.30`；cohort：`drift_share_med_median >= 0.50`、`phi_corr_median >= 0.20`、`n(phi_corr >= 0.10) >= 4` |
| `G-SHARED-OU`（`T_SHARED_OU`） | 逐动物：`ΔD >= 200`、`ΔS >= 500`、`drift_share_corr >= 0.70`、`drift_share_mae <= 0.20`、`phi_mae <= 0.25`；cohort：`phi_corr_median >= 0.15`、`n(phi_corr >= 0.05) >= 4`、`drift_share_corr_median >= 0.80` |
| `G-SHARED-RW`（`T_SHARED_RW`） | 逐动物：`ΔD >= 200`、`drift_share_overestimate <= 0.15`、`drift_share_med <= 0.50`；cohort：`phi_med_median >= 0.50`；不要求恢复 `phi=1`、不要求 `share_corr` 为正、不以 `ΔS` 大小设门 |
| overall | `require_all_four_truth_gates=true`；`real_panel_joint_fit_authorized_only_if_all_four_pass=true`；`real_panel_joint_fit_in_this_protocol=false` |

## 4. 24 个正式 cell 数值表

以下数值四舍五入到 4 位小数（临界失败处另行给出 6 位小数）；完整双精度数值以各 cell JSON 与 score 为准。`NA` 表示按定义不适用。

### 4.1 似然与似然差

| truth | animal | ll_drift_only | ll_shared_only | ll_joint | ll_joint_final | ΔD | ΔS | 逐动物门 |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| T_SHARED | CSH_ZAD_029 | -17273.6945 | -15639.0966 | -15766.7273 | -15819.0164 | 1506.9673 | -127.6307 | pass |
| T_SHARED | KS094 | -17438.3251 | -16303.6124 | -16478.2897 | -16609.7806 | 960.0355 | -174.6773 | pass |
| T_SHARED | ZM_2240 | -16469.4327 | -15376.7825 | -15406.3282 | -15409.7348 | 1063.1045 | -29.5457 | pass |
| T_SHARED | ZFM-02373 | -16158.7518 | -14966.9156 | -14876.5492 | -14872.5734 | 1282.2026 | 90.3663 | pass |
| T_SHARED | UCLA034 | -20044.9083 | -19207.1683 | -19291.0293 | -19310.9880 | 753.8790 | -83.8610 | pass |
| T_SHARED | ZM_2241 | -13317.4204 | -12546.1911 | -12642.0339 | -12649.8487 | 675.3865 | -95.8428 | pass |
| T_IND_OU | CSH_ZAD_029 | -14959.6726 | -16348.4416 | -14884.3969 | -14908.8855 | 75.2757 | 1464.0447 | pass |
| T_IND_OU | KS094 | -16898.7742 | -18429.6387 | -16827.7168 | -16877.1095 | 71.0574 | 1601.9219 | pass |
| T_IND_OU | ZM_2240 | -15572.0464 | -16735.4624 | -15490.4068 | -15513.9961 | 81.6395 | 1245.0556 | pass |
| T_IND_OU | ZFM-02373 | -15675.1656 | -16998.6819 | -15628.0773 | -15645.7967 | 47.0883 | 1370.6046 | pass |
| T_IND_OU | UCLA034 | -20666.9317 | -23722.3409 | -20584.7709 | -20609.9271 | 82.1608 | 3137.5700 | pass |
| T_IND_OU | ZM_2241 | -13398.0796 | -14362.7587 | -13343.0021 | -13373.7631 | 55.0775 | 1019.7566 | **FAIL** |
| T_SHARED_OU | CSH_ZAD_029 | -18955.4078 | -20649.5796 | -17816.2462 | -17881.9560 | 1139.1616 | 2833.3334 | pass |
| T_SHARED_OU | KS094 | -19135.5101 | -22712.0217 | -18633.7376 | -18662.4755 | 501.7724 | 4078.2841 | pass |
| T_SHARED_OU | ZM_2240 | -17944.2448 | -20169.5401 | -17305.2544 | -17331.7476 | 638.9903 | 2864.2857 | pass |
| T_SHARED_OU | ZFM-02373 | -17655.6426 | -20357.1903 | -16971.2483 | -17039.1470 | 684.3942 | 3385.9420 | **FAIL** |
| T_SHARED_OU | UCLA034 | -22860.9066 | -27819.9887 | -22493.3309 | -22530.8837 | 367.5757 | 5326.6579 | pass |
| T_SHARED_OU | ZM_2241 | -14987.4301 | -16479.8599 | -14564.0366 | -14604.2202 | 423.3935 | 1915.8233 | pass |
| T_SHARED_RW | CSH_ZAD_029 | -18612.8037 | -17718.9622 | -17037.2905 | -17214.0476 | 1575.5132 | 681.6718 | pass |
| T_SHARED_RW | KS094 | -17208.6900 | -16615.6461 | -16399.0471 | -16423.5426 | 809.6429 | 216.5990 | pass |
| T_SHARED_RW | ZM_2240 | -16625.3858 | -16281.6090 | -15756.0558 | -15927.7201 | 869.3301 | 525.5532 | pass |
| T_SHARED_RW | ZFM-02373 | -17085.8767 | -16651.0349 | -15924.8235 | -15967.6326 | 1161.0532 | 726.2114 | pass |
| T_SHARED_RW | UCLA034 | -21425.4106 | -21529.3840 | -20776.6378 | -20869.0689 | 648.7728 | 752.7462 | pass |
| T_SHARED_RW | ZM_2241 | -13172.2694 | -12748.4283 | -12596.9469 | -12589.4511 | 575.3226 | 151.4814 | pass |

### 4.2 辨识指标

| truth | animal | phi_corr | phi_mae | phi_med | phi_cap_frac | share_med | share_real_med | share_corr | share_mae | share_over | spur_shared_med |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T_SHARED | CSH_ZAD_029 | NA | 0.1843 | 0.0585 | 0.0357 | 0.0345 | 0.0000 | NA | 0.0721 | 0.0345 | 0.9655 |
| T_SHARED | KS094 | NA | 0.1715 | 0.0921 | 0.0000 | 0.1050 | 0.0000 | NA | 0.1391 | 0.1050 | 0.8950 |
| T_SHARED | ZM_2240 | NA | 0.2506 | 0.1104 | 0.0714 | 0.0327 | 0.0000 | NA | 0.1054 | 0.0327 | 0.9673 |
| T_SHARED | ZFM-02373 | NA | 0.1994 | 0.1430 | 0.0000 | 0.0153 | 0.0000 | NA | 0.0622 | 0.0153 | 0.9847 |
| T_SHARED | UCLA034 | NA | 0.1426 | 0.0000 | 0.0357 | 0.1204 | 0.0000 | NA | 0.1749 | 0.1204 | 0.8796 |
| T_SHARED | ZM_2241 | NA | 0.2850 | 0.2218 | 0.0000 | 0.1403 | 0.0000 | NA | 0.2277 | 0.1403 | 0.8597 |
| T_IND_OU | CSH_ZAD_029 | 0.1903 | 0.1375 | 0.8406 | 0.0000 | 0.7928 | 1.0000 | NA | 0.3896 | -0.2072 | 0.2072 |
| T_IND_OU | KS094 | -0.0201 | 0.1929 | 0.7593 | 0.0000 | 0.7712 | 1.0000 | NA | 0.3325 | -0.2288 | 0.2288 |
| T_IND_OU | ZM_2240 | 0.6277 | 0.0962 | 0.8159 | 0.0000 | 0.6562 | 1.0000 | NA | 0.4499 | -0.3438 | 0.3438 |
| T_IND_OU | ZFM-02373 | 0.5192 | 0.1762 | 0.8104 | 0.0000 | 0.7304 | 1.0000 | NA | 0.4212 | -0.2696 | 0.2696 |
| T_IND_OU | UCLA034 | 0.4395 | 0.1096 | 0.8591 | 0.0000 | 0.8449 | 1.0000 | NA | 0.3028 | -0.1551 | 0.1551 |
| T_IND_OU | ZM_2241 | -0.0190 | 0.1846 | 0.7684 | 0.0000 | 0.4105 | 1.0000 | NA | 0.5297 | -0.5895 | 0.5895 |
| T_SHARED_OU | CSH_ZAD_029 | 0.3299 | 0.1231 | 0.8115 | 0.0000 | 0.2589 | 0.4585 | 0.9134 | 0.1394 | -0.1996 | 0.7411 |
| T_SHARED_OU | KS094 | 0.6644 | 0.0560 | 0.8551 | 0.0000 | 0.4542 | 0.4538 | 0.7711 | 0.1265 | 0.0004 | 0.5458 |
| T_SHARED_OU | ZM_2240 | 0.5401 | 0.0717 | 0.8595 | 0.0000 | 0.3943 | 0.4762 | 0.8912 | 0.1012 | -0.0820 | 0.6057 |
| T_SHARED_OU | ZFM-02373 | 0.5076 | 0.1108 | 0.8369 | 0.0000 | 0.2865 | 0.5348 | 0.7861 | 0.2002 | -0.2482 | 0.7135 |
| T_SHARED_OU | UCLA034 | 0.5718 | 0.0788 | 0.8654 | 0.0000 | 0.5782 | 0.7567 | 0.8577 | 0.1333 | -0.1785 | 0.4218 |
| T_SHARED_OU | ZM_2241 | 0.0326 | 0.1293 | 0.8040 | 0.0000 | 0.3185 | 0.4250 | 0.8892 | 0.1331 | -0.1064 | 0.6815 |
| T_SHARED_RW | CSH_ZAD_029 | NA | 0.3208 | 0.8621 | 0.1429 | 0.0303 | 0.1856 | 0.6985 | 0.1884 | -0.1553 | 0.9697 |
| T_SHARED_RW | KS094 | NA | 0.4354 | 0.5893 | 0.0000 | 0.1772 | 0.1022 | 0.5464 | 0.1575 | 0.0750 | 0.8228 |
| T_SHARED_RW | ZM_2240 | NA | 0.4001 | 0.6755 | 0.1786 | 0.0998 | 0.1542 | 0.4868 | 0.1939 | -0.0545 | 0.9002 |
| T_SHARED_RW | ZFM-02373 | NA | 0.4849 | 0.5245 | 0.0000 | 0.0227 | 0.2137 | 0.6325 | 0.1981 | -0.1911 | 0.9773 |
| T_SHARED_RW | UCLA034 | NA | 0.3521 | 0.8709 | 0.1786 | 0.3154 | 0.3973 | 0.4665 | 0.2215 | -0.0819 | 0.6846 |
| T_SHARED_RW | ZM_2241 | NA | 0.4186 | 0.6349 | 0.0714 | 0.1852 | 0.0968 | 0.9065 | 0.0868 | 0.0884 | 0.8148 |

说明：`T_SHARED` 的 `drift_share_mae` 是描述性别名 `mean(share_hat)`（因 `share_real=0`），不设门；`T_IND_OU` 的 `share_real_med=1.0` 是按公式定义的值，`share_mae` 与 `share_over` 反映残余虚假共享份额，不设 `share_corr` 门。

### 4.3 优化与结构状态

| truth | animal | coord_steps | coord_stop | converged | newton_converged | newton_iters | rho_joint | rho_shared |
|---|---|---:|---|---|---|---:|---:|---:|
| T_SHARED | CSH_ZAD_029 | 25 | max_coord | True | True | 1 | 0.987677 | 0.913793 |
| T_SHARED | KS094 | 25 | max_coord | False | True | 1 | 0.939867 | 0.948296 |
| T_SHARED | ZM_2240 | 25 | max_coord | False | True | 1 | 0.993217 | 0.858195 |
| T_SHARED | ZFM-02373 | 25 | max_coord | False | True | 1 | 0.995000 | 0.712941 |
| T_SHARED | UCLA034 | 25 | max_coord | True | True | 1 | 0.995000 | 0.943711 |
| T_SHARED | ZM_2241 | 25 | max_coord | True | True | 1 | 0.871466 | 0.870486 |
| T_IND_OU | CSH_ZAD_029 | 25 | max_coord | True | True | 1 | 0.888153 | 0.961400 |
| T_IND_OU | KS094 | 25 | max_coord | True | True | 1 | 0.883822 | 0.959239 |
| T_IND_OU | ZM_2240 | 25 | max_coord | True | True | 1 | 0.961117 | 0.974818 |
| T_IND_OU | ZFM-02373 | 25 | max_coord | False | True | 1 | 0.815988 | 0.960706 |
| T_IND_OU | UCLA034 | 25 | max_coord | True | True | 1 | 0.911124 | 0.968417 |
| T_IND_OU | ZM_2241 | 25 | max_coord | True | True | 1 | 0.948313 | 0.909402 |
| T_SHARED_OU | CSH_ZAD_029 | 25 | max_coord | True | True | 1 | 0.925644 | 0.885935 |
| T_SHARED_OU | KS094 | 25 | max_coord | False | True | 1 | 0.876345 | 0.950326 |
| T_SHARED_OU | ZM_2240 | 25 | max_coord | True | True | 1 | 0.847376 | 0.830524 |
| T_SHARED_OU | ZFM-02373 | 25 | max_coord | True | True | 1 | 0.939773 | 0.910207 |
| T_SHARED_OU | UCLA034 | 25 | max_coord | True | True | 1 | 0.971531 | 0.949192 |
| T_SHARED_OU | ZM_2241 | 7 | rel_tol | True | True | 1 | 0.858401 | 0.846235 |
| T_SHARED_RW | CSH_ZAD_029 | 8 | rel_tol | True | True | 2 | 0.995000 | 0.968838 |
| T_SHARED_RW | KS094 | 25 | max_coord | False | True | 1 | 0.964193 | 0.986167 |
| T_SHARED_RW | ZM_2240 | 25 | max_coord | False | True | 1 | 0.995000 | 0.965945 |
| T_SHARED_RW | ZFM-02373 | 16 | rel_tol | True | True | 1 | 0.988956 | 0.725628 |
| T_SHARED_RW | UCLA034 | 7 | rel_tol | True | True | 2 | 0.995000 | 0.972088 |
| T_SHARED_RW | ZM_2241 | 5 | rel_tol | True | True | 1 | 0.871464 | 0.900903 |

结构汇总：

- 24/24 cell 全部 structural checks 为 true；`G-FIN`、`G-OPT`、`G-DATA`、`G-NO-REAL` 均 pass。
- `coord_stop`：`max_coord` 19 个，`rel_tol` 5 个；`coord_steps` 范围 5–25。
- `joint converged`：17/24 为 true（7/24 为 false）；`joint newton_converged`：24/24 为 true。
- `shared_only converged`：22/24 为 true（2/24 为 false）；`shared_only newton_converged`：24/24 为 true。`converged` 仅报告，不作门。
- 谱半径：`rho_joint` 最大 `0.9950000000000014`，`rho_fs` 最大 `0.9950000000000014`，均落在 `0.995000001` 阈值内；`rho_shared` 最大 `0.9861667427`。
- `phi` 范围 `[0.0, 0.995]`；`sigma2` 最小值 `0.0007568084923`；`v0` 最小值 `0.0003970999400`，均高于 floor `1e-4`。

## 5. 四类真值门逐动物结果

### 5.1 `T_SHARED`（`G-SHARED`：pass，6/6）

阈值：`ΔD >= 300`、`share_med <= 0.20`、`phi_med <= 0.35`、`phi_cap_frac <= 0.10`；cohort `n=6`。

| animal | ΔD | share_med | phi_med | phi_cap_frac | 结果 |
|---|---:|---:|---:|---:|:---:|
| CSH_ZAD_029 | 1506.9673 | 0.0345 | 0.0585 | 0.0357 | pass |
| KS094 | 960.0355 | 0.1050 | 0.0921 | 0.0000 | pass |
| ZM_2240 | 1063.1045 | 0.0327 | 0.1104 | 0.0714 | pass |
| ZFM-02373 | 1282.2026 | 0.0153 | 0.1430 | 0.0000 | pass |
| UCLA034 | 753.8790 | 0.1204 | 0.0000 | 0.0357 | pass |
| ZM_2241 | 675.3865 | 0.1403 | 0.2218 | 0.0000 | pass |

`ΔS = ll_joint - ll_shared_only` 仅报告，不设门；6 个值范围为 `-174.6773` 到 `+90.3663`。

### 5.2 `T_IND_OU`（`G-IND-OU`：fail，5/6）

阈值：`ΔD <= 150`、`ΔS >= 500`、`share_med >= 0.45`、`spur_shared_med <= 0.55`、`phi_mae <= 0.30`。

| animal | ΔD | ΔS | share_med | spur_shared_med | phi_mae | 结果 |
|---|---:|---:|---:|---:|---:|:---:|
| CSH_ZAD_029 | 75.2757 | 1464.0447 | 0.7928 | 0.2072 | 0.1375 | pass |
| KS094 | 71.0574 | 1601.9219 | 0.7712 | 0.2288 | 0.1929 | pass |
| ZM_2240 | 81.6395 | 1245.0556 | 0.6562 | 0.3438 | 0.0962 | pass |
| ZFM-02373 | 47.0883 | 1370.6046 | 0.7304 | 0.2696 | 0.1762 | pass |
| UCLA034 | 82.1608 | 3137.5700 | 0.8449 | 0.1551 | 0.1096 | pass |
| ZM_2241 | 55.0775 | 1019.7566 | **0.410540** | **0.589460** | 0.1846 | **FAIL** |

`ZM_2241` 精确失败值：`drift_share_med = 0.4105403783 < 0.45`；`spurious_shared_fraction_med = 0.5894596217 > 0.55`。

cohort 检查全部 pass：`drift_share_med_median = 0.7508406844 >= 0.50`；`phi_corr_median = 0.3149312869 >= 0.20`；`n(phi_corr >= 0.10) = 4 >= 4`（CSH `0.1903`、ZM_2240 `0.6277`、ZFM-02373 `0.5192`、UCLA034 `0.4395`；KS094 `-0.0201`、ZM_2241 `-0.0190`）。尽管 cohort 通过，逐动物失败使 `G-IND-OU` 为 fail。

### 5.3 `T_SHARED_OU`（`G-SHARED-OU`：fail，5/6）

阈值：`ΔD >= 200`、`ΔS >= 500`、`share_corr >= 0.70`、`share_mae <= 0.20`、`phi_mae <= 0.25`。

| animal | ΔD | ΔS | share_corr | share_mae | phi_mae | 结果 |
|---|---:|---:|---:|---:|---:|:---:|
| CSH_ZAD_029 | 1139.1616 | 2833.3334 | 0.9134 | 0.1394 | 0.1231 | pass |
| KS094 | 501.7724 | 4078.2841 | 0.7711 | 0.1265 | 0.0560 | pass |
| ZM_2240 | 638.9903 | 2864.2857 | 0.8912 | 0.1012 | 0.0717 | pass |
| ZFM-02373 | 684.3942 | 3385.9420 | 0.7861 | **0.200151** | 0.1108 | **FAIL** |
| UCLA034 | 367.5757 | 5326.6579 | 0.8577 | 0.1333 | 0.0788 | pass |
| ZM_2241 | 423.3935 | 1915.8233 | 0.8892 | 0.1331 | 0.1293 | pass |

`ZFM-02373` 精确失败值：`drift_share_mae = 0.2001510471 > 0.20`（超出 `0.0001510471`）。

cohort 检查全部 pass：`phi_corr_median = 0.5238455149 >= 0.15`；`n(phi_corr >= 0.05) = 5 >= 4`（除 ZM_2241 `0.0326` 外 5 个通过）；`drift_share_corr_median = 0.8734280999 >= 0.80`。逐动物 `ZFM-02373` 失败使 `G-SHARED-OU` 为 fail。

### 5.4 `T_SHARED_RW`（`G-SHARED-RW`：pass，6/6；非平稳边界）

阈值：`ΔD >= 200`、`share_over <= 0.15`、`share_med <= 0.50`；cohort `phi_med_median >= 0.50`。

| animal | ΔD | share_over | share_med | 结果 |
|---|---:|---:|---:|:---:|
| CSH_ZAD_029 | 1575.5132 | -0.1553 | 0.0303 | pass |
| KS094 | 809.6429 | 0.0750 | 0.1772 | pass |
| ZM_2240 | 869.3301 | -0.0545 | 0.0998 | pass |
| ZFM-02373 | 1161.0532 | -0.1911 | 0.0227 | pass |
| UCLA034 | 648.7728 | -0.0819 | 0.3154 | pass |
| ZM_2241 | 575.3226 | 0.0884 | 0.1852 | pass |

cohort：`phi_med_median = 0.6552334447 >= 0.50`，pass。

**非平稳边界披露**：`T_SHARED_RW` 的真值 `phi=1` 处于随机游走非平稳边界。估计器将 `phi` 限制在 `0.995`；`drift_stationary_var_hat` 是由 capped `phi` 构造的代理量，不是真实有限稳态方差。`phi` 恢复、`phi` 相关性与 `share_corr` 均不设门；`ΔS = ll_joint - ll_shared_only` 仅报告（6 个值范围 `151.4814`–`752.7462`），不以 `ΔS` 大小设门。`T_SHARED_RW` 的 `phi_cap_frac` 在 4 个动物上非零（CSH `0.1429`、ZM_2240 `0.1786`、UCLA034 `0.1786`、ZM_2241 `0.0714`；合计 16/168 个 pool 单元取到 cap），不得据此宣称恢复了 `phi=1` 或完整份额分离。

## 6. 非平稳边界与残余虚假共享

- `T_IND_OU`：本协议不宣称残余虚假共享份额为零。正式 6 动物 `spurious_shared_fraction_med` 范围为 `0.1551`（UCLA034）到 `0.5895`（ZM_2241），中位数 `0.2491593`（对应 `drift_share_med` 中位数 `0.7508407`）；`ZM_2241` 超出冻结阈值 `0.55`，导致该真值门 fail。该残余份额必须与 `T_IND_OU` 的阈值结果一并解读，不能宣称零虚假共享。
- `T_SHARED_RW`：非平稳随机游走边界只做 capped proxy 诊断；不要求 `phi=1` 恢复、不要求 `share_corr` 为正、不以 `ΔS` 大小设门；该门通过仅表示冻结的边界诊断阈值通过，不等于随机游走生成模型的完整可辨识或校准。
- 两处临界结果（`T_IND_OU`/`ZM_2241` 与 `T_SHARED_OU`/`ZFM-02373`）均已原样归档，未调整阈值、未重跑 cell。

## 7. 试点阈值冻结说明

- 门阈值与指标定义在正式仿真运行前已一次性写入冻结协议 `p1_joint_drift_identifiability_protocol.json`（SHA `bfede7ad...`）。
- 阈值选择阶段使用旧 seed 前缀的**试点**（pilot）仅用于一次性确定冻结阈值，试点不作为正式证据，也未写入正式归档；正式 24 个 cell 使用新前缀 `magi_hg.p1_joint_drift_identifiability.v1|` 重新生成 seed。
- 正式结果产生后没有修改阈值、定义、seed、网格或优化器设置；已归档 cell 不重跑。
- 冻结披露中的试点 `T_IND_OU` 残余虚假共享范围 `0.253–0.467` 与正式结果范围 `0.1551–0.5895` 不同；阈值仍保持冻结，未按正式结果回改。

## 8. 校验与可追溯性

- `validate` 的 22 项检查全部为 true：`protocol_pass`、`refs_pass`、`templates_pass`、`score_schema`、`score_scored_false`、`score_promotion_none`、`score_protocol_path`、`score_protocol_sha_constant`、`score_protocol_sha_recalc`、`score_design_doc`、`score_design_doc_sha`、`score_n_cells`、`all_cells_flags`、`all_24_cells_consistent`、`all_metric_recompute_close`、`all_counts_sha256_recomputed_ok`、`score_flags_and_scope`、`score_gates_equal_recomputed`、`score_recalc_equal`、`score_templates_check_matches`、`score_references_check_matches`、`score_gdata_consistent`。
- 24/24 cell 的 `simseed`、仿真 counts SHA-256、`share_hat`、`share_real`、`phi_true`、全部指标、逐动物门与 structural checks 均可由归档 cell + 冻结模板重算一致（`validate` 不重新拟合）。
- validation 的 `scientific_status` 明确记录：`structural_all_pass: true`、`truth_gate_pass = {T_SHARED: true, T_IND_OU: false, T_SHARED_OU: false, T_SHARED_RW: true}`、`all_four_truth_gates_pass: false`、`real_panel_joint_fit_authorized: false`、`real_panel_joint_fit_executed: false`。

## 9. 披露（disclosures）

1. 评分层校准不等于完整生成模型校准。
2. S3 只修改预测分布，不修改 `A,Q` 或生成律；不宣称统一随机实现。
3. 6 只动物与 7-panel 无交集，但同属公开 IBL Brain-Wide Map release，且与既有 P1 外部复现使用同样 6 只动物；本次不是独立队列复现。这里的结果只是同批动物不同端点/维度上的仿真辨识，不是独立队列证据。
4. P2 7-panel 与 Co-Smoothing 不是独立队列。
5. P2 第二次勘误：`H(p*,q)=H(p*)+D_KL(p*||q)`；仅凭 `E_REAL-E_BAYES_H` 为负不能推断过扩散。
6. M3/M4 的 `certified_source_side_partitions=0`；同会话时间切分不能称为源侧隔离。
7. M8 的 `k=1 RW-PLDS` 为 `not_usable`，不得复用。
8. 没有执行外部验证。
9. 门阈值与定义在仿真运行前已冻结在协议中；门失败原样归档，阈值不事后调整；已归档 cell 不因门结果重跑。
10. 本协议与既有 `p1_joint_stochastic_realization`（truths `S_PLDS/S_IND/S_GLM`，协议 SHA `7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b`）是不同模型、不同协议、不同仿真真值；不复用其分数作为证据。
11. `T_IND_OU` 门允许残余估计共享方差份额最多 `0.55`（试点范围 `0.253–0.467`）；残余虚假共享份额如实报告，不宣称零。
12. `T_SHARED_RW` 是非平稳边界情形：`phi` 被 cap 在 `0.995`，`drift_stationary_var_hat` 是 capped proxy；`phi` 恢复不设门，`share_corr` 不设门，`ΔS` 增益仅报告不设门。
13. 共享分量以冻结 P1 6 鼠拟合模板重建；独立 OU/RW 真值由冻结网格仿真；四类真值门全部通过前不进行真实面板联合模型拟合。
14. 所有新增 JSON 输出均带 `scored=false` 与 `promotion=none`；这是辨识性诊断，不是 scorecard。

## 10. Non-goals（本协议不做的事）

1. 不在本协议中对真实 6 动物面板拟合联合模型。
2. 不增加大量独立漂移参数。
3. 不修改冻结协议、模板、既有归档或设计稿。
4. 不事后调整阈值、定义、seed、网格或优化器设置。
5. 不宣称独立队列复现、外部验证或完整生成模型校准。
6. 不复用 `p1_joint_stochastic_realization` 的分数作为证据。
7. 不宣称 `T_IND_OU` 的残余虚假共享份额为零，也不宣称 `T_SHARED_RW` 恢复 `phi=1` 或完成份额分离。

## 11. 后续边界

由于 `all_four_truth_gates_pass=false`、`G-ALL=false`，当前冻结协议下真实 6 鼠面板联合模型拟合仍未获授权，且不得通过增加大量独立漂移参数绕过。若未来需要继续，只能另立新的冻结协议与独立归档，不得回改本协议阈值或复用已归档正式 cell 作为调参依据；本文件不授权任何真实面板拟合。
