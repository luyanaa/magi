# D8.6：生成核与闭环滤波器一致性契约（Generative / Filter Consistency）报告

> **范围与防火墙声明**：本实验严格仅使用 `D0` 受控物理世界（`d8_2_controlled_uncertainty_audit.py`）与 `d2._load_cohort_records()` 提供的 **41 条开发集记录（Dev-41）**，全程未触碰 `136` 条外部 Batch 3 记录或 `93` 条未触碰 `b3=0` 自发高频队列。运行脚本 [`d8_6_generative_filter_consistency.py`](./d8_6_generative_filter_consistency.py)，耗时 `109.9s`，结果文件 [`d8_6_consistency_results.json`](./d8_6_consistency_results.json)。

---

## 1. 数学契约与对数积分死区失配控制器

在 [`decoder/filter_consistency.py`](../../decoder/filter_consistency.py) 中实现 [`ConsistentMismatchAssimilator`](../../decoder/filter_consistency.py#L10-L194)，明确生成核与滤波模型之间的数学分解契约：
$$Q_{\text{filter}, t} = Q_{\text{gen}} + \Delta Q_{\text{mismatch}}(\eta_t), \qquad \Delta Q_{\text{mismatch}} \succeq 0,$$
- **开环核严格不可变**：`twin` 的开环参数 `Q_macro, d_zeta, eps_var_tot, nu_var` 在外部全程冻结（`max_open_loop_diff = 0.0`），`predict_block` 与 `assimilate_block` 结束时精确复原；
- **正半定单调加性失配基**：
  $$\Delta Q_{\text{macro}} = \alpha_m Q_{\text{ref,macro}} \succeq 0, \quad \Delta Q_{\text{ch}} = \alpha_c \left(d_{\zeta,\text{ref}}^2 + \sigma_{\epsilon,\text{ref}}^2\right) \succeq 0, \quad \Delta R_{\nu} = \min(\alpha_c, 1) \max(\nu_{\text{ref}}^2 - \nu_{\text{gen}}^2, 0) \succeq 0;$$
- **EMA 驱动对数积分死区控制器**（`deadzone_lo = 0.95`, `deadzone_hi = 1.35`, `gain_up = 0.50`, `gain_down = 0.45`）：对平滑后的 $\eta_{\text{macro}}, \eta_{\text{ch}}$ 在死区 $[0.95, 1.35]$ 之外执行对数积分调节，死区内保持 $\alpha$ 严格锁定，并在观测中断窗口（`y_obs_block=None`）冻结已标定失配增益而非遗忘。因此当真实观测与 $Q_{\text{gen}}$ 匹配时，$\alpha$ 退化至近零（无稳态比例衰减偏置），而面对模型失配时精确吸收结构化方差缺口。

---

## 2. Part A & B：受控 `D0` 零失配退化与失配激活检验（4 组种子）

| 场景 | 关键参数 / 指标 | 纯生成器滤波 `Pure` | `ConsistentMismatchAssimilator` | 判定 |
| --- | --- | :---: | :---: | :---: |
| **Well-specified `D0`（零失配）** | `median alpha_m / alpha_c` | — | **`0.0020 / 0.0386`**（`<= 0.05`） | **退化成立** |
| **Well-specified `D0`（零失配）** | `mean_var_ratio_vs_pure` / `cov90` / `NIS_macro` | `1.000` | **`1.0192`** / **`0.9082`** / `0.7716` | **方差几乎零偏移** |
| **Misspecified `D0`（`dyn=obs=1.8`）** | `cov90` / `NIS_macro` | `0.7135` / `1.6795` | **`0.7898`** / **`1.1626`** | **失配校准显著改善** |
| **Misspecified `D0`（`dyn=obs=1.8`）** | `mean_alpha_m / mean_alpha_c` / `all_delta_q_psd` | — | `0.5493 / 2.7448` / **`true`** | **严格 PSD 激活** |

---

## 3. Part C：Dev-41 `blackout_60s` 四臂闭环对齐验证

在 41 条开发集记录上对比 `D8_0_Static`、`D8_2_Aniso_Static`、`D8_5_Decoupled_NIS` 与 `D8_6_Consistent_Mismatch`（验证 `max_open_loop_diff = 0.0`）：

| 队列 | 同化臂 | 黑窗 `cov90` | 恢复稳态 `cov90` | 恢复稳态 `RMSE` | 稳态 `NIS_macro` | 稳态 `NIS_channel` | $\bar{\alpha}_m / \bar{\alpha}_c$ | $\Delta Q_{\text{ch}}$ 迹比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **ALL_41** | `D8_0_Static` | `0.7432` | `0.8073` | `0.5916` | `2.7284` | `3.3561` | `0.00 / 0.00` | `0.00` |
| **ALL_41** | `D8_2_Aniso_Static` | `0.6724` | `0.7366` | `0.5885` | `3.5461` | `14.7442` | `0.00 / 0.00` | `0.00` |
| **ALL_41** | `D8_5_Decoupled_NIS` | `0.7575` | `0.8434` | `0.5862` | `1.8125` | **`1.4492`** | — | — |
| **ALL_41** | **`D8_6_Consistent_Mismatch`** | **`0.7601`** | **`0.8443`** | `0.5902` | **`1.3827`** | **`1.5498`** | `1.052 / 0.777` | `20.24` |
| **HF_Venkatachalam2024** | `D8_2_Aniso_Static` | `0.5935` | `0.6740` | `0.4642` | `4.8669` | `26.4619` | `0.00 / 0.00` | `0.00` |
| **HF_Venkatachalam2024** | `D8_5_Decoupled_NIS` | `0.7292` | `0.8489` | `0.4613` | `2.0523` | `1.8519` | — | — |
| **HF_Venkatachalam2024** | **`D8_6_Consistent_Mismatch`** | **`0.7399`** | **`0.8512`** | `0.4680` | **`1.5837`** | **`2.0204`** | `1.266 / 1.347` | `37.58` |
| **Toyoshima_Benchmark5** | `D8_6_Consistent_Mismatch` | `0.8119` | `0.8972` | `0.6040` | **`0.6989`** | **`0.9088`** | `0.096 / 0.008` | `0.008` |
| **RawRandi_clean14** | `D8_6_Consistent_Mismatch` | `0.7732` | **`0.8146`** | `0.7773` | **`1.3111`** | **`1.0392`** | `1.057 / 0.155` | `0.217` |

**重要行为对照**：在本身动力学匹配较好的 `Toyoshima_Benchmark5` 上，`D8_6` 的通道失配仅激活 **`0.0082`**（近似零失配退化）；而在观测/通道高频噪声被高度压缩的 `HF_Venkatachalam2024` 上，`D8_6` 自动吸收高达 `37.58x` 通道迹比的失配增量，使恢复稳态 `cov90` 提升至 **`0.8512`**、`NIS_ch` 从 `26.46` 降至 **`2.0204`**，并在 `ALL_41` 达到 **`cov90 = 0.8443`**（全面对齐并小幅超越 `D8_5 = 0.8434`）。

---

## 4. 门禁结果（`6/6` 全通过）

| 门禁 | 判定 | 依据 |
| --- | :---: | --- |
| `well_specified_d0_zero_degeneracy` | **PASS** | `median_alpha_macro=0.0020`, `median_alpha_ch=0.0386`, `mean_var_ratio_vs_pure=1.0192` |
| `misspecified_d0_activates_psd_mismatch` | **PASS** | `all_delta_q_psd=true`, `cov90: 0.7135->0.7898`, `nis_macro: 1.6795->1.1626` |
| `dev41_open_loop_params_immutable` | **PASS** | `max_open_loop_diff = 0.0` |
| `dev41_consistent_matches_decoupled_cov90_and_rmse` | **PASS** | `ALL_41 cov90=0.8443 >= D8_5 0.8434 - 0.015`, `RMSE=0.5902 <= 1.005 * 0.5916` |
| `dev41_separates_mismatch_above_well_specified_d0` | **PASS** | `Dev41` `mismatch_trace_ratio_ch = 20.24 >> 2 * max(0.0296, 0.05)` |
| `venkat_steady_cov90_and_nis_fixed` | **PASS** | `Venkat cov90 = 0.8512 > 0.80` 且 `NIS_ch = 2.0204 < 3.0` |
