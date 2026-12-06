# D8.2-dev：分 PC 各向异性宏观噪声、方差预算与在线 NIS 校准基准报告（严格 41 开发集）

> **防火墙声明**：本实验通过 `d2._load_cohort_records()` 仅读取并评估 **41 条开发集记录**（`Toyoshima_Benchmark5` n=5、`HF_Venkatachalam2024` n=22、`RawRandi_clean14` n=14），完全隔离 `D5.4` 的 136 条外部验证集与所有冻结 Batch 3 文件。

---

## 1. 研究目标与实现模块

针对 `D5.4 / D5.5` 暴露出的核心不确定性校准矛盾——`HF_Venkatachalam2024` 短窗通道振幅比过度扩散（`StdRatio = 1.640 / 1.704 > 1.35`）而全队列 9D 联合覆盖率仍然偏低（`53.0%–65.5%`）、误差协方差与预测协方差存在显著方向各向异性（`anisotropy_ratio = 6.05–23.16`）且残差呈重尾（`whitened_residual_excess_kurtosis = 5.8–18.3`）——我们在 [`decoder/uncertainty_calibration.py`](../../decoder/uncertainty_calibration.py) 中实现了 4 个纯因果拟合/校准组件，并由 [`d8_2_dev_variance_budget.py`](./d8_2_dev_variance_budget.py)（耗时 `407.8s`，产物 [`d8_2_dev_variance_budget_results.json`](./d8_2_dev_variance_budget_results.json)）执行对照验证：

1. **`AnisotropicMacroCalibrator`**：在 `cal` 前缀上联合校准分 PC 宏观过程噪声缩放因子 `pc_std_scales_`、正交锚预算 `anchor_budget_scale_` 与有色残差预算 `res_budget_scale_`，优化目标同时惩罚 `9D` 广义特征值各向异性、总体通道 `StdRatio` 偏离以及通道能量分数 `ES_norm`。
2. **`HeavyTailConformalCalibrator`**：根据 `cal` 阶段白化 9D 创新（或短窗预测误差）拟合经验多变量 Student-$t$ 自由度 `nu_t_`（通过 `rollout_student_t_macro` 生成路径，同时保持逐帧方差匹配 $\sqrt{(\nu-2)/\nu}$），并在线性时间不可交换窗口上拟合 Split-Conformal `9D` 马氏二次型阈值 `conf_q90_threshold_`。
3. **`NISAdaptiveAssimilator`**：包装 [`MAGIDDigitalTwin`](../../decoder/belief_state.py)，基于指数滑窗标准化创新平方（NIS）在线检测黑窗恢复后的滤波器失配并自适应调整块级过程噪声放大系数 `q_scale`。

---

## 2. 开环 4H–6H、协方差几何与 180s 自由运行结果（41 条开发集）

### 2.1 全队列 `ALL_41 (n=41)` 与分队列关键指标对比

| 队列 / 模型臂 | `ES_norm` | `StdRatio` (mean / median) | `R²` | Gaussian `J9D Cov90` | Conformal `9D Cov90` | `VS_0.5` | `Lag1 CovMSE` | `anisotropy_ratio` | `tr(C_err)/tr(C_pred)` | 180s 自由运行 `StdR` (med) / 有限性 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ALL_41 · `Legacy_D5B`** | 0.8311 | 1.306 / 1.143 | 0.262 | 0.530 | 0.527 | 0.195 | 1.3821 | 7.528 | 2.555 | 0.916 / `True` |
| **ALL_41 · `Integrated_D5_3`** | 0.8346 | 1.326 / 1.097 | 0.261 | 0.655 | 0.662 | 0.196 | 1.2309 | 6.047 | 1.303 | 0.881 / `True` |
| **ALL_41 · `D8_2_Aniso_Budget`** | 0.8542 | 1.141 / **0.989** | 0.261 | 0.561 | 0.564 | 0.200 | 1.2424 | **5.533** | 1.854 | 0.824 / `True` |
| **ALL_41 · `D8_2_Aniso_StudentT_Conformal`** | 0.8542 | **1.131 / 0.991** | 0.262 | 0.549 | **0.787** | 0.199 | 1.2336 | **5.340** | 1.870 | 0.832 / `True` |
| **Venkatachalam (n=22) · `Legacy_D5B`** | 0.6653 | 1.640 / 1.561 | 0.477 | 0.597 | 0.591 | 0.134 | 1.1332 | 26.261 | 1.728 | 1.015 / `True` |
| **Venkatachalam (n=22) · `Integrated_D5_3`** | 0.6723 | 1.704 / 1.903 | 0.476 | 0.670 | 0.682 | 0.136 | 1.1771 | 23.156 | 0.995 | 1.067 / `True` |
| **Venkatachalam (n=22) · `D8_2_Aniso_Budget`** | 0.7022 | **1.364 / 1.353** | 0.477 | 0.574 | 0.580 | 0.139 | 1.1765 | **19.277** | 1.362 | 0.900 / `True` |
| **Venkatachalam (n=22) · `D8_2_Aniso_StudentT_Conformal`** | 0.7031 | **1.347 / 1.325** | 0.476 | 0.557 | **0.807** | 0.138 | 1.1775 | 19.910 | 1.373 | 0.881 / `True` |
| **Toyoshima (n=5) · `Legacy_D5B`** | 0.6370 | 1.099 / 1.103 | -0.115 | 0.750 | 0.750 | 0.169 | 0.0182 | 17.990 | 1.695 | 1.121 / `True` |
| **Toyoshima (n=5) · `Integrated_D5_3`** | 0.6371 | 1.088 / 1.084 | -0.114 | 0.875 | 0.875 | 0.168 | 0.0241 | 17.522 | 0.930 | 1.127 / `True` |
| **Toyoshima (n=5) · `D8_2_Aniso_Budget`** | 0.6387 | 1.107 / 1.116 | -0.124 | 0.850 | 0.850 | 0.169 | 0.0195 | **17.499** | 1.410 | 1.065 / `True` |
| **Toyoshima (n=5) · `D8_2_Aniso_StudentT_Conformal`** | **0.6358** | 1.105 / 1.112 | -0.116 | 0.850 | **0.950** | 0.168 | 0.0199 | 19.890 | 1.372 | 1.062 / `True` |
| **RawRandi (n=14) · `Legacy_D5B`** | 1.1609 | 0.856 / 0.858 | 0.058 | 0.348 | 0.348 | 0.301 | 2.2604 | 8.941 | 3.539 | 0.833 / `True` |
| **RawRandi (n=14) · `Integrated_D5_3`** | 1.1603 | 0.817 / 0.843 | 0.058 | 0.554 | 0.554 | 0.302 | 1.7465 | 6.065 | 1.730 | 0.821 / `True` |
| **RawRandi (n=14) · `D8_2_Aniso_Budget`** | 1.1700 | 0.804 / 0.834 | 0.059 | 0.438 | 0.438 | 0.307 | 1.7826 | 6.140 | 2.439 | 0.765 / `True` |
| **RawRandi (n=14) · `D8_2_Aniso_StudentT_Conformal`** | 1.1698 | 0.802 / 0.828 | 0.059 | 0.429 | **0.696** | 0.306 | 1.7552 | **5.880** | 2.504 | 0.761 / `True` |

中位数校准参数：
- `ALL_41`：`pc_scales_median = [1.218, 1.092, 1.095]`，`nu_median = 21.5`，`conf_q90_median = 27.84`（对比 $\chi^2_{9,0.9} \approx 14.68$）
- `HF_Venkatachalam2024`：`nu_median = 7.0`，`conf_q90_median = 34.19`（重尾最强，Gaussian 超额峰度 `14.6–18.3`，经 Student-$t$ 拟合后 `D8_2_Aniso_Budget` 峰度降至 `7.09`）
- `Toyoshima_Benchmark5`：`nu_median = 40.0`，`conf_q90_median = 22.16`
- `RawRandi_clean14`：`nu_median = 38.9`，`conf_q90_median = 27.49`

---

## 3. 在线闭环黑窗中断与 NIS 自适应恢复（`blackout_60s`）

| 队列 | 同化配置 | `blackout_cov90` | `blackout_rmse` | `recovery_steady_rmse` | `recovery_steady_cov90` | `recovery_steady_nis` | `mean_q_scale` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ALL_41** | `D8_0_Static` | 0.7432 | 1.1218 | 0.5916 | **0.8073** | 2.7284 | 1.0000 |
| **ALL_41** | `D8_2_Aniso_Static` | 0.6724 | 1.1296 | 0.5885 | 0.7366 | 3.5461 | 1.0000 |
| **ALL_41** | `D8_2_NIS_Adaptive` | 0.6825 | 1.1297 | 0.5886 | 0.7460 | **2.1475** | 1.4117 |
| **Venkatachalam** | `D8_0_Static` | 0.7122 | 1.1215 | 0.4657 | **0.8116** | 3.8591 | 1.0000 |
| **Venkatachalam** | `D8_2_Aniso_Static` | 0.5935 | 1.1378 | 0.4642 | 0.6740 | 4.8669 | 1.0000 |
| **Venkatachalam** | `D8_2_NIS_Adaptive` | 0.6099 | 1.1380 | 0.4643 | 0.6887 | **2.6137** | 1.4754 |
| **Toyoshima** | `D8_0_Static` | 0.8038 | 0.9892 | 0.6063 | 0.8796 | 0.5032 | 1.0000 |
| **Toyoshima** | `D8_2_Aniso_Static` | 0.8083 | 0.9889 | 0.6041 | 0.8955 | 0.7503 | 1.0000 |
| **Toyoshima** | `D8_2_NIS_Adaptive` | 0.8084 | 0.9890 | 0.6041 | **0.8957** | 0.7362 | 1.0384 |
| **RawRandi** | `D8_0_Static` | 0.7702 | 1.1696 | 0.7843 | 0.7748 | 1.7463 | 1.0000 |
| **RawRandi** | `D8_2_Aniso_Static` | 0.7480 | 1.1669 | 0.7784 | 0.7781 | 2.4689 | 1.0000 |
| **RawRandi** | `D8_2_NIS_Adaptive` | 0.7515 | 1.1669 | 0.7784 | **0.7826** | 1.9189 | 1.4448 |

---

## 4. 门禁结果（`3/6` 通过）与机理诊断

| 门禁 | 判定 | 实测对比与原因 |
| --- | :---: | --- |
| `venkat_std_ratio_fixed` | `False` | `D8_2_Aniso_Budget` 将 Venkatachalam `StdRatio` 从 `1.640`（`Legacy_D5B`）/ `1.704`（`Integrated_D5_3`）大幅压低至 `1.364`（中位数 `1.353`），仅距阈值 `1.35` 差 `0.014`；叠加 Student-$t$ 后的 `D8_2_Aniso_StudentT_Conformal` 为 `1.347`（中位数 `1.325`），已低于 `1.35`。 |
| `anisotropy_reduced` | **`True`** | `ALL_41` 广义特征值各向异性比从 `6.047`（`Integrated_D5_3`）/ `7.528`（`Legacy_D5B`）降至 `5.533`（`Aniso_Budget`）与 `5.340`（`StudentT_Conformal`）；Venkatachalam 从 `23.156` 降至 `19.277`。 |
| `es_no_degradation` | `False` | `ALL_41 ES_norm` 为 `0.8542` 对比 `Legacy_D5B` 的 `0.8311`（`+2.78%`），略超 `<= +2.0%`（`0.8477`）门限；下降主要发生在收缩 Venkatachalam 扩散幅值的同时牺牲了部分边缘样本覆盖惩罚（Venkat ES `0.6653 -> 0.7022`，而 `R²` 保持 `0.477` 不变）。 |
| `conformal_9d_cov_improved` | **`True`** | **最大正向收获**：全队列 Conformal 9D 联合覆盖率提升至 **`0.787`**（远超 `Legacy_D5B` 的 `0.530` 与 `Integrated_D5_3` 的 `0.655`），三个子队列分别达到 `Toyoshima = 0.950`、`Venkatachalam = 0.807`、`RawRandi = 0.696`，且此时 Venkatachalam `StdRatio = 1.347 <= 1.35`。 |
| `nis_adaptive_improves_assim_calibration` | `False` | `NIS_Adaptive` 成功将恢复期稳态 `NIS` 从 `2.7284`（`D8_0_Static`）与 `3.5461`（`D8_2_Aniso_Static`）降至 `2.1475`（在 Venkatachalam 从 `3.8591` 降至 `2.6137`），且相比同基础模型的 `D8_2_Aniso_Static` 提升了 `recovery_steady_cov90`（`0.7366 -> 0.7460`）。但由于 `Aniso` 预算缩减了名义方差（尤其 Venkatachalam），滤波先验协方差起始偏紧，故绝对 `cov90`（`0.7460`）未超过未经 `StdRatio` 压缩的 `D8_0_Static`（`0.8073`）。 |
| `freerun_180s_all_finite` | **`True`** | 41 条记录 `180s` 自由运行全部有限无发散，`ALL_41` 自由运行 `StdRatio` 中位数为 `0.832`（位于 `[0.5, 1.8]` 区间）。 |

### 核心科学结论
1. **高概率区间校准与振幅比剪刀差已通过非参数 Conformal + 分 PC 方差预算基本解耦**：在无需继续暴力膨胀高斯噪声上限（先前 `macro_cov_scale = 2.25`）的前提下，结合 `nu_t = 7` 重尾特征与 `conf_q90` 马氏分位阈值，使得 `ALL_41` 9D 覆盖率由 `53.0%–65.5%` 跃升至 **`78.7%`**，同时将 Venkatachalam 振幅比压回 `1.347–1.364`。
2. **开环与闭环过程噪声存在非对称需求**：为压制长视野开环过扩散而下调的稳态过程噪声，会在闭环中断恢复滤波时引起先验协方差偏小（`cov90` 偏低、NIS 升高），仅靠有限上限的标量 `NISAdaptiveAssimilator`（`mean_q_scale ≈ 1.48`）只能改善 `NIS`，尚不足以单独抵消滤波先验方差压缩。这直接提示在开环路径评估与在线滤波同化之间应区分滤波过程噪声预算与开环扩散预算。
