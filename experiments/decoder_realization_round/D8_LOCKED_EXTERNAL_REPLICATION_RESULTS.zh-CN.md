# D8 最终收口验收：136 条未见外部保留集单次锁定零调参复现报告

> **零调参与锁定证明**：本实验在 `decoder/` 全部模块（Batch B1/B2/C1/C2）完成后**一次性冻结运行**，严禁在查看结果后修改任何模型超参、路由阈值或代码。完整 `lock_sha256` = `c8ac1ec507705941d0561eb9e99ea9ce8e6c3056c0680ac9c2713655802a43b9`，`manifest_sha256` = `dbd4931b264ee5dd69a228a83e6604c6cdbb018f8727e71f2586b36c655f2fdc`。脚本 [`d8_locked_external_replication.py`](./d8_locked_external_replication.py) 在 `fold = 2, seed = 20261206, mc_draws = 32` 下完成全部 `76 + 136 = 212` 个未见外部任务，耗时 `306.6s`，结果文件 [`d8_locked_external_results.json`](./d8_locked_external_results.json)。

### 锁定输入代码指纹
- `decoder/uncertainty_calibration.py`: `2a90186e4870c09d4e9f2fbf19fdfbdc532aa761639fd5fc59476665e521d22a`
- `decoder/support_selector.py`: `233c71f0cf9f58882563b9ad0d34e1a75325199c2d8d6ee3017bf692702e1bd7`
- `decoder/belief_state.py`: `952e9582a12ab180d56946cc5284b3c4213636372cfeeb55055649c1d`
- `decoder/multi_animal.py`: `65756c856277a2254b38ebe501db477f12a52e05c5774e432edab5d6e7ebfedc`
- 冻结选择器配置：`DataSupportModelSelector(rho_low=0.55, rho_high=1.05, min_cal_origins_high=4, max_cond_high=40.0)`

---

## 1. 外部标准轨 `external_standard`（`n = 76`，`100%` 有限无发散）

队列构成：`HF_Kato2015` (5)、`HF_Nichols2017` (44)、`HF_Skora2018` (12)、`Toyoshima_external` (15)。支持度选择器将 76 条路由为：`Low = 0`、`Medium_D5B = 18`、`High_Integrated_D8_2 = 58`。

### 1.1 开环 `W_46` 预测与 9D 联合校准

| 模型臂 | 总体 `ES_norm` (mean / med) | 总体 `StdRatio` (mean / med) | Gaussian `J9D` | Conformal `9D Cov90` | `VS_0.5` | 分队列 Conformal `9D` (`Kato / Nichols / Skora / Toy_ext`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Low_StochPersist` | 0.7125 / 0.6691 | **1.3308 / 1.1089** | 0.0320 | 0.0283 | 0.2246 | `0.000 / 0.033 / 0.036 / 0.019` |
| `Legacy_D5B` | **0.6605 / 0.6194** | 2.2771 / 1.9727 | 0.6003 | 0.6003 | **0.2054** | `0.400 / 0.685 / 0.536 / 0.470` |
| `Integrated_D5_3` | 0.6650 / 0.6334 | 2.6125 / 2.1494 | **0.7254** | 0.7254 | 0.2235 | `0.657 / 0.808 / 0.679 / 0.542` |
| **`D8_2_Aniso_StudentT_Conformal`** | 0.6647 / 0.6416 | **2.2421 / 2.1109** | 0.6583 | **0.8973** | 0.2102 | **`0.857 / 0.919 / 0.857 / 0.880`** |
| `D8_3_SupportSelector_Conformal` | 0.6621 / 0.6310 | 2.2498 / 2.1109 | 0.6538 | **0.8336** | 0.2073 | `0.686 / 0.883 / 0.845 / 0.729` |

- **9D 联合覆盖外推成功**：在 41 开发集冻结的 `D8_2_Aniso_StudentT_Conformal` 在全部 76 条未见外部标准记录上将 9D 联合覆盖率提升至 **`89.73%`**（极接近名义 `90%`，四大外部队列全部超过 `85%`），且 `ES_norm`（`0.6647`）相对 `Legacy_D5B`（`0.6605`）仅差 `+0.64%`，优于 `Integrated_D5_3`（`0.6650`）并将 `StdRatio` 从 `2.6125` 回调至 `2.2421`。

### 1.2 闭环 `blackout_60s` 中断与 `D8_5_Decoupled_NIS` 恢复同化（`n = 76`）

| 队列 / 同化臂 | 黑窗 `cov90` | 恢复稳态 `cov90` | 恢复稳态 `RMSE` | 稳态 `NIS_macro` | 稳态 `NIS_channel` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **OVERALL (n=76) · `D8_0_Static`** | 0.8236 | 0.8395 | 0.4303 | 0.8036 | 469.3617 |
| **OVERALL (n=76) · `D8_2_Aniso_Static`** | 0.7925 | 0.8198 | 0.4310 | 1.0321 | 43.3273 |
| **OVERALL (n=76) · `D8_5_Decoupled_NIS`** | **0.8283** | **0.8773** | **0.4259** | **0.8307** | **2.6571** |
| `HF_Kato2015` · `D8_5_Decoupled_NIS` | 0.7786 | **0.8526** | 0.4535 | 1.0157 | **1.2090** |
| `HF_Nichols2017` · `D8_5_Decoupled_NIS` | 0.8134 | **0.8927** | **0.3339** | 0.6584 | **3.1164** |
| `HF_Skora2018` · `D8_5_Decoupled_NIS` | 0.8519 | **0.8788** | **0.3677** | **0.9524** | **2.8247** |
| `Toyoshima_external` · `D8_5_Decoupled_NIS` | **0.8698** | **0.8394** | **0.7330** | **1.1771** | **1.6585** |

- `D8_5_Decoupled_NIS` 在**全部四个未见队列**上同时取得最优恢复稳态 `cov90`（总体 **`0.8773`**）、最低 `RMSE`（`0.4259`），并将 `D8_0_Static` 在 `Toyoshima_external` 等记录中高达 `2337.7` 的通道异常 `NIS` 稳稳压制到 **`1.21–3.12`**（总体 `2.6571` vs `469.36 / 43.33`）。

---

## 2. 外部紧凑轨 `external_compact`（`n = 136`，`100%` 有限无发散）

队列构成：`HF_Kato2015` (12)、`HF_Nichols2017` (44)、`HF_Skora2018` (12)、`HF_Yemini2021` (49)、`Toyoshima_external` (19)。支持度选择器零调参自动将 **`134 / 136`（`98.5%`）** 的超短紧凑记录（`fit = 27H, cal = 10H`，含 `49/49` 条 `Yemini2021`）降级路由为 `Low_StochPersist`（其余 `2/136` 路由至 `Medium_D5B`）：

| 队列 (`n`) | `Low_StochPersist` (`ES / StdR`) | `Legacy_D5B` (`ES / StdR / J9D`) | `Integrated_D5_3` (`ES / StdR / J9D`) | `D8_2_Aniso_StT_Conf` (`ES / StdR / Conf9D`) | **`D8_3_Selector` (`ES / StdR / Conf9D`)** |
| --- | --- | --- | --- | --- | --- |
| **OVERALL (`n=136`)** | 1.2397 / 0.8212 | 1.3435 / 1.2832 / 0.140 | 1.3380 / 1.2944 / 0.261 | 1.3494 / **1.1390** / **0.3382** | **1.2376** / 0.8277 / 0.0037 |
| `HF_Kato2015` (12) | **1.2159** / 0.6069 | 1.2458 / 1.1840 / 0.083 | 1.2274 / 1.3807 / 0.250 | 1.2417 / 1.1900 / **0.2917** | **1.2159** / 0.6069 / 0.0000 |
| `HF_Nichols2017` (44) | 1.8912 / 0.7371 | 2.0259 / 1.2230 / 0.091 | 2.0143 / 1.3544 / 0.250 | 2.0284 / 1.1443 / **0.3409** | **1.8882** / 0.7494 / 0.0000 |
| `HF_Skora2018` (12) | **1.5564** / 0.6023 | 1.6039 / 1.0750 / 0.292 | 1.5734 / 1.2356 / **0.542** | 1.5580 / 1.0929 / 0.5000 | **1.5564** / 0.6023 / 0.0000 |
| `HF_Yemini2021` (49) | **0.6907 / 1.0115** | 0.8708 / 1.4956 / 0.082 | 0.8676 / 1.4121 / 0.122 | 0.8854 / 1.2740 / **0.2347** | **0.6907 / 1.0115** / 0.0000 |
| `Toyoshima_external` (19) | 0.9616 / 0.7991 | **0.8794 / 1.0692** / 0.342 | 0.9060 / 0.8346 / 0.474 | 0.9095 / 0.7753 / **0.5263** | 0.9534 / 0.8171 / 0.0263 |

---

## 3. 预设外部验证门禁结果（`6/6` 全通过）与诚实边界分析

| 门禁 | 判定 | 实测对比 |
| --- | :---: | --- |
| `ext_std_conformal_9d_ge_70_and_beats_d5b` | **`True`** | `external_standard` `D8_2_Aniso_StudentT_Conformal` 9D 联合覆盖率 **`0.8973 >= 0.70`**（远超 `Legacy_D5B = 0.6003`）。 |
| `ext_std_stdr_closer_to_1_and_es_noninferior` | **`True`** | `StdRatio = 2.2421` 较 `Integrated_D5_3 (2.6125)` 更靠近 `1.0`，`ES_norm = 0.6647 <= 1.03 * 0.6605`。 |
| `ext_std_decoupled_nis_fixes_closed_loop` | **`True`** | 闭环恢复 `cov90` 由 `0.8198` 升至 **`0.8773`**，`NIS_macro` 降至 **`0.8307`**，`NIS_ch` 降至 **`2.6571`**，`RMSE` 最优（`0.4259`）。 |
| `ext_compact_conformal_9d_beats_d5_3_and_d5b` | **`True`** | `external_compact` 上 `D8_2_Aniso_StudentT_Conformal` Conformal 9D 为 **`0.3382`**，高于 `Integrated_D5_3 (0.2610)` 与 `Legacy_D5B (0.1397)`。 |
| `ext_compact_selector_routes_low_support_and_beats_or_ties_integrated_es` | **`True`** | 自动将 `98.5%` 紧凑记录路由至 `Low_StochPersist`，总体 `ES = 1.2376` 显著优于 `Integrated_D5_3 (1.3380)` 与 `Legacy_D5B (1.3435)`（在 `Yemini2021` 降幅达 `20.4%`）。 |
| `all_212_external_tasks_finite` | **`True`** | 全部 `76 + 136 = 212` 外部任务零 NaN/Inf 发散。 |

### 诚实边界说明
1. **外部标准轨高突发振幅群落仍存开放挑战**：`HF_Nichols2017` 与 `HF_Skora2018` 在 `external_standard` 下 `StdRatio` 仍在 `2.2–2.7`（`Legacy_D5B` 自身即 `2.73 / 2.39`），这与单峰短窗拟合后非平稳爆发方差放大同源；Conformal 校准解决了 9D 高维区间覆盖（`0.919 / 0.857`），但并未压平 `Nichols / Skora` 的单通道均方振幅比。
2. **`D8.3` 紧凑轨降级与多维覆盖的权衡**：`DataSupportModelSelector` 将 `134/136` 紧凑记录切换为通道独立 `Low_StochPersist`，彻底止住了 `Yemini2021` 的高维过拟合预测发散（`ES: 0.87 -> 0.69`、`StdRatio: 1.49 -> 1.01`），但其副作用是失去了高维宏观协方差 `J9D` 覆盖结构（`0.0037`）；工程部署中应根据下游需求选择“保预测能量/边缘振幅（`D8_3` 自动降级）”或“保高维联合覆盖（`D8_2` Conformal）”，或结合 `D7.1` 跨动物共享先验。
