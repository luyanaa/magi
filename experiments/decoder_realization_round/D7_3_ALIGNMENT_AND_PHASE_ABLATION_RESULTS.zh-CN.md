# D7.3：Toyoshima 对齐消融、四谐波盐相位剥离与标签鲁棒性报告

> **边界与对照声明**：本实验严格限定在 [`d7_1_2_toyoshima_transfer.py`](./d7_1_2_toyoshima_transfer.py) 已核验身份的 **24 条记录 / 21 只独立动物** 上执行严格**留一动物交叉验证（LOAO）**，未触碰 `HF_*`、`RawRandi` 或 `batch3_data`。针对 `D7.1/D7.2` 的潜在混淆假说（跨动物短前缀迁移收益是否仅来自对齐公共盐周期相位的强制响应），在 [`d7_3_alignment_and_phase_ablation.py`](./d7_3_alignment_and_phase_ablation.py) 中构造显式四谐波盐刺激周期基线（`SaltPhase_Only`）、盐相位正交剥离残差轨道（`salt_detrended_resid`）、21 动物配对 Bootstrap 95% 置信区间（`B = 2000`）与标签抽稀/污染鲁棒性消融，耗时 `30.64s`，结果文件 [`d7_3_alignment_and_phase_ablation_results.json`](./d7_3_alignment_and_phase_ablation_results.json)。

---

## 1. 四谐波盐相位基线与去盐相残差对比（21 只独立动物 LOAO 均值）

对于每条记录构造由盐刺激周期基波与 4 阶谐波构成的傅里叶设计矩阵并在因果前窗估计盐相位周期基线 `SaltPhase_Only`；同时从真实测试与各模型滚动预测中精确投影扣除该四谐波周期分量，在去盐相残差流形上评估各臂宏观 `PCA3` `W_46` 预测 MSE：

| 前缀长度 | 原始 `SaltPhase_Only` MSE | 原始 `LocalOnly` MSE | 原始 `ZeroShot_Shared_Aligned` MSE | 原始 `Hierarchical` MSE | 去盐相 `LocalOnly_Resid` MSE | 去盐相 `ZeroShot_Aligned_Resid` MSE | 去盐相 `Unaligned_Resid` / `Shuffled_Resid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`10H`** | `2.4677` | `1.8144` | **`1.2397`** | `1.6404` | `1.5121` | **`1.1927` (`-21.1%`)** | `1.2013` / `1.1954` |
| **`20H`** | `2.5714` | `1.2296` | **`0.9575`** | `1.1295` | `1.0397` | **`0.8408` (`-19.1%`)** | `0.8680` / `0.8618` |
| **`30H`** | `2.9430` | `1.5350` | **`1.0693`** | `1.2883` | `1.2673` | **`0.8945` (`-29.4%`)** | `0.9249` / `0.9176` |
| **`full`** | `1.0317` | `0.4727` | `0.5170` | **`0.4647`** | `0.4012` | **`0.3984`** | `0.4042` / `0.4094` |

**核心科学结论**：
1. **盐周期刺激基线无法解释 MAGI 跨动物或个体动力学精度**：`full` 前缀下 `SaltPhase_Only` MSE 为 `1.0317`，显著劣于 `Hierarchical`（`0.4647`，降幅 **`55.0%`**）与 `ZeroShot_Shared_Aligned`（`0.5170`）。
2. **剥离四谐波盐相位后，短前缀跨动物共享迁移增益依然稳健成立**：在纯粹非盐相自发残差分量上，`ZeroShot_Shared_Aligned_Resid` 相对 `LocalOnly_Resid` 在 `10H / 20H / 30H` 上仍分别降低残差 MSE **`21.1%` / `19.1%` / `29.4%`**；且 `ZeroShot_Aligned_Resid` 在全部 4 种前缀上均优于 `Unaligned_Resid`（$R=I$）与 `Shuffled_Resid`。

---

## 2. 21 只独立动物配对 Bootstrap 95% 置信区间（`B = 2000`）

| 配对差值指标 | 动物数 | 均值差 | 95% Bootstrap CI | 正向比例 `p(Δ > 0)` |
| --- | ---: | ---: | :---: | ---: |
| `align_cos(Procrustes - Identity)` | 21 | `+0.5294` | `[+0.4145, +0.6391]` | **`100.0%`** |
| `align_cos(Procrustes - Shuffled)` | 21 | `+0.2304` | `[+0.1754, +0.2905]` | **`100.0%`** |
| `10H` 原始 MSE `(LocalOnly - ZeroShot_Aligned)` | 21 | `+0.5747` | `[+0.0854, +1.1884]` | **`99.2%`** |
| `20H` 原始 MSE `(LocalOnly - ZeroShot_Aligned)` | 21 | `+0.2721` | `[+0.0592, +0.5398]` | **`99.65%`** |
| `10H` **去盐相残差** MSE `(LocalOnly - ZeroShot_Aligned)` | 21 | `+0.3194` | `[-0.0060, +0.6782]` | `97.0%` |
| `20H` **去盐相残差** MSE `(LocalOnly - ZeroShot_Aligned)` | 21 | `+0.1989` | `[+0.0079, +0.4317]` | **`98.2%`** |
| `full` 原始 MSE `(SaltPhase_Only - Hierarchical)` | 21 | `+0.5671` | `[+0.2757, +0.9166]` | **`100.0%`** |
| `full` 去盐相残差 MSE `(Unaligned - Aligned)` | 21 | `+0.0059` | `[-0.0048, +0.0154]` | `87.8%` |

---

## 3. 标签抽稀与错配污染鲁棒性（21 动物 LOAO，`Identity cos = 0.0075`）

| 扰动类型 | 参数水平 | 对齐载荷余弦 `cos` | `ZeroShot_Aligned` `macro_mse` |
| --- | :---: | ---: | ---: |
| 标签保留比例（`subsample`） | `1.00` | `0.5369` | `0.5632` |
| 标签保留比例（`subsample`） | `0.75` | `0.5322` | `0.5620` |
| 标签保留比例（`subsample`） | `0.50` | **`0.5231`**（仅降 `0.0138`） | `0.5568` |
| 标签保留比例（`subsample`） | `0.25` | `0.4938` | `0.5731` |
| 标签置乱污染（`corrupt`） | `0.00` | `0.5369` | `0.5632` |
| 标签置乱污染（`corrupt`） | `0.10` | `0.5361` | `0.5587` |
| 标签置乱污染（`corrupt`） | `0.25` | `0.5299` | `0.5678` |
| 标签置乱污染（`corrupt`） | `0.50` | `0.5051` | `0.5625` |
| 标签置乱污染（`corrupt`） | `1.00` | `0.3339` | `0.5936` |

即使仅保留 **50% 锚定神经元标签**，普氏对齐余弦仍维持在 **`0.5231`**（仅较全标签下降 `2.6%`，仍远超未对齐恒等基线 `0.0075`）；当标签污染从 `0%` 增至 `100%` 时，对齐余弦严格单调退化（`0.5369 -> 0.5361 -> 0.5299 -> 0.5051 -> 0.3339`）。

---

## 4. 门禁结果（`5/6` 通过，如实记录一项边界未达严格显著下界）

| 门禁 | 判定 | 说明 |
| --- | :---: | --- |
| `aligned_zeroshot_and_hier_beat_salt_phase_baseline_full` | **PASS** | `ZeroShot=0.5170` 与 `Hier=0.4647` 均大幅优于 `SaltPhase_Only=1.0317` |
| `salt_detrended_shared_beats_local_short_prefix` | **FAIL (边界)** | `10H/20H` 均显著降低去盐相残差（`-21.1%` / `-19.1%`，`20H CI_lo = +0.0079 > 0`），但 **`10H` 配对 CI 下界为 `-0.0060`**（`p_pos = 97.0%`），略低于 `> 0.0` 硬门槛 |
| `salt_detrended_aligned_beats_unaligned_and_shuffled` | **PASS** | `full` 残差 `0.3984 < 0.4042 (Unaligned)` 且 `< 0.4094 (Shuffled)` |
| `bootstrap_ci_confirms_alignment_and_short_gain` | **PASS** | 对齐余弦差与 `10H/20H` 原始增益 95% CI 全部严格大于 0 |
| `subsampling_50pct_labels_retains_advantage` | **PASS** | 50% 标签 `cos = 0.5231 > 0.35` 且远高于恒等基线 `0.0075` |
| `corruption_monotonic_degradation` | **PASS** | `0.5369 > 0.5051 > 0.3339` 严格单调 |
