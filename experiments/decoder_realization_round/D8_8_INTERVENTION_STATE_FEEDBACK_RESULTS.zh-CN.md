# D8.8：干预对宏观状态转移的因果反馈消融报告（受控 `H/on` 世界，`C23 HOLD`）

> **边界与伦理约束声明**：遵守真实神经因果干预 `C23 HOLD` 规则，本实验仅在基于 `H/on` 蒸馏生物物理先验构建的受控非线性反事实世界（[`NonlinearBiophysicalCounterfactualWorld.simulate_macro_coupled`](../../decoder/counterfactual_twin.py#L407-L470)）上开展因果反馈可识别性与特异性消融；**不声称**真实蠕虫光遗传在体宏观迁移已被证实。运行脚本 [`d8_8_intervention_state_feedback.py`](./d8_8_intervention_state_feedback.py)，耗时 `2.9s`，结果文件 [`d8_8_intervention_feedback_results.json`](./d8_8_intervention_feedback_results.json)。

---

## 1. 四点设计检验：刺激是否改变了后续宏观状态转移？

测试范式：在无刺激自发基线段拟合 PCA 与自治数字孪生后，仅依据含稀疏脉冲的因果 `fit`/`cal` 片段辨识 $O(d)$-等变标量宏观反馈耦合 $B_{\text{macro}} = g_{\text{fb}} I_d$（[`MacroFeedbackTwinWrapper`](../../decoder/counterfactual_twin.py#L472-L652)，由高驱动脉冲块筛选与 `cal` 窗岭回归收缩防过拟合组成），随后对新脉冲后第 `+2..+11` 块（并检验第 `+9..+11` 晚期块，此时直接诱发报告分量衰减至峰值 `3.32% < 5%`）执行成对反事实对比：

| 世界设定 | 评估指标 | `DecoderOnly` ($B=0$) | **`MacroFeedback_Intact`** | `MacroFeedback_Disjoint` | 真值持久漂移参考 |
| --- | --- | ---: | ---: | ---: | --- |
| **Part A：存在真实宏反馈** ($\beta=0.45$) | 刺激后宏变化 RMSE | `0.3259` | **`0.3017`** | `0.3297` | `true_post_macro_l2 = 0.4938` |
| **Part A：存在真实宏反馈** ($\beta=0.45$) | 刺激后宏变化 $R^2$ | `-2.8745` | **`-2.4602`** | `-2.9708` | `true_late_macro_l2 = 0.1690` |
| **Part A：存在真实宏反馈** ($\beta=0.45$) | 预测宏偏移均值 $L_2$ | `0.0053` | **`0.0452`** | `0.0001` | 晚期报告残余比 `0.0332` (`<0.05`) |
| **Part A：存在真实宏反馈** ($\beta=0.45$) | 全神经元 $\Delta y$ RMSE | `0.3405` | **`0.3123`** | `0.3446` | — |
| **Part B：零反馈零假说** ($\beta=0.0$) | 刺激后宏变化 RMSE | `0.0057` | **`0.0057`** | `0.0101` | `true_post_macro_l2 = 0.0109` |
| **Part B：零反馈零假说** ($\beta=0.0$) | 预测宏偏移均值 $L_2$ | `0.0053` | **`0.0053`** | `0.0001` | `max_zero_stim_diff = 0.0` |

---

## 2. 关键发现与诚实局限性诊断

1. **严格不变性与零假设特异性全部达标**：
   - `u = 0` 时与基础孪生逐比特完全一致（`max_zero_stim_diff = 0.0`）；
   - `DecoderOnly` 对内部潜变量 $x$ 的刺激后迁移严格为零（`max_dec_only_latent_shift = 0.0`），证明仅靠诱发解码器无法表达跨步长宏状态转移变化；
   - 在仅改变解码器输出、无真实宏观状态耦合的零假说世界（Part B，$\beta=0.0$）中，`cal` 窗交叉验证将 $B_{\text{macro}}$ 精确收缩回 $0$，`MacroFeedback_Intact` 与 `DecoderOnly` 指标完全重合（RMSE `0.005650 == 0.005650`，无幻觉反馈）。
2. **连接组结构与方向分离成功，但幅度恢复仍然不足**：
   - 在 Part A 中，使用真实连接组诱发方向的 `MacroFeedback_Intact` 一致优于 `DecoderOnly`（宏 RMSE `0.3017` vs `0.3259`，全通道 $\Delta y$ RMSE `0.3123` vs `0.3405`）和打乱/不连通连接组基线 `MacroFeedback_Disjoint`（`0.3297`）。
   - 然而，`macro_feedback_recovers_persistent_transition_intact` 门禁（要求 RMSE 降至基线 `<= 65%` 且 $R^2 > 0.50$）未通过（实测 $R^2 = -2.4602$，预测偏移 $L_2 = 0.0452$ 仅约为真值 `0.4938` 的十分之一）。原因在于：在自发过程噪声（$\sigma_x = 0.16$）和观测噪声存在时，稀疏单块脉冲的残差信噪比较低，高惩罚 `ridge_grid` 与标量收缩 $\text{cal}$ 门限仍保守缩小（或部分种子剪枝）了估计的 $g_{\text{fb}}$；同时当前受控世界中投影方向与观测 PCA3 正交投影之间存在未对齐增益衰减。

---

## 3. 门禁结果（`5/6` 通过）

| 门禁 | 判定 | 实测依据 |
| --- | :---: | --- |
| `zero_stimulus_bit_exact_invariance` | **PASS** | Part A/B 均 `max_zero_stim_diff == 0.0` |
| `decoder_only_zero_persistent_macro_shift` | **PASS** | `max_dec_only_latent_shift == 0.0` |
| `macro_feedback_recovers_persistent_transition_intact` | **FAIL** | `Intact` RMSE `0.3017` 虽优于 `DecoderOnly 0.3259`，未达 `<=0.65x` 且 `R2 = -2.4602` |
| `intact_connectome_beats_disjoint_feedback` | **PASS** | `Intact`（`0.3017 / R2 -2.4602`）显著优于 `Disjoint`（`0.3297 / R2 -2.9708`） |
| `null_world_specificity_no_hallucinated_feedback` | **PASS** | `beta=0.0` 时精确退化至 `0.0057 == 0.0057`，未幻觉生成宏观反馈 |
| `post_stimulus_persistence_exceeds_reporter_decay` | **PASS** | 晚期块真值漂移 `0.1690 > 0.15`，而诱发报告残余仅峰值 `0.0332 < 0.05` |
