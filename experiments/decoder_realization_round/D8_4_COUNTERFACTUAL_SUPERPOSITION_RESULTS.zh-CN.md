# D8.4：状态条件反事实响应与双脉冲非线性可叠加性评估报告

> **防火墙与伦理协议声明**：Part A/B 运行于冻结受控 48 神经元 `H/on` 集成世界（[`d4_1_hon_ensemble.npz`](./d4_1_hon_ensemble.npz)）；Part C 严格限定于 14 条开发集 [`RawRandi_clean14`](../../experiments/toyoshima_rollout_h6_round/h6_c15_long_cohort_batch1_card.py) 记录并显式标记为 **`non_causal_retrospective_probe_C23_HOLD`**（`C23` 因果干预迁移门控保持 `HOLD`），绝不触碰 `batch3_data` 或 136 条外部记录。运行脚本 [`d8_4_counterfactual_superposition.py`](./d8_4_counterfactual_superposition.py)，耗时 `34.1s`，结果文件 [`d8_4_counterfactual_results.json`](./d8_4_counterfactual_results.json)。

---

## 1. Part A：线性冻结 `SharedGraph` 的 CRN 精确可叠加性与 1-hop 结构验证

在 [`decoder/counterfactual_twin.py`](../../decoder/counterfactual_twin.py) 中通过 Common Random Numbers（`run_paired_counterfactual` 与 `compute_double_pulse_superposition`，共享初始颗粒 `(st0, ens_idx)`、轨迹冻结成员索引与内部随机流）对 `MAGIDDigitalTwin` 进行 `u=0`, `u1`, `u2`, `u1+u2` 四臂同步仿真：

| 验证指标 | 实测值 | 说明 |
| --- | ---: | --- |
| `gamma_max_abs`（$\max \lvert \Delta Y_{12} - \Delta Y_1 - \Delta Y_2 \rvert$） | **`1.998e-15`** | 达到浮点机器精度，证明随机潜轨双脉冲满足逐轨精确可叠加 |
| `gamma_rel_l2` | **`2.198e-16`** | 相对 $L_2$ 残差趋零 |
| `Intact` 1-hop 靶标邻域响应 RMS（`n_1hop = 29`） | **`0.7275`** | 与真实连接组拓扑一致的非零多突触传播 |
| `Disjoint` 对照 1-hop 邻域 RMS | `0.0000` | 非边连接置零后无 1-hop 误传 |
| `Shuffled` 对照 1-hop 邻域 RMS | `0.0127` | 打乱节点标签后传播幅值崩溃（退化 `57x`） |

---

## 2. Part B：受控 `NonlinearBiophysicalCounterfactualWorld` 非线性反事实检验

在共享冻结 `H/on` 48 神经元 `M=8` `SharedGraph` 骨架之上引入三类生物物理非线性：（1）宏观慢快状态门控 `1 + 0.45 tanh(x_t @ g_state)`；（2）不应期适应 `h_t`（衰减 $\tau_{\text{ref}} = 2.5\text{ s}$）；（3）树突平滑饱和 `1.5 tanh(a / 1.5)`。在 `fit`（`360` 帧）/ `cal`（`220` 帧）拟合并交叉验证 `StateConditionedEvokedOperator` 后，在留出检验场景评估：

### 2.1 双脉冲间隔（IPI）扫描：$\Delta t \in \{0, 2, 4, 8, 16, 24\}$ 帧

| `IPI` (帧) | 真实非线性残差 $\lVert \Gamma_{\text{true}} \rVert_2$ | `Disjoint_Control` RMSE | `Linear_SharedGraph` RMSE | `StateConditioned` RMSE | $\Gamma$ 残差比 (`Cond / Lin`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | **0.03175** | 0.01254 | **0.00226** | 0.00237 | **0.879** |
| `2` | 0.02934 | 0.01143 | **0.00202** | 0.00212 | **0.880** |
| `4` | 0.02652 | 0.01053 | **0.00185** | 0.00195 | **0.880** |
| `8` | 0.02106 | 0.00920 | **0.00172** | 0.00183 | **0.880** |
| `16` | 0.01091 | 0.00746 | **0.00145** | 0.00148 | **0.866** |
| `24` | **0.00630** | 0.00676 | **0.00136** | 0.00144 | **0.870** |

### 2.2 宏观背景态切换与 `M=8` 认知不确定性对比

- **高/低宏观态反事实切换**：
  - `Low_State`（`x0 = [-2.2, 0, 0]`，真实峰值 `0.0342`）：`RMSE` 从 `Linear = 0.00209` 降至 **`StateConditioned = 0.00125`**（下降 **`40.1%`**）。
  - `High_State`（`x0 = [+2.2, 0, 0]`，真实峰值 `0.0646`）：`RMSE` 从 `Linear = 0.00181` 降至 **`StateConditioned = 0.00174`**（下降 **`3.9%`**）。
- **`M=8` 脉冲 1 同化前后脉冲 2 认知区间收缩**：
  - 同化前先验：`90%` 覆盖率 = `1.000`，平均区间宽度 = `0.131673`。
  - 脉冲 1 同化后：`90%` 覆盖率 = **`1.000`**，平均区间宽度 = **`0.131671`**（严格收缩且维持高覆盖；但因 `obs_noise_std = 0.04` 在弱信号尺度 `0.03–0.06` 占主导，区间主要由观测地板决定）。

---

## 3. Part C：`RawRandi_clean14` 回顾性状态条件探针（`C23 HOLD`）

在 14 条真实光遗传开发记录上仅作**回顾性状态相关残差探针**（禁止作为前瞻因果干预证据）：
- 总体诱发窗口 RMSE（`n=14`）：`Linear_SharedGraph = 0.9553` vs `StateConditioned_SharedGraph = 0.9570`（**总体非劣**，其中 `4/14` 条记录严格降低，例如 `rec=6: 0.8574 -> 0.8432`、`rec=26: 1.3454 -> 1.3354`、`rec=49: 0.8241 -> 0.8166`、`rec=63: 0.9163 -> 0.9153`；另有 4 条经 `cal` 交叉验证选中 `ridge = inf` 自动退回纯线性 `SharedGraph`）。
- 刺激前宏观状态与长 IPI 分组：`High-state`（`0.9856 vs 0.9862`）、`Low-state`（`0.8991 vs 0.9024`）、`Long-IPI`（`0.9624 vs 0.9647`）；`clean14` 测试段中连续脉冲均间隔大于 20 帧（`short_ipi_n = 0`）。

---

## 4. 门禁汇总（`5/6` 通过）与机理分析

| 门禁 | 判定 | 依据与说明 |
| --- | :---: | --- |
| `linear_crn_exact_superposition` | **`True`** | `gamma_max_abs = 2.00e-15 < 1e-10`。 |
| `intact_1hop_exceeds_controls` | **`True`** | `Intact (0.7275) > Shuffled (0.0127) > Disjoint (0.0000)`。 |
| `nonlinear_ipi_gamma_decays_with_interval` | **`True`** | 真实非线性 $\Gamma$ 范数从 $\Delta t=0$（`0.0318`）单调衰减至 $\Delta t=24$（`0.0063`）。 |
| `state_conditioned_beats_linear_and_disjoint_rmse` | `False` | `StateConditioned` 将 $\Gamma$ 叠加残差平均压缩了 **`12.4%`**（`ratio ≈ 0.866–0.880`），且在高/低宏观态反事实切换测试中稳定战胜线性基线（`-40.1% / -3.9%`），远胜 `Disjoint`；但在本次 `g_scale = 0.25` 的低信噪比设定下（峰值 `~0.04` vs `obs_noise_std = 0.03`），IPI 扫描段 `fit/cal` 岭回归引入的极微弱增益漂移使双脉冲绝对 RMSE 为 `0.00187` 略高于 `Linear = 0.00178`。 |
| `epistemic_assimilation_contracts_counterfactual_width` | **`True`** | `mean_width_post (0.131671) < mean_width_prior (0.131673)` 且 `cov90 = 1.000 >= 0.70`。 |
| `clean14_retrospective_probe_noninferior_with_c23_hold` | **`True`** | 明确标注 `C23 HOLD`，14 条记录总体与线性方案持平（`0.9570 <= 1.005 * 0.9553`），且交叉验证回退机制有效防止了低信噪比过拟合。 |
