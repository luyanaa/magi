# D8.0：统一概率信念状态 `BeliefState` 与状态转移契约（已完成：`7/7` 契约测试通过）

_本协议与实现冻结了 MAGI-D 从“独立生成模块”转向“统一概率数字孪生”的基础状态机：`Predict`、`Simulate` 与 `Assimilate` 作为同一个概率信念状态 $b_t(X,\theta) = p(X_t,\theta\mid\mathcal F_t)$ 上的三种精确操作，共用完全同一的底层生成转移核，无任何跨块隐藏状态。_

* **核心模块**：[`decoder/belief_state.py`](../../decoder/belief_state.py)（`BeliefState` 与 `MAGIDDigitalTwin`，已在 [`decoder/__init__.py`](../../decoder/__init__.py) 导出）。
* **契约测试**：[`tests/test_d8_0_belief_state.py`](../../tests/test_d8_0_belief_state.py)（`7 passed in 0.43s`）。

---

## 一、 统一信念状态表示与分块条件高斯数学结构

利用六方程系统在逐轨迹冻结参数 $\theta^{(m)}$ 下的**分块条件线性高斯 + 空间正交**结构，[`BeliefState`](../../decoder/belief_state.py#L36-L120) 不依赖重型粒子滤波或黑盒神经网络编码器，直接维护精确解析充分统计量：

| 状态块 | 数学对象 | 维数 / 几何约束 | 动力学与同化规则 |
|---|---|---|---|
| **宏观慢快块** | `(macro_mean, macro_cov)` | $\mathbb R^{5d}$ 均值 + $5d\times 5d$ 对称半正定协方差（$d=3$ 时仅 $15\times 15$），覆盖 $[x_t, x_{t-1}, s_t, s_{t-1}, o_t]$ | 仿射高斯 $m_{k+1} = F_{\mathrm{macro}} m_k + c + \xi_k$ 精确推进，新观测到达时在子空间 $V^\top y$ 做闭式 Joseph Kalman 更新 |
| **正交慢锚与彩色残差块** | `(o_perp_mean, e_mean, channel_cov)` | $C$ 个独立通道 $2\times 2$ 对称半正定协方差（$[o_{\perp,i}, e_i]$），$o_\perp$ 严格投影在正交补 $Q_\perp = I - V V^\top$ | 帧级 $\Delta t$ 推进 $2\times 2$ 状态与协方差，观测到来时经 $H_c=[1,1]$ 与噪声 $\sigma_\nu^2$ 做逐帧 Joseph 更新并重投影至 $Q_\perp$ |
| **钙报告状态** | `(r_mean, r_var_diag)` | $\mathbb R^C$ | 沿宏步线性插值弦驱动 $\mathcal H_\psi(r_{t-1}, a_t)$ 解析传播一二阶矩与外驱线性敏感度 |
| **因果刺激滤波** | `psi` ($m_t^u$) | $\mathbb R^{C\times B}$ | 严格因果递推滞后基；零输入时零传播且精确零差 |
| **参数后验** | `theta_weights` | $\Delta^{M_\theta - 1}$ 离散单纯形（确定性时 `[1.0]`） | **Monte Carlo 轨迹全程冻结 $\theta^{(m)}$**；当存在非零刺激与 `D4` 集成时按多成员似然做贝叶斯权重更新 |

### 多速率同化节拍契约（Multi-rate Cadence）
* 宏观状态 $[x, x_{\mathrm{prev}}, s, s_{\mathrm{prev}}, o]$ 沿物理宏步 $H$ 推进；区间内部帧 $j=1\dots H$ 的 `r / o_perp / e` 通过预计算的精确仿射灵敏度矩阵 `(M0, M1, M_r0, c_r)` 直接关联区间初末宏观状态 $(m_k, m_{k+1})$。
* 当整块观测 `y_obs_block (H, C)` 到达 [`assimilate_block`](../../decoder/belief_state.py#L406-L529) 时：先利用精确跨状态协方差 $\operatorname{Cov}(m_{k+1}, V^\top y_{kH})$ 在宏观终点更新 `(macro_mean, macro_cov)` 与 `(r_mean, r_var_diag)`，再以更新后的报告期望做残差，在 `H` 帧上依次同化 `[o_perp, e]` 的 $2\times 2$ 信念状态，避免块内多速率错位。

---

## 二、 6 项 D8.0 契约门禁实测验证（全部通过）

| 契约门禁 | 测试用例 | 验证指标与结果 | 状态 |
|---|---|---|---|
| **Gate 1 · 无观测退化** | `test_d8_0_gate1_assimilate_none_matches_predict_bit_for_bit` | `assimilate_block(b, y_obs_block=None)` 逐位等于 `predict_block(b)`（`max_abs_diff = 0.0`, `log_lik = 0.0`） | **PASS** |
| **Gate 2 · 分布收敛一致性** | `test_d8_0_gate2_simulate_converges_to_predict_distribution` | `M=2400` 样本经验均值/终点 $x$ 协方差收敛至 `predict()` 解析均值与 $P_{\mathrm{macro}}$（均值相对误差 `< 0.05`，协方差相对误差 `< 0.12`） | **PASS** |
| **Gate 3 · 分段/连续等价** | `test_d8_0_gate3_segmented_vs_oneshot_exact_equivalence` | 有无刺激下分段 `2+3` 与一次性 `5` 步在 `predict` 误差 `< 1e-12`、连续 `rng` `simulate` **逐位相等 `max_abs_diff = 0.0`** | **PASS** |
| **Gate 4 · 零输入不变性** | `test_d8_0_gate4_zero_u_invariance` | `u_seq = np.zeros(...)` 与 `u_seq = None` 在 `predict` 与 `simulate` 下均为 **逐位相等 `0.0`** | **PASS** |
| **Gate 5 · 序列化无损恢复** | `test_d8_0_gate5_json_serialization_round_trip` | `to_dict() -> json.dumps -> json.loads -> from_dict()` 往返后后续 `predict` 与 `simulate` 均为 **逐位相等 `0.0`** | **PASS** |
| **Gate 6 · 轨迹冻结参数后验** | `test_d8_0_gate6_trajectory_frozen_parameter_posterior_and_assimilation` | 整条轨迹内 `epistemic_ens_indices` 严格冻结不变；在成员 3 激发观测下 `assimilate_block` 将 `theta_weights[3]` 精确提升并成为 MAP 首选 | **PASS** |
| **额外结构不变量** | `test_d8_0_assimilation_contraction_psd_and_orthogonality` | 真实同化后协方差严格对称 PSD、`tr(macro_cov)` 与 `tr(channel_cov)` 严格收缩、NIS/似然有限、正交泄漏 `< 1e-10` | **PASS** |

---

## 三、 向 Phase B（`D8.1` / `D8.2` / `D8.3`）交接

`D8.0` 已为下一阶段三项核心实验提供完整不变式底座：
* **`D8.1`（观测中断与恢复）**：直接串行调用 `assimilate_block(y)` $\to$ `assimilate_block(None)`（或 `simulate` 黑窗采样）$\to$ `assimilate_block(y)` 即可构造受控 60s 黑窗实验，零代码切换成本；
* **`D8.2`（基于 `D5.5` 的 $(Q,R)$ 原理性修复）**：`F_macro / Q_macro / Q_ch` 已独立参数化，可直接注入各向异性 `PC1/PC2/PC3` 过程噪声结构与异方差/厚尾分位校准；
* **`D8.3`（数据支持度自适应）**：可在 `BeliefState` 初始化前依据 $\rho = N_{\mathrm{eff}}/d_{\mathrm{eff}}$ 选择对应复杂度生成器并保持一致状态契约。
