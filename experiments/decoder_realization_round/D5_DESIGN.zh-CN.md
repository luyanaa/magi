# D5 冻结设计：Autonomous Slow-Fast Realization（随机闭环自主生成实现）

_阶段 II（`MAGI-D`）第五张正式实验卡（与 `D3` 并行推进）；直接针对 [`D0_RESULTS.zh-CN.md`](D0_RESULTS.zh-CN.md) v2 暴露的确定性展开方差塌缩问题与 [`D2_RESULTS.zh-CN.md`](D2_RESULTS.zh-CN.md) v2 Track B 揭示的跨队列慢漂移机制分歧，构建完全无观测同化（`Simulate` 模式）的随机自主闭合生成器。_

---

## 一、 立项动机（来自 D0 v2 与 D2 v2 Track B 的直接定量缺口）

1. **确定性均值展开导致方差塌缩与自相关/空间相关溃败**：
   [`D0_RESULTS.zh-CN.md`](D0_RESULTS.zh-CN.md) v2 显示，虽然当前 `SlowFastLinearMacro` 确定性 `VAR(2)` 展开的半群组合误差为 `0.0`，但 60s（12 宏步）开环预测方差迅速衰减至接近 0（**`var_drift_ratio = 0.0015–0.0056`**），导致 3 项自主闭合门禁全部未通过：`ACF_MSE = 0.0838` vs `Oracle = 0.0414`（`2.02x`）、`Corr_MSE = 0.6548` vs `0.1482`（`4.42x`）。原因很明确：纯确定性多步均值会平滑收敛到不动点，无法产生维持平稳二阶统计量所需的过程创新涨落。
2. **单一固定的正交慢锚规则无法跨越不同漂移机制**：
   [`D2_RESULTS.zh-CN.md`](D2_RESULTS.zh-CN.md) v2 Track B（严格零未来观测 `W_46` 6H 开环）发现了明确的双极分歧：
   * **`HF_Venkatachalam2024`** 存在非平稳随机游走型慢漂移：`PersistAnchor`（`MSE=0.7658, R2=+0.5924`）大幅领先 `OUAnchor`（`1.2964, R2=+0.3102`）与 `D2-0`（`6.2456, R2=-2.4134`）；
   * **`Toyoshima_Benchmark5`** 与 **`RawRandi_clean14`（中位数）** 存在平稳回撤型波动：`OUAnchor`（`Toyoshima MSE=0.8268`；`RawRandi` 中位 `MSE=1.6329, R2=+0.0670`）反超 `PersistAnchor`（`1.0165` / 中位 `1.8610, R2=-0.0765`）。
   因此 D5 必须由 **`final.cal` 开环多步误差因果自适应选择慢锚持久化收缩率**，而非在所有数据集上硬编码单一 `persist=True/False`。

---

## 二、 冻结数学形式（全显式状态随机自主生成实现）

### 2.1 显式完整 Markov 生成状态 $Z_t$（零内部隐藏状态）

在 `Simulate` 模式下，[`CausalAssimilationAdapter`](../../decoder/assimilation.py)（`PlainEWMA / Bias6H / OnlineScale`）**100% 旁路**，未来每一步仅依赖当前显式状态与参数 $\theta$：

$$
Z_t = (x_t,\, x_{t-H},\, s_t,\, s_{t-H},\, o_t,\, o_{\perp, t},\, r_t,\, e_t),
$$

其中全部状态分量随时间自洽推进，满足概率半群合成律：先自主推进 $H_1$ 步到 $Z_{t+H_1}$、再以该终态推进 $H_2$ 步的轨迹分布与一次推进 $H_1+H_2$ 步一致。

### 2.2 L1 随机慢快宏观生成元（`StochasticSlowFastMacro`）

在 [`SlowFastLinearMacro`](../../decoder/macro_dynamics.py) 的双路 `VAR(2)` 骨架基础上升级为随机过程：

1. **快宏观创新与慢宏观漂移（仅在 `final.fit` 拟合）**：
   * 拟合 `x` 与 `s` 两路 `VAR(2)` 参数 $(A_1, A_2, b)$ 并计算 `fit` 残差协方差 $\Sigma_{\text{raw}}, \Sigma_{\text{fast}}$（加 Cholesky/特征值下限保护）；
   * 宏观慢工作点 $o_t$ 在自主模式下不再强迫永久冻结为常数 $o_u$，而使用在 `fit` 估计的阻尼 AR(1) 漂移 $o_{t+H} = \mu_o + \Phi_o(o_t - \mu_o) + \eta_{o,t}$（$\eta_{o,t}\sim\mathcal N(0,\Sigma_o)$，且受 `cal` 收缩控制）；
   * 联合 `Alpha` 混合路径的宏观随机步在 `final.cal` 上用多步 `W_46` 集合 **`ES_norm` + 集合 `var_drift_ratio`** 校准宏观过程噪声温度标度 $\tau_{\text{macro}} \in \{0.25, 0.5, 0.75, 1.0, 1.25, 1.5\}$。
2. **物理真实宏步间子步插值（`OU / Brownian-Bridge` 子步）**：
   * 修复 `d0_spontaneous_world.py` 中直接用直线插值导致的 `PSD/ACF` 高频平滑失真：在已生成的相邻宏节点 $s_{t+kH}, s_{t+(k+1)H}$ 之间按帧分辨率 $\Delta t$ 注入条件 Brownian-bridge / OU 帧级桥接涨落（保持端点精确吻合且维持帧间正确的一阶创新谱）。

### 2.3 L2 自适应正交慢锚动力学（`AdaptiveOrthogonalAnchor`）

在因果滤波器估计出 $\hat\phi_{\text{fit}, c} \in [0, \phi_{\text{clip}}]$ 与创新标准差 $\hat\sigma_{\perp, c}$ 后，定义由收缩系数 $\lambda_{\text{shrink}} \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ 参数化的帧级自主演化：

$$
\phi_{\perp, c}(\lambda) = 1.0 - \lambda_{\text{shrink}}\left(1.0 - \hat\phi_{\text{fit}, c}\right),\qquad
o_{\perp, t+1} = \mu_\perp + \operatorname{diag}\!\left(\phi_\perp(\lambda)\right)(o_{\perp, t} - \mu_\perp) + \sqrt{\tau_\perp}\,\xi_t,
$$

* $\lambda_{\text{shrink}} = 0.0$ 退化为随机游走持久化（匹配 `Venkatachalam`），$\lambda_{\text{shrink}} = 1.0$ 为纯 `fit` 均值回归 OU（匹配 `Toyoshima` 与多数 `RawRandi`）。
* **严格因果选择**：$\lambda_{\text{shrink}}$（及可选低秩慢锚创新秩 $R_\perp \in \{0, 4, 8\}$、噪声温度 $\tau_\perp$）**仅在 `final.cal` 的开环 `W_46` 验证窗上按均值 `MSE` 与集合方差比选择**，绝不触碰 `final.test`。
* 可选空间耦合漂移创新：$\xi_t = B_\perp \zeta_t + d_\perp \odot \varepsilon_t$，在 `D5-C` 臂检验跨通道长程慢漂移协方差对 `Corr_MSE` 的维持效果。

### 2.4 L3 帧级钙报告与显式观测残差递推

* 帧级子步 $(x_t, s_t, o_t)$ 实时喂入 `StatefulCalciumDecoder` 推进 $r_t = \gamma \odot r_{t-1} + (1 - \gamma) \odot a_t$（继承 `D1-F / D2` 验证的帧级 $\Delta t$ 约束）；
* 观测残差 $e_t$ 沿用 `D2-A` 校准的逐通道 `ar1_phi` + 低秩空间创新，自主启动时刻使用 $e_u = y_{\text{std}, u} - (r_u + o_{\perp, u})$ 作为精确初始历史，并向后递推生成样本轨迹 $y_t^{(m)} = r_t^{(m)} + o_{\perp, t}^{(m)} + e_t^{(m)}$。

---

## 三、 比较臂设计（全部严格零未来观测展开）

| 臂 | 宏观骨架 | 慢锚动力学 | 过程与观测采样 | 消融/检验用途 |
|---|---|---|---|---|
| **`D5-0_DetMean_OU`** | 确定性 `VAR(2)` | 固定 `fit` OU（`λ=1`） | 仅均值展开（或仅末端加静噪） | 复现 D0 v2 / D2 Track B 均值塌缩基准 |
| **`D5-A_DetMean_AdaptiveAnchor`** | 确定性 `VAR(2)` | `cal` 自适应 $\lambda_{\text{shrink}}$ | 确定性均值 + 锚均值递推 | 隔离自适应慢锚对中程 `W_46 MSE/R2` 的独立增益 |
| **`D5-B_StochMacro_AdaptiveAnchor`** **(主臂)** | **随机 `VAR(2)` + 桥接子步** | **`cal` 自适应 $\lambda_{\text{shrink}}$ + 噪声** | **宏观+慢锚+`D2-A` 有色残差全随机采样 ($M=16/32$)** | **阶段 II 随机自主生成实现核心候选** |
| **`D5-C_StochMacro_LowRankAnchor`** | 随机 `VAR(2)` + 桥接子步 | 自适应 $\lambda_{\text{shrink}}$ + **低秩耦合慢创新** | 同 `D5-B` + 低秩空间慢锚创新 | 检验保留长程空间慢漂移相关性的净增益（优于 `D5-B` 才采纳） |
| **外部参考** | — | — | `NaiveOriginPersist_W46`、`D2-0_AutoRollout_W46` | 与 D2 v2 Track B 无缝对齐 |

---

## 四、 双轨验证面板（中程精确预测 + 长程分布自主闭合）

### 4.1 Track 1：`D5-sim`（`D0-spontaneous` 60s 与 180s 自主闭合）

沿用 [`d0_spontaneous_world.py`](d0_spontaneous_world.py) 生成器（`C=48, d=3, dt=0.5s, T=1200`）与 `fit 50% / cal 25% / test 25%` 切分，对 **60s（12 宏步）** 与 **180s（36 宏步）** 纯自主展开（集合 $M=32$）统一计算：
1. 与 Oracle 的配对闭合指标：`ACF_MSE`、`Corr_MSE`、`PSD_MSE`、`var_drift_ratio`、`StdRatio`、`ES_norm`；
2. **双层半群一致性审计**：
   * 确定性均值模式（噪声置 0）：`semigroup_det_rel_err`（先 roll 6 步再 roll 6 步 vs 直接 roll 12 步）；
   * 随机集合模式（$M=32$）：比较第 7–12 步的一阶集合均值差（相对标准差归一）与逐帧集合方差/协方差相对误差 `semigroup_moment_rel_err`。

### 4.2 Track 2：`D5-real`（41 条 *C. elegans* 记录，Fold 2）

在 `Toyoshima_Benchmark5`（5 条）、`HF_Venkatachalam2024`（22 条）、`RawRandi_clean14`（14 条）上执行两段严格无同化检验：
1. **中程开环 `W_46`（6H = 20–40s）**：
   * 集合均值精度：`MSE`、`R2`（对比 `NaiveOriginPersist_W46`、`D2-0`、`D5-0`、`D5-A`、`D5-B`）；
   * 集合路径分布：`ES_norm`、`Corr_MSE`、`ACF_MSE`、`PSD_MSE`、`StdRatio`、`W1`、`excess_extreme_rate`。
2. **长程自由运行（Free-Run 60s & 180s，从 `test_start` 起单起点全程零同化推进）**：
   * 检验 3 分钟无人为校正下不发散、不塌缩、保持全脑统计平稳性：`StdRatio`、`W1`、`var_drift_ratio`、`ACF_MSE`、`Corr_MSE`、`PSD_MSE`、`excess_extreme_rate`。

---

## 五、 冻结晋升门禁

1. **`D5-sim`（`D0-spontaneous` 60s & 180s 自主闭合）**：
   * **`ACF_MSE <= 1.5x Oracle`**；
   * **`Corr_MSE <= 1.5x Oracle`**；
   * **`var_drift_ratio in [0.5, 2.0]`** 且集合 `StdRatio in [0.7, 1.4]`；
   * 确定性半群相对误差 **`< 1e-6`**，随机集合一/二阶矩半群一致性误差 **`< 10%`**。
2. **`D5-real` 中程 `W_46` 跨机制均值与分布门禁**：
   * 自适应慢锚在三大队列实现自适应最优且不再出现极端机制错配：**`HF_Venkatachalam2024` `R2 >= 0.55`**、**`Toyoshima_Benchmark5` `MSE <= 0.85`**、**`RawRandi_clean14` 中位 `R2 >= 0.0`**；
   * `D5-B` 集合路径在 **`>= 75%`（$\ge 31/41$）** 记录上的 **`ES_norm`、`StdRatio` 距 1 偏差、`ACF_MSE` 与 `Corr_MSE`** 同时优于确定性 `D5-0`。
3. **`D5-real` 60–180s 自由运行稳定性门禁**：
   * `41/41` 记录全部有限（零 NaN/Inf）；
   * 各队列中位 **`StdRatio in [0.5, 1.8]`**、中位 **`var_drift_ratio in [0.5, 2.0]`**、队列均值 **`excess_extreme_rate <= 0.02`**。
4. **`D5-C` 晋升条款**：低秩耦合慢锚 `D5-C` 仅在跨队列 `W_46` 与 `Free-Run` 的 `Corr_MSE` 与 `ES_norm` 均严格优于 `D5-B` 且无稳定性退化时才晋升为主架构，否则保留简洁的 `D5-B`。

---

## 六、 规划代码与实验产物清单（本阶段仅冻结设计）

* 核心模块：`decoder/autonomous_realization.py`（`StochasticSlowFastMacro`、Brownian-bridge 子步插值、`AdaptiveOrthogonalAnchor`、`AutonomousGenerator` 统一 `Simulate` 步进器）
* 实验脚本：`experiments/decoder_realization_round/d5_autonomous_realization.py`
* 单元测试：`tests/test_magi_d_d5.py`（确定性/矩半群一致性、$\lambda_{\text{shrink}}$ 因果 cal 选择边界、零未来 `y` 访问隔离、长程自由运行有限性）
* 正式产物：`experiments/decoder_realization_round/d5_results.json`、`experiments/decoder_realization_round/D5_RESULTS.zh-CN.md`
