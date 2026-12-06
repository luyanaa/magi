# MAGI-D：以 Decoder 为中心的粗粒化随机神经实现架构与第二阶段总设计

_版本：v2.0（2026-12-06 定稿）；取代第一阶段 Encoder-centric 架构说明。本文综合了本仓库第一阶段全系列实证（`H6 → C0–C23`）、关联项目 `glowing-journey` Bayesian SVI（Phase 9–11）实证，以及新落盘的 **`D1`**（41 条记录 Real-State Oracle Bake-off）与 **`D0-pre`**（`c4_ep8` 谱审计 + `H/off`/`H/on` 长程自发与诱发探针）一手实验结果。_

---

## 一、 为什么彻底转向 MAGI-D？——双线交叉收敛的科学结论

### 1.1 第一阶段（Top-down `H6 / C0–C23`）与微观路线（Bottom-up `SVI Phase 9–11`）的合流

第一阶段的核心收获不是证明“复杂非线性网络或 SDE 必不可少”，恰恰相反，通过严谨的阴性对照与因果审计，两条独立路线得出了惊人一致的收束结论：

| 研究维度 | Top-down（`H6 / C0–C23`）实证结论 | Bottom-up（`SVI Phase 9–11`）实证结论 | 对 MAGI-D 的硬约束 |
|---|---|---|---|
| **核心预测结构** | 因果 Huber 慢快分解 + 线性 `VAR(2)` + `PlainEWMA` 贡献绝大部分 20–40 s 均值预测收益（`C8`, `C17`） | Pre-stim observer 携带明显预测信息；Connectome 提供优于 disjoint 的结构先验 | 保留**慢快分解 + 低维线性骨干**作归纳偏置，不重走复杂生成元老路 |
| **复杂度排雷** | `C4–C8` SDE 均值劣于零噪声混合；`C19b` 低秩非线性残差全队列阴性；`C16` 有限预算扩维退化 | Wave 3 机制扩展未过门；`ttt_c` 仅改善直接响应不改善 1-hop 传播 | 禁止无约束非线性/高维隐状态堆叠；新状态须由对照实验证明存在价值 |
| **在线适配边界** | `Bias6H_Direct` 在 4/6 外部队列反超状态键 `OrdTTT`（`C18b`） | 在线观察者主要修正局部工作点与直接激励 | 把 `PlainEWMA / Bias6H / OnlineScale` 剥离为**可选观测同化层** |
| **可辨识性与等价类** | `C23 SVD` 冻结刺激核仅 6 维可辨识行空间；`C22` 回投影残余限制因果归因 | 1-hop 功能核恢复率 `95%–98%`，而化学 $E_{\text{rev}}/g_{\max}$ 仅 `42%–43%`；递质极性与 GCaMP AUC 可反向 | 以学习**功能等价类 $[\theta]\in\Theta/\sim_{\mathcal U}$** 与状态依赖功能算子 $K_{ij}(\tau;z,c)$ 为目标 |
| **跨个体/数据集迁移** | `C23` 等变图表有小幅跨记录增益（缺动物 ID 与硬件时钟，保持探索口径） | `Randi → Toyoshima` intact 三折全输 disjoint；`unc-31` 可零样本迁移 | 图表等变性与 Connectome 均只作为受控先验，必须带匹配负对照 |

### 1.2 从“条件预测器”迈向“自主生成实现”

第一阶段冻结的参考模型 `H6-LinearSlowFast-Bias6H-OnlineScale-TargetOpto`（见 [STAGE_IV_FINAL_TECHNICAL_REPORT.zh-CN.md](../experiments/toyoshima_rollout_h6_round/STAGE_IV_FINAL_TECHNICAL_REPORT.zh-CN.md)）回答的是：
$$p(x_{t+1:t+H} \mid y_{\le t}, u)$$
其中 `PlainEWMA`、`Bias6H`、`OnlineScale` 均依赖预测起点之前**持续到达的真实观测误差**。一旦进入无持续观测的自主仿真（Autonomous Simulation），这些误差不再存在。第二阶段 **`MAGI-D`（Decoder-Centric Coarse-Grained Stochastic Neural Realization）** 的核心目标是构造能够在完整观测空间自主闭合运转的联合过程：
$$p_\theta(y_{0:T}, Z_{0:T} \mid u_{0:T}, c)$$

---

## 二、 MAGI-D 数学形式与三层架构

### 2.1 显式完整 Markov 状态 $Z_t$

彻底摒弃“1024 维自由黑盒 latent + Decoder 内部隐藏状态”的旧范式（旧版人类 EEG/fMRI `modality_decoder.py` 与 `kda_decoder.py` 已从仓库移除）。在 `MAGI-D` 中，任何能够影响未来输出或分布的记忆都必须显式纳入生成状态：
$$Z_t = (s_t, s_{t-1}, o_t, h_t, r_t, o_{\perp,t})$$

| 状态分量 | 物理/数学角色 | 初始维数与设计约束 |
|---|---|---|
| **$s_t, s_{t-1}$** | 快速宏观神经状态（`PCA3` 坐标下因果 Huber 剥离后的快偏离） | $d=3$，由低维慢快 `VAR(2)` + 条件外驱推进 |
| **$o_t$** | 宏观慢速工作点状态 | $d=3$；预测/同化时由因果 Huber/Bias6H 追踪，自主仿真时须有自身演化规律 |
| **$h_t$** | 可选正交补隐动力学 / 中尺度补偿状态 | 默认 `0`，仅在低通道或功能图对照证实净增益时开启（`d=3`） |
| **$r_t$** | 显式观测指示剂 / 钙报告动力学状态 | $C$ 维，遵循一阶低通物理先验 $\mathcal H_\psi(r_{t-1}, a_t, \Delta t)$ |
| **$o_{\perp,t}$** | 通道正交补慢漂移锚 | $C$ 维（受 `D1` 实证强触发：吸收 `PCA3` 之外的非平稳单通道基线漂移） |

### 2.2 Macro–Meso–Micro 三层生成实现与统一工作模式

```mermaid
flowchart TD
    Y0["初始观测 y_{<=t} (仅初始化/同化阶段)"] -->|"CausalPCAChart P_a = Lam^{-1/2} V^T"| Z0["显式初态 Z_0 = (s_0, s_{-1}, o_0, r_0, o_perp)"]
    U["条件输入 / 光刺激日程 u_t, 靶点 v_k = P_a e_k"] --> MAC
    CTX["个体/条件上下文 c"] --> MESO & OBS

    subgraph GEN["核心生成闭合循环 (Autonomous Step, 零隐藏状态)"]
        MAC["L1 宏观动力学: SlowFast VAR(2) + 等变刺激核 K(tau) -> (s_{t+1}, o_{t+1})"] --> MESO["L2 中尺度功能解码器: a_t = D_macro(s, o) + D_meso(h, K_ij(tau; z, c))"]
        MESO --> OBS["L3 显式观测动力学: r_{t+1} = decay*r_t + (1-decay)*a_t, y_t ~ N(r_t + o_perp, Sigma)"]
    end

    Z0 --> MAC
    OBS -->|"y_obs 到达时 (Predict / Assimilate)"| ASSIM["可选同化层: PlainEWMA + Bias6H + OnlineScale (+ C22 近端风险因子)"]
    ASSIM -->|"校正 Z_t 与预测方差尺度 (Simulate 模式完全旁路)"| MAC
```

* **`Predict` 模式**：真实观测初始化 $Z_0$，前向运行 `L1 → L2 → L3`，可按步接收延迟已落地残差进行 `Assimilate`。
* **`Simulate` 模式**：完全关闭 `Assimilate` 层，仅靠 $Z_t \to Z_{t+1}$ 自主闭环演化（无未来误差喂入）。
* **`Assimilate` 模式**：观测到达时更新状态与异方差尺度；观测中断后无缝转入 `Simulate`。

### 2.3 三类不确定性严格分离与功能连接算子

1. **全方差三分解（Epistemic / Dynamical / Observation）**：
   $$\operatorname{Var}(Y\mid\mathcal D) = \mathbb E_{\theta,Z}[\operatorname{Var}(Y\mid Z,\theta)] + \mathbb E_\theta[\operatorname{Var}_{Z\mid\theta}(\mathbb E[Y\mid Z,\theta])] + \operatorname{Var}_\theta(\mathbb E[Y\mid\theta])$$
   * **硬性约束**：个体/参数样本 $\theta^{(m)} \sim q_\varphi$ **必须在整条 rollout 轨迹 `0..T` 保持冻结**，严禁每一步重采参数（否则会把 Epistemic 不确定性伪装成过程噪声）。
   * **修补 `C22` 校准缺口**：针对 `C22` 揭示的 `W24 onset` 联合 90% 覆盖不足（`76.92%`）及 `OnlineScale AUROC < 0.5`，在同化/观测协方差尺度中显式引入**近端成熟残差范数 + 刺激日程近端激活因子**（已在 [decoder/assimilation.py](../decoder/assimilation.py) 预留 `event_risk_weight` 接口）。
2. **状态依赖功能算子 $K_{ij}(\tau; z, c)$**：
   不在微观参数未辨识时硬编码 `ACh=+1, GABA=-1`，而是将 `SVI` 仅作为弱先验或功能响应教师（$\lambda_{\text{SVI}}=0$ 为强制对照），学习状态条件局部响应核 $K_{ij}(\tau; z, c) = \partial \mathbb E[y_i(t+\tau)] / \partial u_j(t)|_{z,c}$。

---

## 三、 新 `decoder/` 包工程实现映射

已直接删除旧版人类中心模块（`decoder/modality_decoder.py`、`decoder/kda_decoder.py`），在 [decoder/](../decoder/__init__.py) 建立轻量化原生 `MAGI-D` 实现：

| 模块文件 | 核心类 / 函数 | 对应架构职责 |
|---|---|---|
| [decoder/state.py](../decoder/state.py) | `RealizationState`, `ObservationDistribution`, `woodbury_gaussian_log_prob` | 显式完整状态 `Z_t`（含 `r`, `o_perp`, `kda_mem`）与精确 Woodbury + AR(1) 高斯似然/采样 |
| [decoder/chart.py](../decoder/chart.py) | `CausalPCAChart`, `CausalHuberDecomposer` | 仅拟合前缀的 $O(d)$ 等变白化图表与零前视因果 Huber 慢快分解 |
| [decoder/macro_dynamics.py](../decoder/macro_dynamics.py) | `SlowFastLinearMacro`, `EquivariantTargetOptoKernel` | 确定性双路 `VAR(2)` 骨干与严格区分 target-lag / origin-lag 的等变刺激核 |
| [decoder/dynamical_decoder.py](../decoder/dynamical_decoder.py) | `PCAInverseDecoder`, `RidgeLinearDecoder`, `IndependentGaussianDecoder`, `LowRankColoredDecoder`, `StatefulCalciumDecoder` | `D1-A..E` 全脑生成解码器家族；`StatefulCalciumDecoder` 显式维护一步递推 `r_t` 状态 |
| [decoder/assimilation.py](../decoder/assimilation.py) | `AssimilationConfig`, `CausalAssimilationAdapter` | 可选 `PlainEWMA`、`Bias6H`、`OnlineScale` + 近端事件风险门（`Simulate` 模式旁路） |

---

## 四、 已执行的阶段 II 首轮实证基线（`D1` 与 `D0-pre`）

### 4.1 `D1`（Real-State Whole-Brain Decoder Oracle Bake-off，`41/41` 记录）

完整设计见 [D1_DESIGN.zh-CN.md](../experiments/decoder_realization_round/D1_DESIGN.zh-CN.md)，详细报告见 [D1_RESULTS.zh-CN.md](../experiments/decoder_realization_round/D1_RESULTS.zh-CN.md)（协议锁 `4e391b53078df936`）。关键定量结论：

| 队列 (`n`, `mean_C`, `EV`) | `D1-A PCAInv` `MSE` / `ACF_MSE` | `D1-D LowRankAR1` `MSE` / `NLL/ch` / `ACF_MSE` | `D1-E StatefulCa` `MSE` / `NLL/ch` / `ACF_MSE` | `D1-F` `W_46` `Oracle_E → Rollout_E` `MSE` |
|---|---|---|---|---|
| **`Toyoshima_Benchmark5`** (`5`, `67.6`, `0.397`) | `0.6265` / `0.2181` | `0.6501` / `0.4970` / `0.0532` | `0.6641` *(med `0.5354`, 4/5)* / **`0.4946`** / **`0.0528`** | `0.6744 → 1.2031` *(`Rollout_D=0.8374`)* |
| **`HF_Venkatachalam2024`** (`22`, `187.3`, `0.571`) | `6.1666` / `0.4906` | `6.5599` / `-1.2480` / `0.0070` | **`6.1379`** *(20/22)* / **`-1.2683`** / **`0.0066`** | `6.1820 → 6.2411` *(<1% gap)* |
| **`RawRandi_clean14`** (`14`, `116.9`, `0.362`) | `8.7865` / `0.2746` | `8.7516` / `1.2204` / **`0.0372`** | **`8.6694`** *(10/14)* / **`1.2171`** / `0.0377` | `8.7021 → 8.9562` *(+2.9% gap)* |

* **三大实证判决**：
  1. **瓶颈定位**：在高维队列（`Venkatachalam` `MSE=6.14, R2=-2.20`、`RawRandi` `MSE=8.67, R2=-0.14`）上，**即便使用真实 `PCA3` 轨迹（Oracle），全通道误差仍占主导**，而自主 6H 展开仅增加 `<1%–2.9%`。这证明全脑解码的首要瓶颈是 **`PCA3` 正交补上的非平稳单通道基线漂移（$o_{\perp,t}$）与未解释中尺度方差**。
  2. **显式报告状态 $r_t$ 有效**：`D1-E StatefulCalcium` 在 `Venkatachalam`（`20/22`）与 `RawRandi`（`10/14`）上稳定胜过静态线性 + 后置 AR(1)，但须在帧级/子步时间尺度运行（避免 `D1-F` 中直接以 `H*dt` 粗步更新 $r_t$）。
  3. **时空联合残差需求**：对角通道级 AR(1)（`D1-D`）将 `ACF_MSE` 与 `NLL/ch` 在 `41/41` 记录上大幅压低，但使零滞后 `Corr_MSE` 略升，提示 `D2` 应引入空间耦合有色过程而非对角白化。

### 4.2 `D0-pre`（`c4_ep8` 谱审计 + `H/off` / `H/on` 长程探针）

详细审计见 [D0_PRE_STABILITY_AUDIT.zh-CN.md](../experiments/decoder_realization_round/D0_PRE_STABILITY_AUDIT.zh-CN.md)。实测显示：
1. **生物物理骨架强阻尼**：`c4_ep8` 15 模型平均雅可比 `J_rest_mean` / `J_high_mean` 的 `300/300` 个特征值实部全部严格为负（$\max\operatorname{Re}\lambda = -3.846$ / $-3.785$，最慢时间常数仅 **`0.260 s`**），`predicted_kernel_auc_mean` 有效秩 **`222.37`**。
2. **无噪声自发演化塌缩**：在 $u_t=0$ 且无 `latent_ssm` 过程噪声时，`H/off` 与 `H/on` 在 `300s`/`900s` 内方差衰减比均为 `1.56e-7 ~ 2.43e-6`（完全收敛至静息不动点），只有注入 `latent_ssm` 随机游走才维持 `0.516–1.133` 的持续方差。
3. **跨尺度记忆分离实证**：在 `H/off` 诱发滚动中，`lag_1 / lag_5 / lag_10 / lag_20` ACF 从膜电位 $V(t)$（`0.835 → 0.562 → 0.372 → 0.113`）经胞内钙 $Ca(t)$（`0.994 → 0.898 → 0.710 → 0.384`）显著拉长，直接解释了 `D1-E` 为什么只加一阶报告状态 $r_t$ 就能压低全脑误差。
4. **裁决**：冻结的 [`D0_DESIGN.zh-CN.md`](../experiments/decoder_realization_round/D0_DESIGN.zh-CN.md) 强制将 `D0` 拆分为 **`D0-evoked`（SVI 生物物理诱发粗粒化）** 与 **`D0-spontaneous`（可控慢快 + GCaMP 合成真值）** 双轨。

### 4.3 `D2`（Orthogonal Slow Anchor & Coupled Residual，v2 审计纠偏版）

完整结果见 [`D2_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D2_RESULTS.zh-CN.md)（协议锁 `f7ae26bf…`）。v2 明确拆分为两类信息集与一组严格 pre-test 校验：

* **Track A（1 步全通道滤波，与 `NaiveLag1` / `PCA3+Lag1Perp` 同场对比）**：
  * `D2-A`（`MSE`: `Toyoshima 0.2716 / Venkat 0.2351 / RawRandi 1.9604`）在 1 步 `MSE` 上因 $\tau=2\text{ s}$ 滞后劣于 `PCA3+Lag1Perp`（`0.1969 / 0.0097 / 0.1091`），但在 `Toyoshima`（`0.4392 vs 0.5204`）与 `Venkatachalam`（`-1.5633 vs -1.5372`）的 1 步 `NLL/ch` 及 `ACF_MSE` 上更优。
  * 修复 `FactorStateSpaceDistribution` 缺逐通道 `ar1_phi` 后，**`D2-B` 与 `D2-A` 基本打平**（`Venkat NLL/ch = -1.5651` 略优于 `D2-A` `-1.5633`，19/22 胜；`Toyoshima 0.4435 vs 0.4392`）；净收益有限，仍选用轻量化 `D2-A` 作观测层基线。
* **Track B（`W_46` 6H 零未来观测开环展开）**：
  * 在原点 `u` 后彻底切断 $y$ 输入的开环下，`Venkatachalam` `D2-A_AutoRollout_PersistAnchor` 取得 **`MSE=0.7658 / R2=+0.5924 / Corr_MSE=0.0222`**，消除 `D2-0`（`6.2456 / -2.4134`）的负 $R^2$ 并优于原点持久化 `NaiveOriginPersist_W46`（`0.9008 / +0.5231`）；而在基线更平稳的 `Toyoshima` 与多数 `RawRandi` 记录（中位）上，`OUAnchor`（`0.8268` / 中位 `1.6329, R2=+0.0670`）优于 `PersistAnchor`（`1.0165` / 中位 `1.8610`）。
* **C22 W24 onset 严格 pre-test 校验（阴性结果）**：
  * 排除测试期重叠的 `stream_origins` 后（每条记录中位数 `121` 个 pre-test 样本），`event_scale` 在 `onset_kept` 上仅达 `joint90 = 0.6596 / 0.6637`（加固定先验 `b2=0.25` 为 `0.7710 / 0.7701`），未进 `85–95%` 目标带且 `NLL`（`7.22 / 6.95`）全面差于原 `OnlineScale`（`6.48 / 6.29`，`joint90=0.768 / 0.772`），`AUROC < 0.5`。C22 校准缺口仍未解决。

### 4.4 `D0`（双轨合成基准，v2 审计纠偏版）

完整结果见 [`D0_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D0_RESULTS.zh-CN.md)（协议锁 `6a4d349a…`）。14 项门禁 **8/14 通过**：

* **通过（8/14）**：干净子世界实际 `StatefulCalciumDecoder` 恢复 `τ_c` 中位误差 **`4.1%`**（完整含正交漂移世界为 `79.0%`）；三层嵌套 ANOVA 方差分解在 `0.5x/1x/2x` 全部严格单调且交叉不变（`<1e-9`）；半群组合误差 **`0.0`（`<10%`）**；`D0-evoked` World A `ΔACF` 覆盖 `V→Ca→Y` gap 的 **`71.0%`**（`>=50%`）；`intact kernel corr = 0.910 > 0.5`；World C/D epistemic 方差非退化；全轨迹有限。
* **未通过（6/14）**：
  1. `D0-spontaneous` 60s 确定性均值自主闭合：`rollout_persist ACF_MSE = 0.0838`（oracle `0.0414`）、`Corr_MSE = 0.6548`（`0.1482`），因均值展开方差快速塌缩（`var_drift_ratio = 0.0015`）——**直接要求 D5 引入自主动力学过程噪声采样与 $\phi_\perp$ 慢锚闭合**。
  2. `D0-evoked` 1-hop 空间定位：修正多靶脉冲覆盖测试窗后 World C 不再发散（`R2 = -2.619, std_ratio = 1.321`），同时对照显示 SVI 生物物理真值自身具有 **`true_target/off = 11.064`** 的 11 倍靶点对比度，而 3D PCA 解码器将其压平为 **`0.536`**（且在严格留出测试脉冲上相关降至 `0.229`）——**为 D3 功能图算子 $K_{ij}(\tau; z, c)$ 提供决定性立项依据**。

### 4.5 D3（Functional Graph Decoder，已完成：`7/8` 门禁）

* **代码实现**：[`decoder/functional_graph.py`](../decoder/functional_graph.py)、[`d3_functional_graph_decoder.py`](../experiments/decoder_realization_round/d3_functional_graph_decoder.py)、[`D3_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D3_RESULTS.zh-CN.md)。严格隔离 SVI 后验权重读取与硬编码极性，零值屏蔽空白/重复标签，并执行 `Intact / Disjoint / DegreeMatched / DataDriven` 配对对照。
* **合成闭环**：
  * `repeated_target_hoff`：`D3-0` `dirMSE = 5.4056` $\to$ `D3-A` `0.3444`（`dir/off = 116.03`）；加入解剖约束有向图后，`D3-C1_SignedConnectomeGraph__Intact` 将 1-hop MSE 从 `0.04345` 降至 **`0.02996`**（相对 `ZeroGraph` `-31.0%`，`hop1Corr = 0.704`），显著优于 `Disjoint`（`0.04345`）、`DegreeMatched`（`0.04306`）与 `D3-D_DataDrivenGraph`（`0.04005`）；状态依赖扩展 `D3-C2` 仅 `0.02995`，未采纳。
  * `repeated_target_hon`：`D3-C1 Intact` `hop1MSE = 0.18920`（`hop1Corr = 0.633`），同样优于 `ZeroGraph / Disjoint`（`0.21508`）、`DegreeMatched`（`0.20689`）与 `D3-D`（`0.20937`）。
  * `unseen_target_hoff`：`D3-0` `dirMSE = 22.6827` $\to$ `D3-A` `12.7903`（`dir/off = 39.18`）；共享图算子 `D3-B_SharedGraph__Intact` 在未见靶点上保持泛化（`hop1MSE = 0.46170`, `hop1Corr = 0.403` vs `Disjoint 0.47093 / 0.362`）。
* **真实光遗传（`RawRandi_top26`，26/26 eligible）**：`D3-A` 在 `24/26`（`92.3%`）记录上直接刺激 MSE 优于 `D3-0`（`3.1326 vs 3.2880`，`dir/off = 2.459 vs 1.214`）；`D3-B_SharedGraph__Intact` 取得最低 `hop1MSE = 1.1034`（优于 `ZeroGraph / Disjoint 1.1135` 与 `DegreeMatched 1.1111`），而逐边独立 `D3-C1 / D3-C2` 在稀疏单脉冲边缘上过拟合（`1.1198 / 1.1681`），因此唯一未通过 `real_hop1_intact_beats_disjoint_and_degreematched` 门禁。结论：**`D3-A` + `D3-C1`（合成/高覆盖靶点）与 `D3-B`（真实稀疏脉冲跨靶共享）成为诱发因果基线**。

### 4.6 D5（Autonomous Slow-Fast Realization，已完成：`17/21` 门禁；`D5-B` 选定）

* **代码实现**：[`decoder/autonomous_realization.py`](../decoder/autonomous_realization.py)、[`d5_autonomous_realization.py`](../experiments/decoder_realization_round/d5_autonomous_realization.py)、[`D5_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D5_RESULTS.zh-CN.md)。实现零观测 `Simulate` 模式下的随机宏观生成元 `StochasticSlowFastMacro` 与自适应正交慢锚 `AdaptiveOrthogonalAnchor`（记录级 `lambda_shrink` 混合 OU 回归与持续漂移）。
* **合成多尺度闭环（60s / 180s）**：`D5-B_StochMacro_AdaptiveAnchor` 通过全部 8 项长程轨迹闭合门禁：`60s` `ACF_MSE = 0.0401`（Oracle `0.0471`）、`Corr_MSE = 0.0753`（Oracle `0.0864`）、`StdRatio = 1.047`、`VDR = 1.031`；`180s` `ACF_MSE = 0.0261`（Oracle `0.0366`）、`Corr_MSE = 0.0448`（Oracle `0.0938`）、`StdRatio = 1.119`、`VDR = 0.995`；确定性均值半群相对误差 `0.0`，`M = 64` 随机二阶矩相对误差 `std_rel_error = 0.1040`（仅微弱未达 `< 0.10`）。
* **全队列真实自主闭环（`41/41` 记录）**：自适应锚在 `Toyoshima` 与 `RawRandi` 收敛于 OU（中位 `lambda_shrink = 1.00`），而在 `HF_Venkatachalam2024` 移向持续漂移（中位 `lambda_shrink = 0.50`），`W_46` 零观测 `R2` 从 `D5-0 = 0.2976` 升至 `D5-B = 0.4878`（中位 `0.5224`；未及 `0.55` 门禁）。在 `W_46` 上，`D5-B` 于 `41/41`（`100%`）记录的 `ES_norm`、`ACF_MSE` 与 `Corr_MSE` 全部击败确定性均值 `D5-0`，在 `|StdRatio - 1|` 上击败 `23/41`（`Toyoshima 5/5`, `RawRandi 14/14`, `Venkatachalam 4/22`）。`180s` 完全自主自由运行中 `41/41` 全部有限，各队列中位 `StdRatio = 1.109 / 0.988 / 0.820`、`VDR = 0.982 / 0.910 / 0.951`、`excess_ext <= 0`（而 `D5-0` 方差塌缩至 `StdRatio 0.167–0.407`, `VDR 0.004–0.062`）。`D5-C`（C22 状态方差缩放）与 `D5-B` 差异 `< 0.5%`，故**正式选定 `D5-B`**。

### 4.7 D4（Bayesian Functional Distillation，已完成：`10/12` 门禁；`D4-B / D4-R3 / D4-X2` 选定）

* **代码实现**：[`decoder/bayesian_distillation.py`](../decoder/bayesian_distillation.py)、[`d4_bayesian_distillation.py`](../experiments/decoder_realization_round/d4_bayesian_distillation.py)、[`D4_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D4_RESULTS.zh-CN.md)。严格执行纯功能输入–输出蒸馏（零 SVI 权重/雅可比读取）、逐轨迹参数冻结与共享正值 `g_scale > 0`。
* **合成蒸馏闭环（7/8 门禁）**：$M=8$ 冻结蒸馏学生前向耗时 `81.03 ms`（相对 SVI `2162.61 ms` 加速 **`26.69x`**）；零样本未见单靶 + 双靶叠加 `D4-B_FrozenEnsemble_ZeroShot` 在 `seed42_heldout` 与 `seed43_cross_seed` 均严格胜过 `NoOpto / Disjoint / Shuffled / SignFlip`（`hop1MSE = 0.00355 / 0.00474`, `h1Corr = 0.8138 / 0.7934`），保留相关 Epistemic 扩展（Spearman $r = 0.5805$）并大幅优于 `D4-A_MeanTeacher`（`ES 0.3538 vs 0.4113`）与每步重采反例（`acfMSE 0.00911 vs 0.09347`）；`H/on` 三重 ANOVA 残差 `0.00e+00`。稀疏单脉冲下 `D4-C` 虽改进并击败全负对照但未及 `-15%` 门限（`-3.6%`）。
* **真实光遗传与跨协议验证**：`RawRandi_top26` 上 `D4-R2` 胜/平 `D3-C1` 达 `80.8%`（`1.1154 vs 1.1198`），未见子集（`n=8`）胜出 `87.5%` 且击败全部负对照；全集下仅因无共享底座未胜 `Disjoint/Shuffled`，而组合共享图基的 **`D4-R3_SharedPlusSVIPrior`** 取得全集 `1.1056` / 未见 `1.1063`（同时击败 `D3-C1` 与全负对照）。跨协议队列（`Toyoshima` / `RawRandi_clean14` / 无标签 `Venkatachalam`）经 `D4-X2_Gated_Bayesian_Transfer` 实现精确零负迁移。

---

## 五、 第二阶段（`D0–D8`）冻结路线图与跨物种缩放规划

### 5.1 实验路线图（独立于 `experiments/decoder_realization_round/` 推进）

| 实验卡 | 名称 | 核心验证问题与晋升门禁 | 当前状态 |
|---|---|---|---|
| **`D0-pre`** | SVI 稳定性与谱审计 | 验证 `c4_ep8`/`H/off` 自发衰减与 `V→Ca→Y` 记忆层级 | **已完成** |
| **`D0`** | Controlled Coarse-Graining Benchmark | 分 `D0-evoked` + `D0-spontaneous` 四世界（A–D）验证三类不确定性与 $\tau_c$ 辨识 | **已完成（v2：8/14 门禁）** |
| **`D1`** | Real-State Whole-Brain Oracle Bake-off | 41 记录确立 `StatefulCalcium` 增益与正交漂移主导瓶颈 | **已完成** |
| **`D2`** | Orthogonal Slow Anchor & Coupled Residual | 分 Track A（1 步滤波）与 Track B（`W_46` 6H 零观测开环）；加入 `o⊥` 消除 `Venkatachalam` 负 $R^2$；严格 pre-test `C22` 事件缩放未达标 | **已完成（v2 纠偏）；`D2-A` 选定；`C22` 阴性** |
| **`D3`** | Functional Graph Decoder | 引入有向功能图算子 $K_{ij}(\tau; c)$ 与共享结构基，配对 `intact / disjoint / degree-matched / data-driven` 对照（[`D3_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D3_RESULTS.zh-CN.md)） | **已完成（7/8 门禁）；`D3-A/C1(sim)/B(real)` 选定** |
| **`D4`** | Bayesian Functional Distillation | 纯功能输入–输出蒸馏 $M=8$ 轨迹冻结集成（26.69x 加速）；必设 $\lambda_{\text{SVI}}=0$ 与同/跨协议隔离（[`D4_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D4_RESULTS.zh-CN.md)） | **已完成（10/12 门禁）；`D4-B / D4-R3 / D4-X2` 选定** |
| **`D5`** | Autonomous Slow-Fast Realization | 零观测 `Simulate` 模式随机宏观生成元 + 桥接子步 + 自适应 $\phi_\perp$ 慢锚（[`D5_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D5_RESULTS.zh-CN.md)） | **已完成（17/21 门禁）；`D5-B` 选定** |
| **`Batch 1`** | `D5.1 / D5.2 / D4.1 / D4.2` | 强随机基线与路径校准、蒸馏方差恢复至 `0.78×–1.57×` 与同 `SharedGraph` 底座 `SVI` 消融（[`CONSOLIDATION_BATCH1_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/CONSOLIDATION_BATCH1_RESULTS.zh-CN.md)） | **已完成（`v2` 起点对齐刷新）** |
| **`D5.3`** | Integrated MAGI-D | 六方程自发+诱发统一生成器 `IntegratedMAGIDGenerator` 兼容性、方差预算隔离与 `26/26` 脉冲 180s 稳定性（[`CONSOLIDATION_BATCH2_D5_3_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/CONSOLIDATION_BATCH2_D5_3_RESULTS.zh-CN.md)） | **已完成（`8/10` 门禁）** |
| **`D5.4`** | Independent Replication | 开发／外部三折三种子，按来源与真实长跑支持报告；外部 ES 非劣，Venkat 方差与紧凑轨联合覆盖未达标（[结果](../experiments/decoder_realization_round/D5_4_RESULTS.zh-CN.md)） | **已完成（6/8）；保留 `D5-B` 默认** |
| **`D6-pre`** | Full-state History Admission | 完整状态条件下，外部 `W_46` 与有真值的 180s 自由运行必须同时取得跨记录正增益（[裁决](../experiments/decoder_realization_round/D6_PRE_RESULTS.zh-CN.md)） | **已完成：`NO_GO`** |
| **`D6`** | Optional Latent Memory & Causal KDA | 不进入 `h_t` / `kda_mem` 隐状态记忆开发 | **本轮终止** |
| **`D5.5`** | Covariance Geometry Audit | 仅在 41 条开发记录上诊断 9D 广义特征谱、均值偏置、跨时域协方差与重尾性，为 `D8.2` 提供先验结构（防外部集二次泄露） | **Phase A 进行中** |
| **`D7-pre`** | Identity & Clock Provenance Audit | 分拆审计动物身份、神经元标签与硬件时钟：明确非干预 vs 干预跨动物任务的可行性门控 | **Phase A 进行中** |
| **`D7`** | Equivariant Multi-Animal Generator | 跨动物共享动力学、等变图表对齐（`D7.1 / D7.2`），确认性干预迁移仍受 `C23` 门控 | **按 `D7-pre` 门控分层解锁** |
| **`D8`** | Unified Belief State Digital Twin | 从 `D8.0` 统一概率状态 $b_t(X,\theta)$ 出发，分 `D8.0–D8.5` 推进同化恢复、原理性方差预算、支持度自适应、状态条件干预与系统同步 | **下一阶段主线（Phase A–C）** |

Batch 3 后的研究重点转向以 **`D8` 统一概率数字孪生（Belief State Dynamics）**为主线、`D5.5` 方差几何诊断与 `D7-pre` 分拆式 provenance 审计前置护航的新阶段；`D6` 保持暂停。

### 5.2 统一 8 维评价面板与跨物种扩展接口

所有 `D0–D8` 实验统一按以下 8 维（并在各自严格切分 `fit/cal/test` 内）评估：**Observation**（`MSE`, `R2`, `NLL/ch`, `ES_norm`）、**Marginal**（`StdRatio`, `Wasserstein-1`）、**Spatial**（`Corr_MSE`）、**Temporal**（`ACF_MSE`, `PSD_MSE`）、**Motif**（受控 TDE-RICA W1/KL/coverage，明确声明参考拟合范围）、**Dynamics**（多步 path score）、**Stability**（极端幅值率、方差漂移比）、**Closure**（纯自主 rollout 与复合半群一致性）。

向 Zebrafish / Mouse / Human 缩放时，**跨物种共享的是“Macro 慢快动力学 + Meso 功能连接算子 $K_{ij}(\tau; z, c)$ + Explicit Observation Dynamical Operator（GCaMP / 电压 / HRF）+ 显式同化分离”的建模形式**，而非强行迁移线虫单神经元生理参数；目前 `C24`、`C0.3`、`C0.4` 继续保持 `HOLD`。

---

### 5.3 下一阶段 Digital Twin 路线图（Phase A / B / C）

`D8` 不再仅作为三态软件接口，而是基于统一概率信念状态（Belief State）：
$$b_t(X, \theta) = p(X_t = X, \theta \mid \mathcal{F}_t), \qquad X_t = (z_t, z_{t-1}, o_t, o_t^\perp, r_t, e_t, m_t^u)$$
使 **`Predict`（先验传播）、`Simulate`（轨迹采样，参数 $\theta^{(m)}$ 逐轨迹冻结）与 `Assimilate`（新观测到达时的后验校准更新）** 共用同一套底层生成转移核与精确分块线性高斯结构（低维宏观 Kalman + 正交/低秩 Woodbury 通道块 + 离散 $D4$ 参数后验）。

#### 1. 严格数据防火墙
* **`D5.5`、`D8.2`（$(Q,R)$ 联合不确定性预算）与 `D8.3`（数据支持度自适应 $\rho = N_{\text{eff}} / d_{\text{eff}}$）**：仅在合成受控世界（`D0-spontaneous`、`SVI H/on`）及 41 条开发记录上诊断、设计与冻结，严禁针对 `D5.4` 的 136 条外部记录做任何事后超参调节。

#### 2. `D7-pre` 分拆式阻塞判定
* 不再将 `D7` 全部问题绑定于硬件触发时钟，而按任务需求分别核验：
  * 非干预任务（`D7.1` 自发共享动力学、`D7.2` 无监督流形对齐）：仅要求**独立动物 ID 核验**；
  * 解剖图条件生成：要求**动物 ID + 规范神经元标签**；
  * 刺激响应迁移与确认性实时干预：额外要求**刺激硬件时钟与 sham/光学伪影对照**（延续 `C23` 门控）。

#### 3. 三阶段执行计划（Phase A → B → C）

| 阶段 | 实验卡 | 核心目标与依赖关系 | 优先级 |
|---|---|---|---|
| **Phase A** | **`D5.5` + `D7-pre` + `D8.0`** | [`D5.5`](../experiments/decoder_realization_round/D5_5_COVARIANCE_GEOMETRY_AUDIT.zh-CN.md) 41 开发记录 9D 协方差几何审计；[`D7-pre`](../experiments/decoder_realization_round/D7_PRE_PROVENANCE_AUDIT.zh-CN.md) 元数据清查（Toyoshima 21 动物绿灯）；[`D8.0`](../experiments/decoder_realization_round/D8_0_BELIEF_STATE_CONTRACT.zh-CN.md) `BeliefState`（`7/7` 契约通过） | **已完成（`e2ae088`）** |
| **Phase B (B1)** | **`D8.1` + `D8.2-sim`** | [`D8.1`](../experiments/decoder_realization_round/D8_1_INTERRUPTION_RECOVERY_RESULTS.zh-CN.md) 60s 观测黑窗中断与后验恢复（`7/8` 门禁，41 记录全胜开环/标准 KF/硬重置）；[`D8.2-sim`](../experiments/decoder_realization_round/D8_2_CONTROLLED_UNCERTAINTY_AUDIT.zh-CN.md) 受控 5 源不确定性分离审计（`5/5` 通过，`H/on` `8/8` 成员识别） | **已完成（`89f5cec`）** |
| **Phase B (B2)** | **`D8.2-dev` + `D8.3`** | [`D8.2-dev`](../experiments/decoder_realization_round/D8_2_DEV_VARIANCE_BUDGET_RESULTS.zh-CN.md) 仅限 41 开发集分 PC 各向异性 $(Q_z)$ + Conformal 9D（`3/6` 门禁：`ALL_41` 9D 覆盖率 `0.530/0.655 -> 0.787`、Venkat `StdRatio` `1.640/1.704 -> 1.347/1.364`、各向异性下降、稳态 `NIS` 降至 `2.1475`）；[`D8.3`](../experiments/decoder_realization_round/D8_3_SUPPORT_AWARE_SELECTION_RESULTS.zh-CN.md) 15 格点 `615` 样本 $(N_{\text{fit}}, N_{\text{cal}})$ 扫描与 $\rho = N_{\text{eff}}/d_{\text{eff}}$ 模型选择器（`5/5` 全过，短窗自动降级避免过拟合外推） | **已完成** |
| **Phase C (C1)** | **`D8.4` + `D8.5`** | [`D8.4`](../experiments/decoder_realization_round/D8_4_COUNTERFACTUAL_SUPERPOSITION_RESULTS.zh-CN.md) 线性 CRN 精确叠加（`gamma=2.00e-15`）、受控非线性 IPI 衰减与 `clean14` 回顾性探针（`5/6` 门禁，`C23 HOLD`）；[`D8.5`](../experiments/decoder_realization_round/D8_5_TWIN_SYSTEM_AUDIT_RESULTS.zh-CN.md) 局部观测/可控/同步系统审计，`DecoupledFilterAssimilator` 将 `ALL_41` 稳态 `cov90` 修复至 **`0.8434`**、通道 `NIS` 降至 **`1.45`**（`4/6` 门禁） | **已完成（`7f87764`）** |
| **Phase C (C2)** | **`D7.1` + `D7.2`** | [`D7.1/D7.2`](../experiments/decoder_realization_round/D7_1_2_TOYOSHIMA_TRANSFER_RESULTS.zh-CN.md) 在 `Toyoshima` 24 条 / 21 只独立动物上严格 LOAO：`O(3)` 普氏对齐精度 `1.55e-15`（`cos=0.542 > Shuffled 0.316 > Identity 0.022`）；共享动力学使 `10H–30H` 宏 MSE 降低 `25.7%–40.9%`，层级收缩在 `full` 全面最优（`MSE=0.4780, J9D=0.5821`）（**`8/8` 全通过**） | **已完成（`2fd1ee6`）** |
| **收口验收** | **锁定 `136` 外部集验证** | [`D8 外部锁定复现`](../experiments/decoder_realization_round/D8_LOCKED_EXTERNAL_REPLICATION_RESULTS.zh-CN.md) 零超参修改单次运行（`lock_sha256: c8ac1ec5...`）：`external_standard (n=76)` `Conformal 9D Cov90` 达 **`0.8973`**（`> 0.70`），闭环 `D8_5_Decoupled_NIS` 恢复 `cov90 = 0.8773`、通道 `NIS` 降至 `2.66`；`external_compact (n=136)` `D8.3` 将 `98.5%` 降级保护（总体 `ES 1.338 -> 1.238`，`Yemini2021` `0.868 -> 0.691`）（**`6/6` 全通过**） | **已完成（`449a546`）** |

---

### 5.4 Phase D 路线图：D9 层级多动物数字孪生（Hierarchical Multi-animal Digital Twin）

Phase D 将 `D7`（群体等变先验：$\eta \sim p(\eta),\, \theta_i \sim p(\theta_i \mid \eta)$）与 `D8`（单动物高斯概率状态接口 $b_{i,t}(X)$）统一为**层级多动物数字孪生（Hierarchical Multi-animal Digital Twin）**：
$$b_{i,t}(X, \theta_i) = p\bigl(X_{i,t}, \theta_i \mid Y_{i,\le t}, u_{i,<t}, \mathcal D_{-i}\bigr) = \sum_{k=1}^K w_{i,t}^{(k)}\,\delta_{\lambda_k} \otimes b_{i,t}^{(k)}(X),$$
以群体共享先验弥补短前缀（`5H–30H`）参数估计不足、以层间收缩自适应个体差异，并通过闭环滤波对数似然与无遗忘观测同化实现跨动物新个体的在线个性化与黑窗快速复同步。

> **外部确认防火墙（Virgin 93 自发高频库）**：Phase D 的 `D9.1–D9.3` 开发与调试继续严格隔离 `data_ladder/c_elegans_salt` 中 `93` 条未纳入 `batch3_data`（`b3=0`）的纯自发高频记录（`HF_Nejatbakhsh2020 (21)`, `HF_Flavell2023 (40)`, `HF_Dag2023 (7)`, `HF_Uzel2022 (6)`, `HF_Kaplan2020 (19)`），保留至 **Batch D3** 作为冻结最终模型的单次全新外部确认集。

| 批次 | 实验模块 | 核心内容与关键结果 | 状态 |
| --- | --- | --- | --- |
| **Batch D1** | **`D9-pre` + `D8.6` + `D7.3`** | [`D9-pre`](../experiments/decoder_realization_round/D9_PRE_HIERARCHICAL_CONTRACT.zh-CN.md) 实现 [`HierarchicalMultiAnimalTwin`](../decoder/hierarchical_twin.py) 混合信念状态、全方差公式分解（`2.57%` MC 相对误差）、半群比特精确性（`0.0`）与 $O(3)$ 等变性（`4.44e-16`）（**`6/6` 全通过**）；[`D8.6`](../experiments/decoder_realization_round/D8_6_GENERATIVE_FILTER_CONSISTENCY_RESULTS.zh-CN.md) 实现 [`ConsistentMismatchAssimilator`](../decoder/filter_consistency.py)（$Q_{\text{filter}} = Q_{\text{gen}} + \Delta Q_{\text{mismatch}} \succeq Q_{\text{gen}}$，开环参数严格不可变 `0.0`，`D0` 零失配近似退化、`Dev-41` 稳态 `cov90 = 0.8443`、`Venkat NIS_ch = 2.0204`）（**`6/6` 全通过**）；[`D7.3`](../experiments/decoder_realization_round/D7_3_ALIGNMENT_AND_PHASE_ABLATION_RESULTS.zh-CN.md) 严格 21 动物 LOAO 四谐波盐相位剥离：`10H/20H/30H` 去盐相残差 MSE 仍下降 **`21.1%/19.1%/29.4%`**（`20H CI_lo=+0.0079`，仅 `10H` 残差下界 `-0.0060` 略跨零），`50%` 标签抽稀对齐余弦仍达 `0.5231`（**`5/6` 门禁**） | **已完成（`754279c`）** |
| **Batch D2** | **`D9.1` + `D9.2` + `D9.3`** | [`D9.1`](../experiments/decoder_realization_round/D9_1_FEW_SHOT_DIGITAL_TWIN_RESULTS.zh-CN.md) 严格 21 动物 LOAO（`5H–full`）：`Hierarchical` 在 `5H/10H/20H/30H` 相对 `LocalOnly` 降低宏 MSE **`24.6%/37.4%/18.0%/25.3%`**（Bootstrap 均 `p>=99.8%`）、全部 5 档 `J9D Cov90` 四臂最优，先验收缩权重 `prior_mass(>=25)` 随前缀从 **`0.9822 -> 0.6056`** 单调自适应（`5/6` 门禁）；[`D9.2`](../experiments/decoder_realization_round/D9_2_POPULATION_COVARIANCE_PRIOR_RESULTS.zh-CN.md) [`PopulationCovariancePrior`](../decoder/population_covariance.py) `O(3)` 9D 协方差精确等变 `8.05e-16`，全 5 档显著降低 `9D NLL` **`-4.82` 至 `-17.91 nats`**（`p=100%`），层级共形覆盖率在短前缀超越 `Local_Conformal9D` `+10.4` 至 `+18.1 pp` 且在 `full` 精确达 **`0.8992`**（`4/6` 门禁）；[`D9.3`](../experiments/decoder_realization_round/D9_3_SHARED_PRIOR_BLACKOUT_RECOVERY_RESULTS.zh-CN.md) 黑窗零观测参数后验不变性 `0.0`，`10H` 恢复 `1–3` 块宏 RMSE 降低 **`43.6%`**（`1.1709 -> 0.6606`, `p=100%`）、复同步耗时从 `5.26 -> 1.81` 块（**`2.9x` 加速**），在线后验个性化显式优于冻结 $\lambda$ 消融（`0.6770 vs 0.7501`）（`5/6` 门禁） | **已完成（`c84ea23`）** |
| **Batch D3** | **`D8.7` + `D8.8` + `Virgin-93`** | [`D8.7`](../experiments/decoder_realization_round/D8_7_PARTIAL_OBSERVATION_RECOVERY_RESULTS.zh-CN.md) Dev-41 三档观测预算评估（`0` 泄漏）：动力学 KF 全预算击败静态匹配滤波，`gramian_greedy` 在 `10%` 取得最高 $\log\det \mathcal{W}_o$（`5.4921`）与最低宏 RMSE（`0.4603`），`25%/50%` 时 `pca_loading` 宏 RMSE 更低（`0.3488/0.2703`）（`4/6` 门禁）；[`D8.8`](../experiments/decoder_realization_round/D8_8_INTERVENTION_STATE_FEEDBACK_RESULTS.zh-CN.md) 受控 `H/on` 世界（`C23 HOLD`）：零刺激一致 `0.0`、零假说无幻觉退化（`0.0057 == 0.0057`）、`MacroFeedback_Intact` 优于 `DecoderOnly` 与 `Disjoint`（`0.3017` vs `0.3259 / 0.3297`），标量收缩仅恢复部分晚期漂移（`5/6` 门禁）；[`Virgin-93`](../experiments/decoder_realization_round/D9_VIRGIN93_LOCKED_CONFIRMATION_RESULTS.zh-CN.md) 全新 `93` 条未触碰高频队列单次锁定确认（`lock=aa899107...`，零重叠，`std=65 / cmp=93` 全有限）：`D8.2` Standard 共形 `9D Cov90 = 0.7452`（Compact `0.4032`）、`D8.3` Compact 全拦截保护（`ES 1.3221 < D5.3 1.5120`）、`D8.5` 闭环黑窗恢复 `cov90 = 0.8144` 且 `NIS_ch 19.98 -> 1.67`、`D9.2 PopCov` 将 `10H` 9D 覆盖率由 `0.2941 -> 0.7279`（`p=100%`），仅 `D9.1` 点估计整体因 `Nejatbakhsh2020` 极短高噪队列未过（`Flavell/Dag` 正向）（**`6/7` 门禁**） | **已完成** |
