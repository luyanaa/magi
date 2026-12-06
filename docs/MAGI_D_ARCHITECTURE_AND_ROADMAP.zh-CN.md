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

### 4.3 `D2`（Orthogonal Slow Anchor & Coupled Residual，`41/41` 记录）

完整结果见 [`D2_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D2_RESULTS.zh-CN.md)（协议锁 `6d3354c3…`）。关键定量结论：

| 队列 (`n`, `mean_C`, `EV`) | `D2-0` D1-E `MSE / R2` | **`D2-A`** `MSE / R2` | `D2-A` `Corr_MSE / ACF_MSE / NLL/ch` | `D2-B` 全因子 `NLL/ch / ACF_MSE` |
|---|---|---|---|---|
| **`Toyoshima_Benchmark5`** (`5`, `67.6`, `0.397`) | `0.6641 / 0.1404` | **`0.2716 / 0.6132`** | `0.0043 / 0.0081 / 0.4392` | `0.6732 / 0.0194` |
| **`HF_Venkatachalam2024`** (`22`, `187.3`, `0.571`) | `6.1379 / -2.2008` | **`0.2351 / 0.8868`** | `0.0199 / 0.0019 / -1.5633` | `0.9174 / 0.0467` |
| **`RawRandi_clean14`** (`14`, `116.9`, `0.362`) | `8.6694 / -0.1436` | **`1.9604 / 0.7592`** | `0.0029 / 0.0122 / 21.726 *` | `66.372 / 0.0167` |

\* RawRandi 的均值 NLL 被单条异常记录 `94` 主导；D2-A 配对 NLL 胜率 8/14，去掉记录 94 后中位数与 D1-E 同量级。

* **裁决**：`D2-A`（`o⊥` + `StatefulCalcium` + 对角 AR(1) + 低秩空间创新）是唯一在 41/41 记录上同时改善 `MSE/Corr_MSE/ACF_MSE`、并取得 `NLL` 35/41 配对胜率的结构；全因子 `D2-B` 因近单位根 `Φ` 的条件协方差误配而失败，保留为负结果。`D2-A` 的采样极端幅值率仍偏高，列为 D2.5/D5 修复项。
* **C22 事件异方差**：固定 onset prior `β2=0.25`、`β0/β1` 仅用 pre-test stream 拟合，W24 onset `joint90` 从 `67.25% → 90.61%`（NoDriver）/ `66.07% → 91.41%`（IsoKnown），AUROC `0.555/0.565`，进入 `85–95%` 目标带。

### 4.4 `D0`（双轨合成基准）

完整结果见 [`D0_RESULTS.zh-CN.md`](../experiments/decoder_realization_round/D0_RESULTS.zh-CN.md)（协议锁 `8fa12ad2…`）。门禁 **5/10 通过**：

* **通过**：干净观测子世界 `τ_c` 中位误差 `4.1%`；三层方差分解在 `0.5x/1x/2x` 下全部单调；`var_drift_ratio` 在 `[0.5,2.0]`；D0-evoked intact kernel corr `0.910>0.5`；全部世界有限。
* **未通过**：D0-spontaneous 60s 自主闭合 `ACF_MSE 0.2203 vs oracle 0.0198`、`Corr_MSE 0.1062 vs 0.0436`；D0-evoked target-shuffled 对照未下降（`0.898 vs intact 0.910`），target-channel 对比度 `0.536<1`。
* **解释**：时间滤波/不确定性可辨识性已建立；**自主闭合与 1-hop 空间定位**是 D3/D5 的硬缺口。D0 的阴性结果直接支持 D3 功能图算子与 D5 慢锚闭合，而不是继续堆叠 3D PCA 线性读出。

---

## 五、 第二阶段（`D0–D8`）冻结路线图与跨物种缩放规划

### 5.1 实验路线图（独立于 `experiments/decoder_realization_round/` 推进）

| 实验卡 | 名称 | 核心验证问题与晋升门禁 | 当前状态 |
|---|---|---|---|
| **`D0-pre`** | SVI 稳定性与谱审计 | 验证 `c4_ep8`/`H/off` 自发衰减与 `V→Ca→Y` 记忆层级 | **已完成** |
| **`D0`** | Controlled Coarse-Graining Benchmark | 分 `D0-evoked` + `D0-spontaneous` 四世界（A–D）验证三类不确定性与 $\tau_c$ 辨识 | **已完成（5/10 门禁）** |
| **`D1`** | Real-State Whole-Brain Oracle Bake-off | 41 记录确立 `StatefulCalcium` 增益与正交漂移主导瓶颈 | **已完成** |
| **`D2`** | Orthogonal Slow Anchor & Coupled Residual | 加入因果正交慢锚 $o_{\perp,t}$ 与低秩时空耦合残差，消除 `Venkatachalam` 负 $R^2$ 与零滞后 `Corr_MSE` 退化；同步校验 `C22` 事件异方差缩放 | **已完成；D2-A 选定** |
| **`D3`** | Functional Graph Decoder | 引入状态依赖功能算子 $K_{ij}(\tau; z, c)$ 与中尺度 $a_t$，强制配对 `intact / disjoint / zero / degree-matched` 对照 | **下一步优先**（D0 空间定位缺口） |
| **`D4`** | Bayesian Functional Distillation | 逐轨迹冻结抽样 $\theta^{(m)} \sim q_\varphi$ 蒸馏 ensemble；必设 $\lambda_{\text{SVI}}=0$ 基线与同/跨协议隔离 | 待 `D3` 后开启 |
| **`D5`** | Autonomous Slow-Fast Realization | 关闭观测同化（`Simulate` 模式），检验慢变量 $o_t, o_{\perp,t}$ 自主动力学闭合及子步级 $r_t$ 展开 | 可与 `D3` 并行（D0 闭合缺口） |
| **`D6`** | Optional Latent Memory & Causal KDA | 仅在 `D2–D5` 天花板明确后，对比 `h_t`（3D/6D）与显式暴露状态 `kda_mem` 的边际闭合收益 | 后置按需 |
| **`D7`** | Equivariant Multi-Animal Generator | 跨动物图表、未见靶点与经身份/时钟 provenance 核验后的确认性迁移 | 受 `C23` 身份门控 |
| **`D8`** | Assimilation & Conditional Intervention | 闭环 `predict / simulate / assimilate` 统一接口及反事实刺激评估 | 长期目标 |

### 5.2 统一 8 维评价面板与跨物种扩展接口

所有 `D0–D8` 实验统一按以下 8 维（并在各自严格切分 `fit/cal/test` 内）评估：**Observation**（`MSE`, `R2`, `NLL/ch`, `ES_norm`）、**Marginal**（`StdRatio`, `Wasserstein-1`）、**Spatial**（`Corr_MSE`）、**Temporal**（`ACF_MSE`, `PSD_MSE`）、**Motif**（受控 TDE-RICA W1/KL/coverage，明确声明参考拟合范围）、**Dynamics**（多步 path score）、**Stability**（极端幅值率、方差漂移比）、**Closure**（纯自主 rollout 与复合半群一致性）。

向 Zebrafish / Mouse / Human 缩放时，**跨物种共享的是“Macro 慢快动力学 + Meso 功能连接算子 $K_{ij}(\tau; z, c)$ + Explicit Observation Dynamical Operator（GCaMP / 电压 / HRF）+ 显式同化分离”的建模形式**，而非强行迁移线虫单神经元生理参数；目前 `C24`、`C0.3`、`C0.4` 继续保持 `HOLD`。
