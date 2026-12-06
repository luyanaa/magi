# D3 冻结设计：Functional Graph Decoder（状态依赖功能连接与靶点定位）

_阶段 II（`MAGI-D`）第三张正式实验卡；基于 [`D0_RESULTS.zh-CN.md`](D0_RESULTS.zh-CN.md) v2 暴露的 1-hop 空间定位缺口，在中尺度驱动 $a_t$ 层面引入可辨识的功能图算子 $K_{ij}(\tau; z_t, c)$，并严格隔离直驱响应与 1-hop 传播。_

---

## 一、 立项动机（来自 D0 v2 与 C22/D2 的直接定量缺口）

1. **靶点响应被 3D PCA 彻底抹平**：[`D0_RESULTS.zh-CN.md`](D0_RESULTS.zh-CN.md) v2 在 `H/off` SVI 生物物理世界（`300` 神经元）上实测显示，模拟器真值自身拥有 **`true_target / off = 11.064`**（直接受激通道均值 `3.807` vs 非靶通道 `0.344`）的 11 倍靶点局域特异响应；而基于 3D PCA 的 `StatefulCalciumDecoder` 将其压平为 **`intact_target / off = 0.536`**（`0.151 / 0.281`），且在严格留出测试脉冲（`t0 >= cal_end`）上的核相关跌至 **`test_only_intact_kernel_corr = 0.229`**。
2. **共模广播掩盖了局部定位失败**：真值自身在非靶置乱对照下仍有 `true_shuffled_target_kernel_corr = 0.908`，说明 299 个非靶神经元的广播波形存在高度共模。因此仅报告全通道相关性会伪装成定位成功，D3 必须按通道几何角色严格分层评估：
   * **直接受激通道**（$i = j$）；
   * **1-hop 解剖邻居**（$i \in \mathcal N(j),\, i \neq j$）；
   * **全部非靶通道**（$i \neq j$）。
3. **严守 Phase I + SVI 边界（零微观测漏 / 零极性硬编码）**：
   * 不在微观参数未辨识时硬编码 `ACh = +1, GABA = -1`（遵循 `SVI Phase 9–11` 极性与 GCaMP AUC 可反向结论）；
   * 严禁将 `functional_connectome_pack.npz` 中的 SVI 后验权重（`J_rest_mean`、`J_high_mean`、`predicted_kernel_auc_mean`、`E_rev_mean`、`g_max_mean`）泄漏进 D3 训练或构造连接矩阵（SVI 功能蒸馏属于 `D4`，且须带 $\lambda_{\text{SVI}}=0$ 对照）；
   * D3 在连接组侧**仅使用纯解剖拓扑与神经元命名**（`wicks_src` / `wicks_dst` `3638` 条有向化学突触、`gap_src` / `gap_dst` `1080` 条电突触、`neuron_names` `300` 维名称表）。

---

## 二、 冻结数学形式（L2 中尺度功能图算子）

沿用 [`MAGI_D_ARCHITECTURE_AND_ROADMAP.zh-CN.md`](../../docs/MAGI_D_ARCHITECTURE_AND_ROADMAP.zh-CN.md) 的三层分解，将光遗传外驱与局部传播算子注入在显式一阶钙报告滤波之前的中尺度驱动 $a_t \in \mathbb R^C$：

$$
a_t = W_{\text{macro}}[s_t, s_{t-1}, o_t, 1] + \sum_{\ell=0}^{L-1}\left(\operatorname{diag}\!\left(g^{(\text{self})}_\ell\right) + G_\ell(z_t)\right) u_{t-\ell},
$$
$$
r_t = \gamma \odot r_{t-1} + (1 - \gamma) \odot a_t,\qquad y_t \sim \mathcal N\!\left(r_t + o_{\perp,t},\,\Sigma_{\text{AR1+LR}}\right),
$$

其中 $\gamma_c = \exp(-\Delta t / \tau_c)$，$u_t \in \mathbb R^C$ 为严格因果已知的外加刺激向量（无刺激时为 $0$）。

### 2.1 因果滞后基与有效响应核 $K_{ij}(\tau; z, c)$

* 取 $B=4$ 个固定因果滞后指数/分段基函数 $\phi_b(\ell)$（覆盖物理滞后 $\tau = \ell\Delta t \in [0, 10]\text{ s}$，$L = \lceil 10 / \Delta t \rceil$）。
* 为每个通道对预先构造因果基滤波特征 $\psi^{(b)}_{j, t} = \sum_{\ell=0}^{L-1} \phi_b(\ell)\,u_{j, t-\ell}$，再通过与通道 $i$ 相同的钙报告核 $\gamma_i$ 因果低通滤波得 $r_{\psi, i, j}^{(b)}(t)$，使得全部线性/双线性图权重均可由 **`final.fit` 闭式岭回归 + `final.cal` 正则筛选** 确定，零额外梯度训练不稳定风险。

### 2.2 六个比较臂（逐步分解直驱、共享拓扑、有符号边、状态调制与纯数据图）

| 臂 | 符号 | 中尺度图驱动结构 | 科学检验问题 |
|---|---|---|---|
| **`D3-0`** | `NoOpto` | 仅 `D2-A`（`W_macro` + `o⊥` + `StatefulCalcium`），无 $u_t$ 项 | 零驱动参考基线 |
| **`D3-A`** | `ZeroGraph` | 0-hop 直驱：$\operatorname{diag}(g^{(\text{self})}_\ell)u_{t-\ell}$（共享零样本标量核 + 逐通道 `fit` 残差岭收缩） | 隔离直接去极化响应 $i=j$ 与未见靶点直驱能力 |
| **`D3-B`** | `SharedGraph` | `D3-A` + 共享标量时间核作用于行/度归一化 `A_gap` 与 `A_chem`（仅 2×B 个全局参数） | 检验无边特异权重时对未见靶点的 1-hop 迁移极限（预期化突触因异号均值受限） |
| **`D3-C1`** | `SignedConnectomeGraph` **(主臂)** | `D3-A` + 解剖连接组稀疏掩码 $A_{\text{mask}}$ 上的逐边有符号岭回归 $G_\ell = \sum_b \phi_b(\ell)(W^{(b)}_{\text{edge}} \odot A_{\text{mask}})$ | 检验真实 1-hop 解剖稀疏骨架能否从观测中辨识出异号兴奋/抑制功能核 |
| **`D3-C2`** | `StateDependentGraph` | `D3-C1` + 低秩宏观状态 $z_t=(s_t,o_t)$ 双线性调制 $\sum_{k=1}^{2d} z_{t,k}(\Delta W_k \odot A_{\text{mask}})\phi_{\text{mod}}(\ell)$ | 检验功能耦合是否随慢快脑状态切换（仅净优于 `D3-C1` 才晋升） |
| **`D3-D`** | `DataDrivenGraph` ($\lambda_{\text{conn}}=0$) | 不用连接组；仅从 `fit` 滞后互相关挑选与 `Intact` 同等边数 $|E|$ 的支撑集拟合有符号边权重 | 检验连接组先验相对纯统计数据图支撑的净增量 |

---

## 三、 强制配对图负对照

参照 `SVI Phase 9–11` 与路线图约束，`D3-B`、`D3-C1`、`D3-C2` 在每条记录/世界中必须同时与以下四种等复杂度拓扑对照配对评估（固定种子、匹配边数与超参网格）：

1. **`ZeroGraph`**（$A=0$，退化为 `D3-A`）；
2. **`Intact`**（`wicks_src/dst ∪ gap_src/dst` 映射后的真实解剖图）；
3. **`Disjoint`**（仅从 $A_{\text{intact}}$ 的非边集合中随机抽样同等边数 $|E|$，零边重叠）；
4. **`DegreeMatched`**（通过 Maslov–Sneppen 保出入度双边交换置乱 `A_intact`，保持入度/出度序列不变但打乱具体突触配对）。

---

## 四、 双轨评测设计与真实数据严格标签清洗

### 4.1 Track 1：`D3-sim`（`H/off` & `H/on` 300 神经元全命名诱发世界）

设固定划分 `fit 50% / cal 25% / test 25%`，设计两套互补子协议：
1. **重复靶点（Repeated-Target）协议**（`T = 1200` 帧，`dt = 0.5 s`，在 `fit` 与 `test` 上分别施加含背景状态切换的 24–30 靶点序列）：
   * 专测 **`D3-C1` / `D3-C2`** 的有符号 1-hop 边权重可辨识性与状态依赖调制，及 **`Intact > Disjoint / DegreeMatched / ZeroGraph / DataDriven`**；
2. **未见靶点（Unseen-Target）协议**（`fit` 仅刺激 20 个靶点，`test` 专门刺激完全不重合的 10 个留出靶点）：
   * 专测 **`D3-A`**（共享零样本直驱核）与 **`D3-B`**（共享电/化突触图核）在未见通道上的 0-hop/1-hop 零样本迁移率。

### 4.2 Track 2：`D3-real`（`RawRandi` `randi_top26`，Fold 2 孤立事件窗）

复用 [`h6_c15_long_cohort_batch1_card.py`](../toyoshima_rollout_h6_round/h6_c15_long_cohort_batch1_card.py) 与 [`h6_c22_target_validation_audit.py`](../toyoshima_rollout_h6_round/h6_c22_target_validation_audit.py) 的记录（已知 `randi` 112/113 条记录带 `_labels.txt`，其中单条最多 `173` 个非空通道标签，且部分通道为空白或重复标签）：
1. **严格身份标签清洗红线**：
   * 规范化 `_labels.txt` 匹配到 `neuron_names`（300 表）；
   * **唯一且非空匹配**的通道才允许挂载解剖连接边进入 $A_{\text{intact}}$；
   * 空白标签、未匹配名称或重复标签通道解剖边**一律置零**（严禁靠亮度/相关性伪造神经元身份），仅参与 `D3-A`（0-hop 自激）与 `D3-D`（纯数据驱动图）。
2. **严格因果孤立脉冲支撑与边界声明**：
   * 沿用 `C22` 隔离窗口（`u` 为事件起点，窗内 `[u+1..u+H_step]` 或 `[u+1..u+4H_step]` 不接入任何未来 $y$，`o⊥` 采用固定原点持久化/自适应演化）；
   * 并显式沿用 `C22` 口径声明：**`stim_neurons.txt` / `stim_volume_i.txt` 均为事后实验日志，不能证明部署时预报起点已知真实光刺激送达**，因此 `D3-real` 的功能在于结构辨识与条件响应验证，而非部署预报收益宣称。

---

## 五、 统一度量与冻结晋升门禁

全部臂在各轨道独立评估三个分层区域：**Direct（$i=j$）**、**1-hop Neighbors（$i \in \mathcal N_{\text{intact}}(j), i\neq j$）** 与 **All Off-Target（$i\neq j$）**，统一输出 `MSE / R2 / KernelCorr / target_over_off`。

1. **`D3-sim` 直驱定位门禁**：`D3-A/D3-C1` 在 `test` 上 **`intact_target_over_off > 3.0`**（从 D0 v2 的 `0.536` 显著向真值 `11.064` 恢复），且严格留出脉冲 **`test_only_intact_kernel_corr > 0.50`**。
2. **`D3-sim` 1-hop 功能图门禁（仅计 $i\neq j$ 与 $i\in\mathcal N_{\text{intact}}(j)$）**：
   * 在重复靶点协议下，`D3-C1 (Intact)` 相对 `ZeroGraph (D3-A)` 将 1-hop 邻域 `MSE` 降低 **`>= 15%`**（或 1-hop 核相关提升 **`>= +0.15`**）；
   * `D3-C1 (Intact)` 必须在配对 1-hop `MSE` 与 `KernelCorr` 上严格优于 **`Disjoint`** 与 **`DegreeMatched`** 对照；
   * 与 `D3-D (DataDrivenGraph, λ_conn=0)` 相比，记录连接组相对同边数纯统计图的净优势或等效边界。
3. **状态调制门禁**：`D3-C2 (StateDependentGraph)` 仅在同时在 `H/off` 与 `H/on` 上于 `cal` 与 `test` 均改善 1-hop 指标时才替代 `D3-C1`，否则保留为消融。
4. **`D3-real` 门禁（如实分层）**：
   * **Direct 0-hop**：在包含测试期有效受激脉冲的记录中，`D3-A` 在 **`>= 70%`** 记录的直接受激通道响应窗 `MSE` 上优于 `D3-0 (NoOpto)`；
   * **1-hop 连接组结论**：仅统计至少存在 **`>= 5` 条** 拥有唯一标签配对且 1-hop 邻居存在于 `kept_channel_mask` 内的记录；若数量不足或 `Intact` 未稳定胜出 `Disjoint / DegreeMatched`，**严格报告为阴性或证据不足，禁止混同于直驱通过**。

---

## 六、 规划代码与实验产物清单（本阶段仅冻结设计）

* 核心模块：`decoder/functional_graph.py`（连接组加载与唯一标签清洗、4 种图对照生成器、0-hop/共享图/有符号边/状态双线性算子）
* 实验脚本：`experiments/decoder_realization_round/d3_functional_graph_decoder.py`
* 单元测试：`tests/test_magi_d_d3.py`（因果基、零漏未来的自激、保度置乱不变量、空白/重复标签零边隔离）
* 正式产物：`experiments/decoder_realization_round/d3_results.json`、`experiments/decoder_realization_round/D3_RESULTS.zh-CN.md`
