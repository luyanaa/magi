# D1 实验冻结设计：Real-State Whole-Brain Decoder Oracle Bake-off

_阶段 II（MAGI-D）第一张正式实验卡；在冻结第一阶段状态切分与因果图表的基础上，评测不同 Decoder 结构从真实低维宏观轨迹恢复全脑钙信号统计、空间结构与时间动态的能力上限，并定量剥离“观测/表征瓶颈”与“自主动力学展开误差”。_

---

## 一、 核心科学问题

1. **全脑信息恢复上限**：给定真实的 `Fit-only PCA3` 宏观状态及其因果 Huber 慢快分解 $(s_t, o_t)$，单纯线性逆映射（`D1-A/B`）、空间低秩 + 时间 AR(1) 有色残差（`D1-D`）、以及显式维持 GCaMP 指示剂状态 $r_t$ 的 `StatefulCalciumDecoder`（`D1-E`），分别能恢复多少全脑神经元活动、通道相关结构与时间自相关？
2. **记忆归因（动力学层 vs 观测层）**：显式一阶低通报告分子状态 $r_t$ 相比静态读出 + 后置 AR(1) 残差，是否能进一步降低全通道测试 `MSE`、时间 `ACF_MSE` 与 `NLL`？
3. **跨谱系阶梯差异**：在高解释方差队列（`Toyoshima Benchmark 5`、`Venkatachalam2024` `C=185–189`）与低解释方差含刺激队列（`RawRandi clean14` `PCA3_EV ≈ 0.34`）上，Decoder 上限如何随 `PCA3_EV` 变化？
4. **Oracle vs 自主展开差距（`D1-F`）**：在同一最优 Decoder 下，把真实宏观轨迹替换为严格开环的 `C17` 双路 `VAR(2)` 自主展开轨迹（`W_46` 窗口），观测空间全通道指标损失多少？以此精确判定后续研发应优先攻克观测层还是自主动力学层。

---

## 二、 冻结协议与数据范围（`41` 条 *C. elegans* 记录，Fold 2）

| 队列 | 样本规模 | 采样率 / 宏步 $H_{\text{step}}$ | 通道数 $C$ | 因果边界声明 |
|---|---:|---:|---:|---|
| **`Toyoshima_Benchmark5`** | `5` (`2,4,5,6,7`) | `5.71 Hz` / `29` | `58–83` | 沿用 B1 Fold 2 切分；仅用于基准剖析 |
| **`HF_Venkatachalam2024`** | `22` | `3.003 Hz` / `15` | `185–189` | 显式标注 HF 上游全轨迹 z-score + 0.333s 重采样 caveats |
| **`RawRandi_clean14`** | `14` | `2.0 Hz` / `10` | `88–141` | 导出荧光后严格因果处理（`opto=none`）；含质控筛选边界 |

* **严格切分防漏**：所有记录均使用 Fold 2：`PCAChart`、`HuberDecomposer`、Decoder 线性权重 $W$、AR(1) 系数 $\phi$ 与残差协方差基底均仅在 `final.fit` 拟合；正则 $\alpha$、低秩阶数 $R \in \{0,4,8,16\}$、温度 $T$ 与 GCaMP 时间常数 $\tau_c \in \{0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0\}\text{ s}$ 仅在 `final.cal` 选择；全部评分在未接触的 `final.test` 上完成（在各记录 `fit`-standardized 全通道空间计分）。

---

## 三、 比较臂与冻结 8 维评价面板

| 臂 | 模型定义（使用新 `decoder/` 包） | 用途 |
|---|---|---|
| **`D1-A`** | `PCAInverseDecoder` | 最小零拟合线性逆映射基线 |
| **`D1-B`** | `RidgeLinearDecoder`（$[s_t, s_{t-1}, o_t, 1] \to \hat y_t$） | 确定性线性全脑读出上限 |
| **`D1-C`** | `IndependentGaussianDecoder` | 各通道独立高斯观测分布基线 |
| **`D1-D`** | `LowRankColoredDecoder`（AR(1) + 低秩空间协方差） | 数据驱动时空有色残差基线 |
| **`D1-E`** | `StatefulCalciumDecoder`（显式 $r_t$ 状态 + 低秩残差） | **Conditional Dynamical Decoder** 检验 |
| **`D1-F`** | `SlowFastLinearMacro` 6H 自主展开 + `D1-D / D1-E` | **Oracle vs Rollout** 误差剥离（`W_46` 共同起点） |

**评价指标**（统一对每条记录 `M=16` 条固定抽样生成轨迹计分，组内按记录等权汇总）：
1. **Observation**：全通道 `MSE`、全通道方差解释 `R2`、逐帧每通道精确 Woodbury+AR(1) `NLL_per_ch`、归一化路径 `ES_norm`（除以 $\sqrt{C}$）。
2. **Marginal**：通道 `std_ratio = median(std_gen / std_obs)`、平均 1D `Wasserstein_1`。
3. **Spatial**：非对角通道相关矩阵误差 `Corr_MSE`。
4. **Temporal**：滞后 `1..10` 帧平均 `ACF_MSE`、对数功率谱 `PSD_MSE`。
5. **Stability**：极端幅值率 `mean(|y_gen| > 5.0)` 与前后半段方差漂移比。
6. **Gap (`D1-F`)**：在 `W_46`（步 `4,5,6`）共同目标帧上对比 `Rollout` vs `Oracle` 的 `MSE` 与 `Corr_MSE`。
