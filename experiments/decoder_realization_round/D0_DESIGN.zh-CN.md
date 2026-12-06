# D0 冻结设计协议：Controlled Coarse-Graining & Realization Oracle

_基于 [`D0_PRE_STABILITY_AUDIT.zh-CN.md`](D0_PRE_STABILITY_AUDIT.zh-CN.md) 的谱与滚动审计结论冻结；为阶段 II（`MAGI-D`）提供已知生成真值的双轨合成检验基准。_

---

## 一、 双轨基准划分（由 `D0-pre` 强制裁决）

1. **`D0-spontaneous`（可控慢快 + GCaMP 观测真值世界）**
   * 构造已知真实全脑微观/中尺度状态 $(s_t^*, o_t^*, a_t^*, r_t^*, y_t^*)$，显式注入独立可控的：
     - **Epistemic 参数差异 $\theta^{(m)}$**（整条轨迹冻结，绝不逐步重采）；
     - **Dynamical 过程噪声**（慢漂移随机游走/OU + 快态创新）；
     - **Observation 物理通道**（一阶 GCaMP 动力学 $\tau_c \in [0.5, 3.0]\text{ s}$ + 低秩空间测量噪声）。
   * 核心检验：自主长程展开（`simulate` 模式，无后续观测同化）下的 `ACF`、`PSD`、`Corr_MSE`、全方差分解三项（观测 / 动力学 / 参数）可恢复性与组合半群一致性。
2. **`D0-evoked`（基于 `glowing-journey` SVI 生物物理仿真器的诱发粗粒化世界）**
   * 使用 `H/off`（及镜像后的 `c4_ep8`）仿真器生成已知 $(V(t), Ca(t), b(t), Y(t))$ 全轨迹，沿用四世界递进：
     - **World A**：固定参数 $\theta = \theta_{\text{med}}$、固定初值（验证数值一致与确定性粗粒化误差）；
     - **World B**：固定参数、变化 `ssm_z0 / ssm_eps` 与初始扰动（检验状态充分性与动力学随机性分离）；
     - **World C**：变化后验抽样 $\theta^{(m)} \sim q_\varphi(\theta\mid\mathcal D)$（逐轨迹冻结）、匹配刺激序列（检验参数等价类 $[\theta]\in\Theta/\sim_{\mathcal U}$ 与 Epistemic 不确定性）；
     - **World D**：参数、初值、观测 mask 与测量噪声联合变化（全面粗粒化压力测试）。

---

## 二、 必须遵守的冻结约束与晋升门禁

1. **零一步重采红线**：任何 Epistemic 抽样 $\theta^{(m)}$ 必须在整条评估轨迹 `0..T` 保持冻结；禁止将其混入逐步过程噪声。
2. **因果切分一致**：所有降维投影（PCA / TDE-RICA / gKDR）、Decoder 权重与不确定性校准只使用 `fit` / `cal` 切片，不得访问评估窗口未来帧。
3. **晋升至 `D2–D4` 的通过门槛**：
   - 在 `D0-spontaneous` 已知 $\tau_c$ 真值上，`StatefulCalciumDecoder` 的中位估计 $\hat\tau_c$ 误差 `< 20%`，且全方差分解三项能定性单调跟踪各自真值注入强度；
   - 在 `D0-evoked`（World A–C）上，能够精确分离出“仅来自 `V -> Ca -> Y` 滤波的时间自相关增量”与“真实跨神经元 1-hop 耦合信息”。
