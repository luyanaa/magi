# D2 冻结设计：Orthogonal Slow Anchor & Spatially Coupled Colored Residual

_阶段 II（MAGI-D）第二张正式实验卡；在 D1 的 41 记录 Real-State Oracle Bake-off 基线上，加入因果正交慢锚 $o_{\perp,t}$ 与低秩空间耦合有色残差，并同步重分析 C22 W24 onset 事件异方差校准。_

---

## 一、 待解决的两个 D1 缺口

1. **全通道负 $R^2$**：`HF_Venkatachalam2024` 的 D1-E Oracle `MSE=6.1379`、`R2=-2.2008`；`RawRandi_clean14` 的 D1-E Oracle `MSE=8.6694`、`R2=-0.1436`。前者需约 `3.2x` MSE 降幅才能到 `R2=0`，后者仅需约 `12.5%`。
2. **零滞后空间相关退化**：D1-D 的对角通道级 AR(1) 在 `Venkatachalam 21/22`、`RawRandi 14/14` 记录上抬高了 `Corr_MSE`，说明时间去白化不能独立于空间耦合建模。
3. **C22 W24 onset 联合覆盖缺口**：`joint90=76.92%`，`OnlineScale AUROC=0.4536`，未进入 `85–95%` 描述带。

---

## 二、 冻结模型与实验臂

### 2.1 因果正交慢锚 $o_{\perp,t}$

在 fit 前缀上拟合 `CausalPCAChart(dim=3)`，记 $P=V\Lambda^{1/2}$，$x_t=P^\top y^{std}_t$，则

$$
z_{\perp,t}=y^{std}_t-Px_t,\qquad
o_{\perp,t}=o_{\perp,t-1}+\alpha\odot
\operatorname{clip}\!\left(z_{\perp,t}-o_{\perp,t-1},\,-\kappa\sigma_\perp,\,+\kappa\sigma_\perp\right),
\quad \alpha_c=1-e^{-\Delta t/\tau_c}.
$$

* $\tau$ 网格 `{2, 5, 10, 20, 40, 80} s`，$\kappa$ 网格 `{1.0, 1.5, 2.0}`；两者仅在 `final.cal` 上按**一步预测 MSE**选择，避免 $\tau\to0$ 的瞬时复制退化。
* 逐通道阈值 $\sigma_\perp$ 只由 `final.fit` 的 MAD 估计。
* 训练均值：$m_t=P x_t+o_{\perp,t}$；报告状态 $r_t$ 在 $y^{std}_t-o_{\perp,t}$ 上拟合。
* 自主模式（D5 预留）：$o_{\perp,t+1}=\mu+\operatorname{diag}(\phi)(o_{\perp,t}-\mu)+\eta_t$，$\phi$ 由 fit 段 lag-1 自相关估计。

### 2.2 空间耦合有色残差

令 $e_t=y^{std}_t-m_t$，拟合

$$
e_t=B f_t+d\odot\varepsilon_t,\qquad
f_t=\Phi f_{t-1}+\eta_t,\quad \eta_t\sim\mathcal N(0,Q),
$$

其中 $B\in\mathbb R^{C\times R}$，$\Phi\in\mathbb R^{R\times R}$，$R\in\{4,8,16\}$。$B$ 由 fit 残差 PCA 初始化，$\Phi$ 由 latent VAR(1) 拟合，$Q$ 由创新协方差估计，$d^2$ 由零滞后协方差对角匹配。$R$ 与温度仅在 `final.cal` 上按精确 Kalman NLL 选择。

似然与采样使用低秩 Kalman/Woodbury，复杂度 `O(T R^3 + T C R)`；不构造 $C\times C$ 稠密协方差。

### 2.3 C22 事件异方差尺度

$$
\log s_t=\beta_0+\beta_1\log(1+q_t)+\beta_2 a_t,
$$

* $q_t$：严格因果的最新已成熟 6H 残差平方范数（`v+6H<=t`），按 cal 中位数归一。
* $a_t$：已知刺激日程在 `[t-H, t+H]` 内是否激活；未知日程取 0。
* $s_t\in[0.25,25]$，乘到观测协方差：$\Sigma_t=s_t\Sigma_0$。
* $\beta$ 只在 C22 的 fit/cal/stream 上拟合；test 不参与。

### 2.4 比较臂

| 臂 | 定义 | 用途 |
|---|---|---|
| `D2-0` | D1-E `StatefulCalciumDecoder` 原样复跑 | 基线对齐 |
| `D2-A` | `o⊥` + `StatefulCalcium` + D1 对角 AR(1)/低秩创新 | 隔离正交慢锚 |
| `D2-B` | `o⊥` + `StatefulCalcium` + 空间耦合因子残差 | **主臂** |
| `D2-C` | `D2-B` + 事件尺度 | 只改变 NLL/coverage，不改均值 |
| `D2-B-noanchor` | 耦合因子残差，无 `o⊥` | 残差耦合归因 |

---

## 三、 数据、切分与度量

* 41 条 *C. elegans* 记录，Fold 2，完全沿用 D1：`Toyoshima_Benchmark5` 5 条、`HF_Venkatachalam2024` 22 条、`RawRandi_clean14` 14 条。
* 所有降维、慢锚阈值、解码器权重、因子参数、AR(1) 系数只在 `final.fit` 拟合；$\tau,\kappa,R$、温度只在 `final.cal` 选择；全部评分在 `final.test`。
* 统一 `M=16` 条固定抽样，评价 D1 的 8 维面板：`MSE/R2/NLL_per_ch/ES_norm`、`StdRatio/W1`、`Corr_MSE`、`ACF_MSE/PSD_MSE`、`extreme_rate/var_drift_ratio`。
* 新增诊断：`orthogonal_variance_ratio`、`slow_variance_ratio_by_tau`、`factor_rank_selected`、`factor_phi_spectral_radius`。

---

## 四、 晋升门禁

1. **RawRandi**：D2-B Oracle `R2>=0`（`MSE<=7.581`）。
2. **Venkatachalam**：D2-B Oracle `R2>=0`（`MSE<=1.918`）；若前置方差预算显示慢漂移可解释方差不足，则本门禁降级为“相对 D1-E MSE 降低 `>=50%`，且 `Corr_MSE/ACF_MSE` 不退化”，并明确记录未达标，禁止伪报通过。
3. **空间结构**：D2-B 在 `>=70%` 记录上 `Corr_MSE` 低于 D1-D，且 Venkatachalam 均值不高于 D1-C 的 `1.10x`。
4. **时间/概率**：D2-B 的 `ACF_MSE` 与 `NLL_per_ch` 不劣于 D1-E 超过 `5%`。
5. **C22**：W24 onset `joint90 in [85,95]%`；`AUROC >0.5`，且不低于最新成熟残差基线的 `95%`；NLL 不劣于 C22 OnlineScale。
6. **稳定性**：无 NaN/Inf；`var_drift_ratio` 不越出 D1-E 的 `[0.5x,2.0x]`；极端幅值率不高于 D1-E。

---

## 五、 产物

* 执行脚本：`d2_orthogonal_coupled_residual.py`、`d2_c22_event_check.py`。
* 结果：`d2_results.json`、`d2_c22_event_results.json`、`D2_RESULTS.zh-CN.md`。
* 协议锁：脚本内 `frozen_protocol_descriptor()` 的 `protocol_sha256` 写入 JSON 与结果文档。

---

## 六、 执行后裁决（结果驱动，不改冻结门禁）

正式运行后，**D2-B 全因子模型未通过 `NLL/ACF` 概率校准门禁**（Venkat `NLL/ch=0.9174`、`ACF_MSE=0.0467`，均劣于 D2-A 的 `-1.5633 / 0.0019`），而 **D2-A** 在 41/41 记录上同时改善 `MSE/Corr_MSE/ACF_MSE`，并取得 `NLL` 35/41 配对胜率。因此：

* **选定实现**：`D2-A_OrthogonalStateful`（`o⊥` + `StatefulCalcium` + 对角 AR(1) + 低秩空间创新）。
* **D2-B** 保留为负结果与消融，不进入 D3/D5 主路径。
* D2-A 的采样极端幅值率未过稳定性门禁，作为 D2.5/D5 的显式修复项记录在 `D2_RESULTS.zh-CN.md`。
