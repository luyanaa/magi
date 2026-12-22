# MAGI-HG ETGI v2 Real-Mouse Phase 4 (`etgi_v2_real4`) 设计文档

> 状态：`scored=false`，`promotion=none`，`nonlogconcave_nb_deployment_authorized=false`  
> 基线提交：`2da2f11`（`exp/magi-v2-sync-objective`，已归档 Phase 3 `etgi_v2_real3_*`）  
> 队列说明：本阶段继续在**密封 7 鼠开发队列**（`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`）及固定 `+60 s` 未来外推评估窗口上执行；所有结果均属于开发集诊断与机制隔离证据，不构成独立外部确认。

## 1. 阶段目标

Phase 4 一次性整合对 Phase 3 审稿意见提出的全部五项升级，并以零篡改方式建立第 10 层不可变历史 SHA-256 链：

1. **零抵消 Boxed NB `log r` 梯度 + 泊松极限稳定化 NB log-PMF**：消除 `r ∈ [10^3, 10^6]` 泊松边界附近的 `log r` 梯度与线搜索目标函数舍入噪声。
2. **2 分量防御混合 SMC（`0.85 × Laplace + 0.15 × Prior`）**：给出全局严格有界的重要性权重上界 $p(z_t \mid z_{t-1}) / q_{\mathrm{mix}}(z_t) \le 1 / 0.15 \approx 6.667$，彻底消除 Phase 3 中 `DY_009 P2_B_M16_Reg` 纯高斯 Laplace 提议因轻尾导致的无限方差塌缩（修复 `G7`）。
3. **完整 `4 × 4` 因子实验（`T × Reg × Drift`）**：在 `d=2, M=8` 的全部 7 只小鼠上正交隔离**正则稀释**（固定先验强度 `FixedReg` vs 固定单位样本惩罚 `TscaledReg`）与**慢发放率漂移**（右锚定正交余弦漂移基 `Drift`）。
4. **冻结 Phase 3 获胜模型的干净防御混合 SMC 重评（`P4_REAL3_DEF_REVAL`）**：零重拟合地重评 Phase 3 归档的 `P2_A_Reg` 与 `P2_B_M16_Reg` 全部 `56` 个获胜模型（`7 鼠 × 2 条件 × d ∈ {1,2,4,8}`），给出官方干净双 Scaling 曲线。
5. **内建 §10.2 与 §10.3 诊断**：同时报告中心化与**未中心化**残差二阶矩及均值偏差占比；使用 **5 个共同随机数（CRN）种子**（`P=2048`）+ `1 × P=4096` 参考；同步检查 1 步与 `H=8` 稳定性并记录 `H=8` 路径 ESS；统一 `SMC_LOG_RATE_CAP = 20.0` 并分别记录似然与矩计算的截断命中次数。

## 2. 十层不可变历史 SHA-256 链

在原有 9 层历史链（`v1, P0, D1, D1R1, D1R2, D1R3, real1, real2` + `artifacts/magi_hg/m8/manifest.json` 与 35 个 `.npy` 文件）之上，追加锁定 Phase 3（提交 `2da2f11`）的四个 JSON 产物：

| 归档文件 | 锁定 SHA-256 |
| --- | --- |
| `results/magi_hg/etgi_v2_real3_protocol.json` | `255dc4a9d8ffbac68169181251406932c3b313abda580abf9c995e07d1818509` |
| `results/magi_hg/etgi_v2_real3_results.json` | `37908c36e6f4accab6bea07970e4af91a94c48373217e3bbf72606a02d42d8ad` |
| `results/magi_hg/etgi_v2_real3_validation.json` | `0a0a1dc3e5de1303fc842c91bdd0bb2d44cf2aa525fa61ce7ab64261df6e5b38` |
| `results/magi_hg/etgi_v2_real3_score.json` | `aa2e5aaca06eaf74aa226879f76d3c513eee3ebd1f0eb44bf41d1d4a482b3957` |

任何历史冻结文件均严禁修改；Phase 3 的 `G7=False` 原始记录保持不变。

## 3. 数值与推断方法规范

### 3.1 零抵消 Boxed NB 梯度与泊松参考 NB 负对数似然

令 $u = \lambda / r = \exp(\log\lambda - \log r)$，$p = \operatorname{expit}(\log\lambda - \log r) = \frac{u}{1+u}$：

1. **Boxed `log r` 梯度**：
   $$\frac{\partial (-\log p_{\mathrm{NB}})}{\partial \log r} = \sum_{m=0}^{y-1} \frac{m}{r+m} - y p + r\,h(u), \qquad h(u) = \log(1+u) - \frac{u}{1+u}.$$
   - 当 $u < 0.05$ 时使用 12 项 Horner 泰勒展开：
     $$h(u) = u^2 \sum_{j=0}^{11} (-1)^j \frac{j+1}{j+2} u^j.$$
   - 当 $\log\lambda - \log r \ge 30$ 时使用防溢出形式 $h(u) = -\log q - p$。
   - 当 $y > 1024$ 时使用 Stirling 渐近形式。

2. **泊松参考稳定化 NB NLL**：
   - 当 $u < 10^{-3}$（即 $\log\lambda - \log r < -6.907755$）时：
     $$-\log p_{\mathrm{NB}}(y \mid \lambda, r) = \bigl(\log\Gamma(y+1) - y\log\lambda + \lambda\bigr) - \sum_{m=0}^{y-1}\operatorname{log1p}\!\left(\frac{m}{r}\right) + y\operatorname{log1p}(u) + r\bigl(\operatorname{log1p}(u) - u\bigr),$$
     其中 $\operatorname{log1p}(u) - u$ 在 $u < 0.05$ 时采用 12 项 Horner 泰勒展开 $u^2 \sum_{j=0}^{11} \frac{(-1)^{j+1}}{j+2} u^j$（在 $u=0.05$ 处截断项约 $4.4\times 10^{-20}$）；$y=0$ 时显式跳过 $y\log\lambda$ 项。
   - 当 $u \ge 10^{-3}$ 且 $y \le 1024$ 时使用对数域有限和形式；$y > 1024$ 回退 `lgamma`。

### 3.2 2 分量防御混合 SMC（`0.85 Lap + 0.15 Prior`）

在每个时间步 $t$，先沿用 Phase 3 共享 Hessian Laplace 提议 $\mathcal{N}(m_p, \Sigma_q)$（内部牛顿截断使用统一 `SMC_LOG_RATE_CAP = 20.0`），然后从 2 分量混合分布采样：
$$q_{\mathrm{mix}}(z_t \mid z_{t-1}, y_t) = 0.85\,\mathcal{N}(z_t \mid m_p, \Sigma_q) + 0.15\,\mathcal{N}(z_t \mid \mu_p, P_{\mathrm{prior}}).$$
权重计算精确评估两个混合分量的对数密度并采用 `logaddexp` 合成 $\log q_{\mathrm{mix}}$：
$$\log w_t = \log p(z_t \mid z_{t-1}) + \log p(y_t \mid z_t) - \log q_{\mathrm{mix}}(z_t \mid z_{t-1}, y_t).$$
从而在任意 $z_t \in \mathbb{R}^d$ 上保证转移密度与提议密度之比严格有界 $\le 1/0.15 \approx 6.667$，消除重尾 NB（如小 $r \approx 0.21$）下的无限方差权重塌缩。

### 3.3 右锚定正交余弦慢漂移基与物理 Sobolev 平滑先验

为将慢发放率非平稳漂移与正则稀释彻底解耦，在 `Drift_*` 实验臂中加入确定性时间基线漂移项：
$$b_{\mathrm{eff}}(t, j) = b_j + \sum_{k=1}^{K} \beta_{jk}\,\psi_k(\tau_t), \qquad \tau_t = \frac{t}{T-1} \in [0, 1].$$
- 基函数：$\psi_k(\tau) = \cos\!\left(\frac{(2k-1)\pi}{2}\tau\right)$，$k = 1, \dots, K$，并显式置 $\psi_k(1) = 0$。
- 物理截止阶数：$K = T_s / 110 \in \{1, 2, 4, 8\}$（保证所有模式半周期 $\ge 110\text{ s}$）。
- **右锚定语义**：训练窗终点处漂移严格为零，因此 $b_j$ 直接对应训练窗末端的当前基线发放率；未来外推评估集固定 $\delta_{\mathrm{eval}} \equiv 0$，避免无约束波形外推，同时严格保持模型对潜态 $z_{1:T}$ 的强对数凹性及平稳/自由生成协方差闭式可算性。
- **物理 $H^1$ 平滑先验**：
  $$P_{\mathrm{drift}}(\beta) = \frac{\lambda_\beta}{2} \sum_{j=1}^{M}\sum_{k=1}^{K} w_k\,\beta_{jk}^2, \qquad w_k = \frac{(2k-1)^2}{T_s / 110}, \qquad \lambda_\beta = 2.0,$$
  参数边界 `BETA_BOUNDS = (-6.0, 6.0)`。该尺度对所有 $T_s$ 保持一致的物理布朗扩散平滑先验（不随 $T$ 放大 $8\times$ 而扼杀真实长时漂移）。
- **精确梯度反传**：$\nabla_{\beta} = G_{b,t}^\top \Psi + \nabla_\beta P_{\mathrm{drift}}$，零额外块三对角递推开销。

## 4. 实验矩阵与评估规模

### 4.1 因子实验（`d=2, M=8`, 全部 7 只小鼠）

`T ∈ {110, 220, 440, 880} s` × `{FixedReg, TscaledReg, Drift_FixedReg, Drift_TscaledReg}`：
- `FixedReg`：固定先验强度 `1× REG_G5_BASE`（`lam_C=2.0, lam_s=0.25, lam_r=0.5, lam_r0=0.1`）。
- `TscaledReg`：固定单位样本惩罚 `(T_s / 110) × REG_G5_BASE`。
- 注意在 `T=110 s` 处 `T_s / 110 = 1.0`，故 `T110_TscaledReg ≡ T110_FixedReg`、`T110_Drift_TscaledReg ≡ T110_Drift_FixedReg`；实际唯一计算单元格为 `14` 个，总计 `14 × 7 × 2 starts = 196` 次拟合、`98` 个获胜模型。评分表展示完整 `4 × 4` 网格并显式标注 `T=110` 别名映射。

### 4.2 Phase 3 冻结模型干净防御混合 SMC 重评（`P4_REAL3_DEF_REVAL`）

零重拟合读取 `results/magi_hg/etgi_v2_real3_results.json` 中 `P2_A_Reg` 与 `P2_B_M16_Reg` 的全部 `56` 个获胜参数（`7 鼠 × 2 条件 × d ∈ {1,2,4,8}`），采用 Phase 4 防御混合 SMC、CRN 5 种子、未中心化协方差、`H=8` 路径 ESS 与统一截断计数重评。总计评估模型数：`98 + 56 = 154`。

## 5. §10.2 与 §10.3 内建诊断及硬门控

- **CRN 设计**：RNG 种子仅依赖 `(animal, M, d, seed_idx, P)`（独立于条件名），共享 `5` 个种子（`P=2048`）及 `1` 个 `P=4096` 参考；报告逐条件 5 种子均值、MC SE 以及配对条件差值的 CRN MC SE。
- **未中心化残差二阶矩**：对 1 步与 `H=8` 累计预测协方差，同时报告中心化相对 Frobenius 误差、未中心化相对 Frobenius 误差及均值偏差能量占比 $\|\bar e\bar e^\top\|_F / \|\frac{1}{N}\sum e_t e_t^\top\|_F$。
- **多步稳定性与 ESS**：在全部 5 个 CRN 种子与 `P=4096` 参考上同时记录 `H=8` 联合 NLL、`|4096 - mean2048|` 及 `h8_path_ess_min / med`。
- **统一速率上限**：似然权重与预测矩/PIT 计算统一使用 `SMC_LOG_RATE_CAP = 20.0`，显式记录 `smc_n_cap_hit_lik` 与 `smc_n_cap_hit_mom`。

**硬门控（`G1–G7`，全部须通过）**：
1. `G1_preserve_10layer_and_m8_35_ok`
2. `G2_protocol_and_strict_finite_ok`
3. `G3_p4_oracle_nb_stab_and_drift_ok`（50 位 `mpmath` 180 点网格：NLL `<=1e-12`、boxed `dlogr` 绝对误差 `<=1e-12`、项尺度相对误差 `<=1e-12` 及非 Neyman-Scott 零交叉点 `|(y-λ)^2-y|>1e-6` 的真实相对误差 `<=1e-11`，同时透明记录零交叉点原始误差；Phase 2 高 `r` 与漂移 `K=4` 端点 PyTorch AD `<=1e-10`、中心 FD `<=1e-5`、正则 FD `<=1e-7`、Lyapunov `<=1e-14`）
4. `G4_p4_oracle_def_smc_ok`（含 **`DY_009 P2_B_M16_Reg d=1`** 对精确 1D Grid `<=1e-3` 与 `d ∈ {1,2,4,8}` 稳定性 `<=0.005`）
5. `G5_count_ll_sanity_and_certs_ok`（`0` 正计数边际似然异常、`0` Mode 证书失败）
6. `G6_complete_196_fits_and_154_evals`
7. `G7_independent_validation_ok`（7 个实际 Phase 4 拟合端点独立 PyTorch AD `<=1e-10` 且全部 `154/154` 防御混合 SMC 1 步稳定性 `<=0.01`）

## 6. 科学表述边界

- 所有 `Laplace-1` 偏差结论仍限定为**有限规模经验证据**，而非渐近不一致性的数学证明。
- 精确计算 $c_2$ 不等于精确边际似然。
- 非对数凹 NB 发射维持显著幻象峰风险警告，`nonlogconcave_nb_deployment_authorized = false`。
- 明确区分**固定先验强度**（`FixedReg`）与**固定单位样本惩罚**（`TscaledReg`）的统计语义。
- 千分之一 nat 级别的 NLL 差异必须对照 5 种子 CRN 配对 MC SE 保守表述。
- 所有主要结果同时按 **All-7**、**Wheel-Complete-3**、**Target-Pair（`CSH_ZAD_025, DY_009`）** 及 `PL050` 个体分层报告。
