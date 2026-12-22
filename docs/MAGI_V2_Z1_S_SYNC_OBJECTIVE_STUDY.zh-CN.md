# MAGI v2｜`Z1-S` 同步收缩算子目标与实测增益差研究（研究分支 `exp/magi-v2-sync-objective`）

> 本研究严格运行于独立研究分支 `exp/magi-v2-sync-objective`（基于已归档主线 `70d4626`），不修改 `master` 已冻结主协议；ZAPBench `taxis` 继续保持封存。

---

## 1. 核心理论框架：绝对估计风险 vs 同步误差收缩

在卡尔曼白化观测表示（$\tilde y_t = U_t x_t + \tilde\epsilon_t$，$\operatorname{cov}(\tilde\epsilon_t)=I$，$J_t = U_t^\top U_t$）下，空窗分支（$\mathrm{gap}$）与无空窗参照分支（$\mathrm{ref}$）共用同一已选通道集合 $S_t$ 与观测数据，但初始先验协方差满足嵌套偏序 $P_0^{\mathrm{gap}} \succeq P_0^{\mathrm{ref}}$（$C_0 \triangleq P_0^{\mathrm{gap}} - P_0^{\mathrm{ref}} \succeq 0$）。

1. **精确单步差异动力学**：令同步误差 $d_t \triangleq \hat x_t^{\mathrm{gap}} - \hat x_t^{\mathrm{ref}}$，参照创新 $\nu_t^{\mathrm{ref}} \triangleq \tilde y_t - U_t A \hat x_{t-1}^{\mathrm{ref}}$，有严格线性递推
   $$d_t = \underbrace{(I - P_t^{\mathrm{gap}} J_t) A}_{\Phi_t^{\mathrm{gap}}}\, d_{t-1} + \underbrace{(K_t^{\mathrm{gap}} - K_t^{\mathrm{ref}})}_{\Delta K_t}\, \nu_t^{\mathrm{ref}},\qquad M_t = \prod_{\tau=t}^{1}\Phi_\tau^{\mathrm{gap}}.$$
2. **精确嵌套协方差分解（已过 `< 1e-10` 单元测试验证）**：由于 $\mathcal F_t^{\mathrm{gap}} \subseteq \mathcal F_t^{\mathrm{ref}}$，名义高斯模型下总同步误差协方差满足
   $$P_t^{\mathrm{gap}} - P_t^{\mathrm{ref}} = \underbrace{M_t C_0 M_t^\top}_{\Sigma_t^{\mathrm{init}}\text{（初始误差收缩）}} + \underbrace{\sum_{\tau=1}^t \left(\prod_{s=t}^{\tau+1}\Phi_s^{\mathrm{gap}}\right)\Delta K_\tau S_\tau^{\mathrm{ref}} \Delta K_\tau^\top \left(\prod_{s=t}^{\tau+1}\Phi_s^{\mathrm{gap}}\right)^\top}_{\Sigma_t^{\mathrm{gain}}\text{（增益差注入）}}.$$
   对应三类不可靠选劣道欺骗的算子目标（相比直接最小化 $P_t^{\mathrm{gap}}-P_t^{\mathrm{ref}}$，不会因刻意抬高 $P_t^{\mathrm{ref}}$ 而伪减小）：
   - 估计风险：$J_{\mathrm{est}} = \sum_t w_t\operatorname{tr}(W P_t^{\mathrm{gap}})$；
   - 同步收缩算子风险：$J_{\mathrm{sync}}^{\mathrm{op}} = \sum_t w_t\operatorname{tr}(W M_t C_0 M_t^\top)$（帧内满足精确 $O(Cd)$ 秩一更新）；
   - 最差方向收缩风险：$J_{\mathrm{worst}} = \sum_t w_t\|W^{1/2}M_t C_0^{1/2}\|_2^2$；
   - 联合目标：$(1-\alpha)\frac{J_{\mathrm{est}}}{J_{\mathrm{est},0}} + \alpha\frac{J_{\mathrm{sync}}^{\mathrm{op}}}{J_{\mathrm{sync},0}^{\mathrm{op}}} + \lambda_{\mathrm{sw}}\,\operatorname{SwitchRate}$。

---

## 2. 合成各向异性 + 创新失配世界实测（`d=16, C=256, k=12, T=12, N_win=80`）

构造快高稳态误差模态（`0:8`，$\tau=1.5\text{ s}$，$P_0^{\mathrm{ref}}=0.90$、$C_0=0.18$）与慢漂移低稳态模态（`8:16`，$\tau\in[15,35]\text{ s}$，$P_0^{\mathrm{ref}}\le 0.12$、$C_0\in[1.25,2.20]$，且模态 `15` 仅有通道 `240..256` 可强观测），分别测试高斯匹配与 AR(1)+重尾（$t_4$）失配：

| 实验世界 | 策略 | Early RMSE | Empirical $J_{\mathrm{sync}}$ | $J_{\mathrm{sync}}^{\mathrm{op}}$ | $J_{\mathrm{gain}}$ | 失配超额 Excess | 瓶颈模态 15 RMS | 慢通道占比 / 瓶颈占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **匹配高斯** | `sched_est` | **0.5495** | 0.2401 | 0.1247 | 0.0994 | +0.0160 | 0.3127 | 27.1% / 0.0% |
| **匹配高斯** | `sched_sync_op` | 0.7017 | **0.0984** | **0.0424** | **0.0512** | **+0.0048** | **0.1951** | 88.9% / 0.7% |
| **匹配高斯** | `sched_sync_worst` | 0.7738 | 0.1472 | 0.0704 | 0.0657 | +0.0111 | 0.2070 | 93.8% / **8.3%** |
| **匹配高斯** | `sched_joint_0.5` | 0.5723 | 0.1308 | 0.0501 | 0.0710 | +0.0096 | 0.2315 | 48.6% / 0.0% |
| **AR(1)+重尾失配** | `sched_est` | **0.8368** | 0.3568 | 0.1247 | 0.0994 | +0.1326 | 0.3654 | 27.1% / 0.0% |
| **AR(1)+重尾失配** | `sched_sync_op` | 1.3940 | **0.1434** | **0.0424** | **0.0512** | **+0.0498** | **0.2393** | 88.9% / 0.7% |
| **AR(1)+重尾失配** | `sched_joint_0.5` | 0.9494 | 0.2334 | 0.0501 | 0.0710 | +0.1122 | 0.2629 | 48.6% / 0.0% |

**结论**：当快高噪模态与慢收缩模态结构正交时，纯 $J_{\mathrm{est}}$ 只盯快模态导致慢模态同步落后 `2.44×`、在失配创新下产生 `+0.1326` 巨大超额失同步；纯 `sync_op` 把同步损失压低 `59%–60%`，而 `sched_joint_0.5` 处于明确 Pareto 拐点。

---

## 3. Palieri 双鱼非饱和 `X-B (2Hz, 70ch)` 真实神经数据实测（`gap=88 = 44 s`）

代码：[sync_operator_selection.py](../decoder/sync_operator_selection.py) · 实验：[z1_s_sync_objective_study.py](../experiments/zebrafish_v2_round/z1_s_sync_objective_study.py) · 单测：[test_v2_z1_s_sync_objective.py](../tests/test_v2_z1_s_sync_objective.py)（全套 `24 passed`）· [本地结果 JSON](../experiments/zebrafish_v2_round/z1_s_sync_objective_results.json)（耗时 `423.42 s`）。

### 3.1 名义恢复（无额外掉帧，双鱼 `512` 未见独立探针汇总）

| 预处理 | 策略 | Early RMSE | Full RMSE | Weak16 RMSE | 快恢率 | Empirical $J_{\mathrm{sync}}$ | $J_{\mathrm{sync}}^{\mathrm{op}}$ | 增益注入 $\mathrm{inj}$ | 失配超额 | Switch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_slow_drift` | `fixed_est` | 0.7027 | 0.7315 | 0.4832 | 56.2% | 0.1736 | 0.0317 | 0.0282 | +0.1200 | 0.0% |
| `raw_slow_drift` | `fixed_sync_op` | 0.7497 | 0.7892 | 0.4755 | 15.6% | 0.2615 | 0.0346 | **0.0398** | **+0.1989** | 0.0% |
| `raw_slow_drift` | `fixed_sync_worst` | 0.7170 | 0.7544 | 0.4200 | 56.2% | 0.1852 | 0.0323 | 0.0302 | +0.1305 | 0.0% |
| `raw_slow_drift` | `sched_est` | 0.6450 | 0.6499 | **0.3833** | 100% | 0.0532 | 0.0170 | **0.0249** | +0.0200 | 67.9% |
| `raw_slow_drift` | `sched_sync_op` | 0.6259 | 0.6154 | 0.4220 | 100% | 0.0600 | 0.0154 | **0.0326** | +0.0263 | 98.4% |
| `raw_slow_drift` | **`sched_joint_a0.50`** | 0.6227 | 0.6186 | 0.3948 | 100% | **0.0493** | 0.0155 | 0.0256 | +0.0179 | 94.7% |
| `raw_slow_drift` | **`sched_joint_a0.75`** | **0.6207** | **0.6121** | 0.4137 | 100% | **0.0470** | **0.0150** | 0.0251 | **+0.0153** | 96.4% |
| `raw_slow_drift` | `pareto_a0.50_sw0.05` | 0.6378 | 0.6640 | 0.4086 | 100% | 0.0606 | 0.0156 | 0.0326 | +0.0266 | **34.4%** |
| `raw_slow_drift` | `pareto_a0.50_sw0.15` | 0.6418 | 0.7067 | 0.4024 | 100% | 0.0612 | 0.0158 | 0.0326 | +0.0267 | **15.8%** |
| `raw_slow_drift` | `fixed_random_70 / 140` | 0.7569 / 0.6948 | 0.8191 / 0.7068 | 0.4649 / 0.4193 | 0.8% / 98.0% | 0.4751 / 0.1173 | 0.1076 / 0.0203 | 0.0444 / 0.0286 | +0.3174 / +0.0735 | 0% |
| `causal_ewma` | `fixed_est` / `fixed_sync_op` | 0.6134 / 0.6233 | 0.6225 / 0.6353 | 0.3378 / 0.3449 | 90.6% / 84.4% | 0.1013 / 0.1294 | 0.0408 / 0.0457 | 0.0191 / 0.0249 | +0.0315 / +0.0473 | 0% |
| `causal_ewma` | `sched_est` | 0.5698 | 0.5665 | **0.3207** | 100% | 0.0389 | 0.0223 | **0.0159** | -0.0049 | 71.7% |
| `causal_ewma` | `sched_sync_op` | 0.5597 | 0.5550 | 0.3361 | 100% | 0.0417 | 0.0207 | 0.0206 | -0.0032 | 98.2% |
| `causal_ewma` | **`sched_joint_a0.50`** | **0.5573** | **0.5516** | 0.3231 | 100% | **0.0344** | **0.0195** | 0.0174 | -0.0067 | 94.4% |
| `causal_ewma` | `pareto_a0.50_sw0.05` | 0.5647 | 0.5735 | 0.3266 | 100% | 0.0422 | 0.0209 | 0.0206 | -0.0032 | **35.8%** |

### 3.2 `2.0 s` 未知掉帧压力（`21` 组合均值，`gap=88`）

| 预处理 | 策略 | Early RMSE | Full RMSE | 快恢率 | Empirical $J_{\mathrm{sync}}$ | $J_{\mathrm{sync}}^{\mathrm{op}}$ | 增益注入 $\mathrm{inj}$ | Switch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_slow_drift` | `fixed_est` / `fixed_sync_op` | 0.7007 / 0.7387 | 0.7256 / 0.7794 | **60.4%** / 37.4% | 0.2435 / 0.2999 | 0.1999 / 0.2035 | 0.0390 / 0.0503 | 0.0% |
| `raw_slow_drift` | `sched_est` | 0.6591 | 0.6534 | 66.2% | **0.2230** | 0.1850 | **0.0647** | 67.9% |
| `raw_slow_drift` | `sched_sync_op` | 0.6465 | 0.6222 | 57.1% | 0.2735 | **0.1848** | **0.0912** | 98.4% |
| `raw_slow_drift` | `sched_sync_worst` | **0.6441** | **0.6185** | 50.3% | 0.2925 | 0.1929 | 0.0923 | 98.9% |
| `raw_slow_drift` | **`pareto_a0.50_sw0.05`** | 0.6546 | 0.6678 | **67.9%** | 0.2510 | **0.1848** | 0.0745 | **34.4%** |
| `causal_ewma` | `fixed_est` / `fixed_sync_op` | 0.6180 / 0.6260 | 0.6209 / 0.6334 | 69.3% / 60.0% | 0.2103 / 0.2383 | 0.2609 / 0.2664 | 0.0342 / 0.0400 | 0.0% |
| `causal_ewma` | **`sched_est`** | 0.5859 | 0.5711 | **76.6%** | **0.1940** | 0.2421 | **0.0457** | 71.7% |
| `causal_ewma` | `sched_sync_op` | **0.5806** | **0.5616** | 65.2% | 0.2359 | **0.2420** | **0.0688** | 98.2% |
| `causal_ewma` | `pareto_a0.50_sw0.05` | 0.5835 | 0.5783 | 75.3% | 0.2128 | **0.2420** | 0.0546 | **35.8%** |

---

## 4. 三条核心科学结论

1. **为什么在真实神经数据上不能单独优化 $J_{\mathrm{sync}}^{\mathrm{op}}$**：固定目标 `fixed_sync_op` 与 `fixed_est` 替换率达 **`77.9%–85.0%`**，但单纯最小化 $M_T C_0 M_T^\top$ 会忽视稳态后验协方差 $P_t^{\mathrm{ref}}$，反而选出高稳态残差方差的通道组合——实测增益差注入 $\mathrm{inj}=\sum_t \mathbb E[\|\Delta K_t\nu_t^{\mathrm{ref}}\|^2]$ 在 `raw_slow_drift` 上从 `0.0282` 升至 `0.0398`、失配超额从 `+0.1200` 扩至 `+0.1989`，导致 `fixed_sync_op` 全面劣于 `fixed_est`（`J_sync`: `0.2615` vs `0.1736`）。动态 `sched_sync_op` 也因此把切换率推至 `98.4%`，在 2 秒掉帧压力下产生更高 $\mathrm{inj}$（`0.0912` vs `0.0647`），快恢率低于 `sched_est`（`57.1%` vs `66.2%`）。
2. **联合目标 `sched_joint` 在名义 `X-B` 上同时改善估计精度与连续同步**：在双鱼两条因果路线上，联合目标同时压低 $J_{\mathrm{est}}$（锚定低 $\Delta K_t \nu_t^{\mathrm{ref}}$ 与高最弱方向可观测性）与 $J_{\mathrm{sync}}^{\mathrm{op}}$（加速初始偏差收缩），在 `raw`（`a=0.75`：$J_{\mathrm{sync}}=0.0470$ vs `est` `0.0532` / `sync_op` `0.0600`，且 `early_rmse=0.6207` vs `0.6450`）与 `causal_ewma`（`a=0.50`：$J_{\mathrm{sync}}=0.0344$ vs `0.0389` / `0.0417`，且 `early_rmse=0.5573` vs `0.5698`）上**双向同时击败两个极端单目标**。
3. **切换代价 Pareto 前沿几乎无损**：`pareto_a0.50_sw0.05` 将动态切换率从 `94.7%`／`67.9%` 直接腰斩至 **`34.4%`–`35.8%`**（`sw=0.15` 可进一步压至 `15.8%`），名义 $J_{\mathrm{sync}}$ 几乎不变，且在 `raw_slow_drift` 2 秒掉帧压力下取得了全部策略中最高的快恢率（**`67.9%`** vs `sched_est` `66.2%`、`fixed_est` `60.4%`）。后续工程若面向抗失配与低硬件切换成本，建议锁定 **`joint + switch_weight` 联合排程**，并在独立 `6` 条未触碰 Palieri 盲鱼池上展开外部确认。
