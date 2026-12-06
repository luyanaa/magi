# D0 正式结果：双轨合成基准

_协议锁：`8fa12ad20e865239d40a3e5ae66715b91d445876f5f0044c87ddc9a1d413b755`；产物：[`d0_results.json`](d0_results.json)、[`d0_spontaneous_results.json`](d0_spontaneous_results.json)、[`d0_evoked_results.json`](d0_evoked_results.json)。_

---

## 一、 裁决摘要

| 轨道 | 结论 |
|---|---|
| **D0-spontaneous：τ_c 恢复** | `median rel err = 4.1%`，`q90 = 11.0%`，通过 `<20%` 门禁。该测试在**已知真实宏观状态、无正交漂移、无 anchor** 的干净观测子世界完成，专门隔离 GCaMP 一阶报告动力学。 |
| **D0-spontaneous：三层方差分解** | `obs / dyn / epi` 三项在 `0.5x / 1x / 2x` 注入下全部严格单调，通过。 |
| **D0-spontaneous：自主闭合** | **未通过**。`rollout ACF_MSE=0.2203` vs `oracle=0.0198`（11.1x）；`Corr_MSE=0.1062` vs `0.0436`（2.43x）；但 `var_drift_ratio=1.285` 仍在 `[0.5,2.0]`。 |
| **D0-evoked：V→Ca→Y 时间记忆** | 通过方向性检验。Stateful 在 A/B/C/D 四世界均降低 `ACF_MSE`（Δ 分别为 `0.369 / 0.364 / 0.086 / 0.368`）；`V→Ca→Y` 的 lag 1→20 ACF 层级与 D0-pre 一致。 |
| **D0-evoked：1-hop 空间耦合** | **未通过**。intact kernel corr `0.910>0.5` 通过；但 channel-permuted `0.309` 未 `<0.2x intact`，target-shuffled `0.898` 几乎等于 intact，target-channel 对比度 `0.536<1`。当前 3D 宏观解码器恢复了**宽域功能响应**，但不能把响应定位到受刺激通道。 |

综合门禁：**5/10 通过**。时间滤波与不确定性可辨识性通过；自主闭合与空间 1-hop 定位失败。后者正是 D3（功能图 `K_ij(τ;z,c)`）的立项依据，不应被 D0 结果掩盖。

---

## 二、 D0-spontaneous 定量结果

### 2.1 τ_c 恢复（干净观测子世界）

| 指标 | 值 |
|---|---:|
| 中位相对误差 | **4.1%** |
| 90 分位相对误差 | **11.0%** |
| 门禁 `<20%` | **通过** |

方法：对每通道在 `0.2–5.0s` 的 25 点对数网格做 profile NLL；使用生成器的真实 `s*/o*` 作为特征，关闭正交 anchor，并令 `σ_perp=0`、`σ_obs=0.05`。这隔离了“观测报告核”本身；完整世界中的 anchor 会吸收一部分正交信号并偏置 τ 估计，因此不用于该门禁。

### 2.2 三层方差分解（记录均值）

| 注入分量 | 0.5x | 1x | 2x | 单调 |
|---|---:|---:|---:|---|
| Observation | 0.1472 | 0.1650 | 0.2367 | 是 |
| Dynamical | 0.0715 | 0.1430 | 0.2860 | 是 |
| Epistemic | 0.0497 | 0.0817 | 0.2314 | 是 |

三项均随对应真值注入强度严格上升，且 `obs_frac + dyn_frac + epi_frac = 1`。

### 2.3 自主闭合（12 宏步 / 60s）

| 指标 | Oracle | Rollout | 比值 | 门禁 |
|---|---:|---:|---:|---|
| `MSE` | 0.3063 | 1.0765 | 3.51x | — |
| `ACF_MSE` | 0.0198 | 0.2203 | **11.1x** | 失败（≤1.5x） |
| `Corr_MSE` | 0.0436 | 0.1062 | **2.43x** | 失败（≤1.5x） |
| `var_drift_ratio` | — | 1.285 | — | 通过（0.5–2.0） |

失败归因：宏观 `VAR(2)` 开环 rollout 在 60s 内累积 `x/s/o` 的 MSE 约 `0.90/0.94/1.23`（标准化坐标）；同时随机游走型 `o⊥` 的 OU 均值预测无法长期保持真实漂移。两者共同导致 ACF/Corr 退化。这不是实现 bug，而是 D5 必须解决的闭合问题。

---

## 三、 D0-evoked 定量结果

### 3.1 四世界 ACF 改善

| 世界 | Static `ACF_MSE` | Stateful `ACF_MSE` | ΔACF | Static `Corr_MSE` | Stateful `Corr_MSE` |
|---|---:|---:|---:|---:|---:|
| A（固定 θ，确定性） | 0.5586 | **0.1893** | +0.3692 | 0.5775 | 0.6990 |
| B（过程噪声） | 0.5347 | **0.1708** | +0.3639 | 0.2845 | 0.3570 |
| C（后验 θ 冻结抽样） | 0.4725 | **0.3870** | +0.0855 | 0.3702 | 0.4525 |
| D（θ + 噪声 + 20% 缺失） | 0.6557 | **0.2880** | +0.3677 | 0.3591 | 0.3514 |

Stateful 在四世界均压低时间自相关误差，支持“显式报告状态 `r_t` 是必要结构”的结论。代价是零滞后空间相关略升（A/B/C），与 D1-D 的现象一致。

### 3.2 V→Ca→Y 记忆层级（World A，lag 1/5/10/20）

| 信号 | lag 1 | lag 5 | lag 10 | lag 20 |
|---|---:|---:|---:|---:|
| `V` | 0.948 | 0.773 | 0.520 | 0.205 |
| `Ca` | 0.996 | 0.924 | 0.766 | 0.444 |
| `Y` | 0.976 | 0.934 | 0.854 | 0.653 |

`Ca`/`Y` 的 ACF 显著长于 `V`，复现 D0-pre 的 `V→Ca→Y` 记忆拉长结论。

### 3.3 1-hop 耦合分离

| 指标 | 值 | 门禁 |
|---|---:|---|
| intact kernel corr | **0.910** | >0.5 通过 |
| channel-permuted corr | 0.309 | 需 <0.182；失败 |
| target-shuffled corr | 0.898 | 需 <0.182；失败 |
| intact target/off-target | 0.536 | 需 >1；失败 |
| shuffled target/off-target | 0.654 | — |
| shuffled/intact target amplitude | 1.276 | — |

解释：解码器确实恢复了**空间结构**（channel-permuted 从 `0.910` 降到 `0.309`），但恢复的是宽域功能响应，而不是“受刺激通道优先”的局部 1-hop 核。target-shuffled 对照几乎不降，说明当前 3D 宏观读出无法区分靶点身份。该阴性结果直接支持 D3 的状态依赖功能算子 `K_ij(τ;z,c)`，而非继续在 3D PCA 上堆叠读出层。

---

## 四、 复现命令

```bash
# D0-spontaneous（主仓库 .venv）
.venv/bin/python experiments/decoder_realization_round/d0_spontaneous_world.py

# D0-evoked（需要 pyro；使用 glowing-journey 的 .venv）
../glowing-journey/.venv/bin/python experiments/decoder_realization_round/d0_evoked_world.py --draws 8 --T 600

# 合并与门禁
.venv/bin/python experiments/decoder_realization_round/d0_benchmark.py
```

---

## 五、 对 D3/D5 的直接输入

1. **D3 必须解决靶点定位**：当前 decoder 的 intact kernel corr 高但 target contrast <1；D3 需要显式 `K_ij(τ;z,c)` 与 `intact / disjoint / zero / degree-matched` 对照，不能只用 PCA3 线性读出。
2. **D5 必须解决宏观闭合**：D0-spontaneous 的 60s rollout 在 ACF/Corr 上失败，归因于 `VAR(2)` 开环与随机游走 `o⊥` 预测；D5 应优先测试慢变量持久化/随机游走锚与子步 `r_t`。
3. **τ_c 恢复是可辨识的**：在隔离观测核后中位误差 4.1%，说明 D1-E 的粗网格并非物理不可辨识，而是被宏观 chart/anchor 混淆；D5 可用该 profile-NLL 估计器做在线校准。
