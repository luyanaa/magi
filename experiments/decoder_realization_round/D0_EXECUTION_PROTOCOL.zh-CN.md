# D0 执行协议：双轨合成基准的可操作定义与门禁

_本文件是已冻结 [`D0_DESIGN.zh-CN.md`](D0_DESIGN.zh-CN.md) 的执行补充，不改变其双轨划分、零一步重采红线与因果切分约束；只把“如何生成、如何估计、如何判定”落到可复现的数组与阈值。_

---

## 一、 D0-spontaneous：可控慢快 + GCaMP 真值世界

### 1.1 生成器（冻结）

* `C=48`，`d=3`，`dt=0.5s`，`T=1200` 帧（600s）。
* 慢锚 $o^*$：OU 过程，时间常数 `tau_o in [8,20]s`，过程噪声 `sigma_o`。
* 快态 $s^*$：VAR(1)（含旋转矩阵），`s_{t+1}=A s_t + eta_t`，谱半径 `rho in [0.6,0.9]`。
* 中尺度驱动：$a^*_t=W_a[s_t,o_t]+b$，$W_a\in\mathbb R^{C\times 6}$。
* GCaMP 报告：$r^*_t=\gamma_c r^*_{t-1}+(1-\gamma_c)a^*_t$，$\gamma_c=e^{-dt/\tau_c}$，$\tau_c$ 每通道在 `[0.5,3.0]s` 对数均匀抽取，**整条轨迹冻结**。
* 正交慢漂移：$o^*_{\perp,t}$ 为 `R_perp=4` 个随机游走因子经 $C\times4$ 载荷投影。
* 观测：$y^*_t=r^*_t+o^*_{\perp,t}+\epsilon_t$，$\epsilon_t$ 独立高斯或低秩空间协方差。
* 参数 $\theta^{(m)}$：`{W_a, tau_c, B_perp, sigma_obs, sigma_dyn}` 每条轨迹抽一次；同一 $\theta^{(m)}$ 下生成若干过程/观测噪声复制。

### 1.2 三层方差分解估计

* 观测方差 $V_{obs}$：同一 $(\theta,Z)$ 下重复观测噪声，取 $\operatorname{Var}(Y|Z,\theta)$ 的均值。
* 动力学方差 $V_{dyn}$：同一 $\theta$ 下重复过程噪声，取 $\mathbb E[Y|Z,\theta]$ 的跨复制方差。
* Epistemic 方差 $V_{epi}$：跨 $\theta^{(m)}$ 取 $\mathbb E[Y|\theta]$ 的方差。
* 注入强度三档 `0.5x / 1x / 2x`；门禁要求三项估计随对应真值强度单调（至少 2/3 档严格有序）。

### 1.3 评价与门禁

* 切分：每条轨迹 `fit 50% / cal 25% / test 25%`；`StatefulCalciumDecoder` 权重、AR(1) 与残差协方差只在 fit/cal。
* $\tau_c$ 恢复：在**干净观测子世界**（`sigma_perp=0`、`sigma_obs=0.05`、已知真实 `s*/o*`、关闭正交 anchor）对每通道在 `0.2–5.0s` 的 25 点对数网格做 profile NLL；门禁**中位相对误差 <20%**，90 分位 <35%。完整世界的 anchor 会吸收部分正交信号并混淆 τ，因此不用于该门禁。
* 自主闭合：从 test 起点用 `SlowFastLinearMacro` 开环 rollout 12 宏步（60s；受 `T=1200` 与 test 起点限制，原 40 步不可执行），`Simulate` 模式，零同化；门禁：
  * `ACF_MSE_rollout <= 1.5x ACF_MSE_oracle`；
  * `Corr_MSE_rollout <= 1.5x Corr_MSE_oracle`；
  * `var_drift_ratio in [0.5,2.0]`；
  * 复合半群相对误差 `<10%`（先 roll H 再 roll H vs 直接 roll 2H）。
* 全过程不得用 test 真值选择任何超参。

---

## 二、 D0-evoked：SVI 生物物理诱发粗粒化

### 2.1 可使用资产

* `H/off` 与 `H/on`（`vae_epoch_15.pt`，seed42）本地归档；`c4_ep8` 谱包 `functional_connectome_pack.npz` 仅用于审计，不作为 live 世界。
* 复用 D0-pre 已验证的 `_load_hoff_or_c4_model`、`extract_and_expand_posterior_samples`、`_rollout(return_trajectories=True)` 路径。

### 2.2 四世界（冻结）

| 世界 | $\theta$ | 初值 / 过程噪声 | 观测 | 目的 |
|---|---|---|---|---|
| A | 中位后验样本 | 固定 `z0`；`ssm_eps=0` | 全观测 | 确定性粗粒化误差 |
| B | 中位后验样本 | 8 组 `ssm_z0/ssm_eps` | 全观测 | 动力学随机性 |
| C | 8 组 `theta^(m)~q_phi`，整条冻结 | 固定 `z0`；匹配过程噪声 | 全观测 | Epistemic 等价类 |
| D | 8 组 `theta^(m)` | 过程噪声 × 初值扰动 | 20% 随机 mask + 测量噪声 | 联合压力测试 |

* 轨迹长度 `300s`，采样 `dt=0.5s`；刺激为 10 个单靶 5s 脉冲（World A 用于 ground-truth 响应核）与匹配多靶序列（B–D）。
* 单靶 ground truth：对每个靶点 $j$，由 World A 的 $V/Ca/Y$ 轨迹估计非靶通道响应核 $K_{ij}(\tau)$。
* 对照：`intact`、`target-shuffled`、`channel-permuted`。

### 2.3 门禁

1. `Delta ACF_MSE = ACF_MSE(static) - ACF_MSE(stateful)` 至少覆盖 ground-truth `V->Ca->Y` ACF gap 的 50%。
2. intact `K_hat` vs `K_true` 相关 `>0.5`。
3. target-shuffled 的 off-target `K_hat` `<0.2x` intact。
4. World C/D 的 epistemic 方差随 $\theta$ 抽样数增加而收敛，且不塌缩为 0。
5. 所有世界 `y/V/Ca` 有限；无发散。

---

## 三、 产物与协议锁

* 脚本：`d0_spontaneous_world.py`、`d0_evoked_world.py`、`d0_benchmark.py`。
* 结果：`d0_results.json`、`D0_RESULTS.zh-CN.md`。
* 协议锁：`d0_benchmark.py` 内 `frozen_protocol_descriptor()` 的 `protocol_sha256` 写入 JSON 与结果文档。
* 不修改 D0-pre 归档与 `D0_DESIGN.zh-CN.md`；本文件只追加执行定义。
