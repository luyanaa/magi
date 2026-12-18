# Wave-2 `Z-Robust-Obs-Scaling` 联合网格与条件 `P0-B2` 报告

- **协议文件**：[`results/magi_hg/z_robust_obs_scaling_v1_protocol.json`](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/results/magi_hg/z_robust_obs_scaling_v1_protocol.json)（`SHA-256 = a9dd35e997edfd075019333e4bb625440313e8acdca8b250776db01c0e251f31`）
- **结果归档**：[`results/magi_hg/z_robust_obs_scaling_v1_results.json`](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/results/magi_hg/z_robust_obs_scaling_v1_results.json)（`SHA-256 = 376d4c3cf74b09aed3d6309d305477c54473751e209dace712ed95961baf4427`）
- **模型与执行代码**：[`experiments/magi_hg_round/z_robust_obs_scaling_model.py`](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%82%A9%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/experiments/magi_hg_round/z_robust_obs_scaling_model.py)、[`experiments/magi_hg_round/z_robust_obs_scaling.py`](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%82%A9%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/experiments/magi_hg_round/z_robust_obs_scaling.py)
- **固定底座与实验设计**：在 22 条 Borealis v1.1 鱼上固定 73 维 D1 模型、冻结 `P0-2` 的 `task_riccati_probe` 通道排序与 `P0-A` 的个体稳健超参，跨越 `b ∈ {120, 180} s × |S| ∈ {4, 8, 16, 24, 32, 38} × {random_nested, task_riccati_probe} × {T0, T1_online, T3_VB, T3_RBPF, T5_VB, T5_RBPF}` 联合测量稳健推断能否移动观测饱和拐点。

## 1. 严格不变式与跨队列一致性检验（全部精确通过）

- `scored_fish = 22`，`complete = true`
- `max_t0_vs_p02_task_err = 0.0`（`T0` 全 `k` 曲线与 Wave-1 `z_observation_scaling_v1` 精确零误差）
- `max_k38_vs_p0a_err = 0.0`（6 个实验臂在 `k = 38` 处与 `P0-A` `z_robust_t5_v1` 精确零误差）
- `max_real_eq_bayes_plus_mismatch_err = 3.55e-15`（$R_{\mathrm{real}}(S) \equiv R_{\mathrm{Bayes,model}}(S) + \Delta_{\mathrm{mismatch}}(S)$ 精确成立）

## 2. 主切片 (`primary_b180_m16` · `task_riccati_probe`) Scaling 曲线与饱和点

| 实验臂 | $k^\ast$ | $C^\ast$ | $k=4$ | $k=8$ | $k=16$ | $k=24$ | $k=32$ | $k=38$ | $24 \to 38$ 退化 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T0` (`online_r_real`) | `24` | `16` | `1.7970` | `1.7181` | `1.6467` | `1.5946` | `1.6941` | `1.7500` | `+9.75%` |
| `T1_online` (`online_r_real`) | `24` | `16` | `1.7982` | `1.7204` | `1.6338` | **`1.5687`** | `1.6322` | `1.6613` | `+5.90%` |
| `T3_VB` (`online_r_real`) | `24` | `16` | `1.8003` | `1.7210` | `1.6438` | `1.5868` | `1.6732` | `1.7143` | `+8.04%` |
| `T3_RBPF` (`online_r_real`) | `24` | `16` | `1.7944` | `1.7154` | `1.6444` | `1.5864` | `1.6687` | `1.7085` | `+7.70%` |
| `T5_VB` (`online_r_real`) | `24` | `16` | `1.8017` | `1.7215` | `1.6423` | `1.5822` | `1.6668` | `1.7069` | `+7.88%` |
| `T5_RBPF` (`online_r_real`) | `24` | `16` | `1.7935` | `1.7133` | `1.6402` | `1.5774` | `1.6574` | `1.6922` | `+7.28%` |

其他核心分项（`primary_b180_m16 · task_riccati_probe`，22 鱼均值）：
- **模型内在误差 vs 真实失配分解 (`k=24 -> 38`)**：
  - `T0`：`R_Bayes = 0.9138 -> 0.8678`，但 `Δ_mismatch` 由 `0.6808` 跃升至 `0.8822`；
  - `T5_RBPF`：`R_Bayes = 0.9617 -> 0.9491`，`Δ_mismatch` 由 `0.6157` 升至 `0.7431`（在 `k=38` 处相比 `T0` 压低失配 `-0.1391`）；
  - `T1_online`：在 `k=24` 与 `k=38` 处失配最低（`0.6506 -> 0.7871`，其中 `k=38` 总风险相对 `T0` 降低 `5.07%`）。
- **概率路径 NLL 与 90% 覆盖率 (`spon_joint_nll / cov90`)**：
  - `T0` 在 `k=24` 处达到最小 `1.5173`，在 `k=38` 升至 `1.5241`（`cov90 = 0.8569 -> 0.8512`）；
  - `T5_VB` 从 `k=4` (`1.5144, cov90=0.8369`) 持续改善至 `k=24` (`1.4914, cov90=0.8647`) 并在 `k=38` 保持 `1.4912 (cov90=0.8677)`；`T5_RBPF` 从 `k=4` (`1.5209`) 改善至 `k=24` (`1.4954`) 与 `k=38` (`1.4963, cov90=0.8626`)。
- **`random_nested` 策略对比**：所有 6 个实验臂在主切片上最优覆盖均为 `k* = 24`（`T0 = 1.6453 -> 1.7500`、`T1_online = 1.6152 -> 1.6613`、`T5_RBPF = 1.6553 -> 1.6922`），均高出同覆盖下的 `task_riccati_probe`；`T5` 在任意覆盖下亦稳定优于 `T0`。
- **120 秒敏感性切片 (`sensitivity_b120_m16 · task_riccati_probe`)**：`T0 / T3 / T5` 的 `k*` 均为 `24`（`T5_RBPF`: `1.9411 @ k=24 -> 2.0529 @ k=38`），仅 `T1_online` 在 `k=32` 处取得略低于 `k=24` 的 `1.9343`（vs `1.9356`），但到 `k=38` 同样回升至 `2.0034`。

## 3. 条件触发 `P0-B2` (`T5_Group4_VB` 四组空间重尾) 结果

由于主切片 `task_riccati_probe` 上 `T5_VB`（`1.5822 -> 1.7069`）与 `T5_RBPF`（`1.5774 -> 1.6922`）在 `k=24 -> 38` 均明显退化，严格满足预注册触发门限（`p0_b2_triggered = true`），自动对 38 锚区执行确定性 2×2 空间四象限分组（组规模 `[9, 10, 9, 10]`）的 `T5_Group4_VB` 滤波（`k ∈ {16, 24, 32, 38}`）：

| 切片 | $k=16$ (`online_r_real`) | $k=24$ | $k=32$ | $k=38$ | `spon_joint_nll @ 38` | `spon_cov90 @ 38` |
| --- | --- | --- | --- | --- | --- | --- |
| `primary_b180_m16` (`T5_Group4_VB`) | `1.6424` | **`1.5874`** | `1.6751` | `1.7197` | `1.4916` | `0.8693` |
| `sensitivity_b120_m16` (`T5_Group4_VB`) | `1.9693` | **`1.9439`** | `1.9838` | `2.0966` | `1.5444` | `0.8456` |

## 4. 对第 6.1 节科学假说的最终判别

**实证结果支持 6.1 节第二种可能（“稳健化有效，但未解决观测几何或结构失配”）**：
1. **高覆盖下的稳健化净收益确凿**：`T5_RBPF` 与 `T1_online` 在 `k >= 24` 下显著降低了真实失配增量 `Δ_mismatch` 与全 38 路 MSE，`T5` 还消除了高覆盖下高斯 `T0` 的路径 NLL 恶化；
2. **拐点未被移动**：全部六个时间尺度模型及 4 组空间重尾模型 `T5_Group4_VB` 的 `online_r_real` 均一致在 $k^\ast = 24$（饱和 $C^\ast = 16$）处达极小值并在 $k=32, 38$ 反弹，且黑窗 `gap30_r_real` 亦呈现完全同向的 $k^\ast=24$ 拐点（`T5_RBPF`: `1.5719 @ k=24 -> 1.6147 @ k=38`）；
3. **机理指向**：$k=24 \to 38$ 的失配抬升不能仅靠时间局部标量重尾（`T3/T5`）或粗粒度空间分组重尾（`T5_Group4`）消除，下一步若要继续推进高覆盖观测同化，应转向检查全脑空间观测几何、对齐矩阵 $H$ 或闭合动力学 $A_{\mathrm{S1}}$ 在增补边缘锚区时的前向失配。
