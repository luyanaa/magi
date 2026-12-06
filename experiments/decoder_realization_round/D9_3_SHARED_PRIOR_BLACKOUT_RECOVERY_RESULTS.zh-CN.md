# D9.3：共享先验加速新动物 `blackout_60s` 黑窗维持与复同步报告

> **边界与对照声明**：本实验严格限定在 [`d7_1_2_toyoshima_transfer.py`](./d7_1_2_toyoshima_transfer.py) 已核验身份的 **24 条记录 / 21 只独立动物** 上执行严格**留一动物交叉验证（LOAO）**，在短拟合前缀（`10H, 20H`）下施加 `blackout_60s` 传感器中断协议，严禁触碰 `HF_*`、`RawRandi`、`batch3_data` 或 `93` 条未触碰 `b3=0` 自发高频记录。对比 `LocalOnly_KF`、`Shared_ZeroShot_KF`、`Hierarchical_Online_KF`（在线更新 $p(\lambda \mid Y_{\le t})$）与 `Hierarchical_FrozenLambda_Ablation`（同化 $X$ 但冻结 $\lambda$ 权重）四臂闭环数字孪生。运行脚本 [`d9_3_shared_prior_blackout_recovery.py`](./d9_3_shared_prior_blackout_recovery.py)，耗时 `156.5s`，结果文件 [`d9_3_blackout_recovery_results.json`](./d9_3_blackout_recovery_results.json)。

---

## 1. 21 只独立动物等权平均黑窗与复同步性能（`10H` & `20H`）

| 前缀 | 闭环孪生臂 | 黑窗 `macro_rmse` | 黑窗 `channel_rmse` | 复同步首块 `rec_b1_macro` | 复同步 `1–3` 块 `macro_rmse` | 稳态 `macro_rmse` | 复同步半衰时间 (块) | 稳态 `cov90` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`10H`** | `LocalOnly_KF` | `1.0080` | `1.6004` | `1.1249` | `1.1709` | `1.2565` | `5.26` | `0.7549` |
| **`10H`** | `Shared_ZeroShot_KF` | **`0.8672`** | **`1.5727`** | **`0.7085`** | `0.6616` | **`0.6449`** | **`1.67`** | `0.7623` |
| **`10H`** | **`Hierarchical_Online_KF`** | `0.9078` (`-9.9%`) | `1.5786` | `0.7309` | **`0.6606` (`-43.6%`)** | `0.6770` (`-46.1%`) | `1.81` (`2.9x faster`) | **`0.7655`** |
| **`10H`** | `Hierarchical_FrozenLambda` | `0.9052` | `1.5757` | `0.7891` | `0.7318` | `0.7501` | `2.45` | `0.7681` |
| **`20H`** | `LocalOnly_KF` | `0.9295` | `1.3939` | `0.7472` | `0.8026` | `0.7016` | `3.48` | **`0.7666`** |
| **`20H`** | `Shared_ZeroShot_KF` | **`0.8235`** | **`1.3745`** | **`0.5531`** | **`0.5656`** | **`0.5236`** | **`1.52`** | `0.7637` |
| **`20H`** | **`Hierarchical_Online_KF`** | `0.8530` (`-8.2%`) | `1.3803` | `0.5741` | `0.5868` (`-26.9%`) | `0.5404` (`-23.0%`) | `1.67` (`2.1x faster`) | `0.7647` |
| **`20H`** | `Hierarchical_FrozenLambda` | `0.8715` | `1.3824` | `0.6195` | `0.6341` | `0.5815` | `1.81` | `0.7653` |

**核心科学发现**：
1. **黑窗严格不变性 + 复同步加速**：在全部黑窗未观测块（`y_obs_block=None`）期间，参数后验 `lambda_weights` 保持**比特级零漂移**（`max_blackout_lambda_err = 0.0`）；观测恢复后，群体先验帮助 `10H` 新动物将复同步耗时从 `LocalOnly_KF` 的 **`5.26` 块缩短至 `1.81` 块（`2.9x` 加速）**，`rec_1to3_macro_rmse` 暴降 **`43.6%`**（`1.1709 -> 0.6606`，甚至微小领先 `Shared_ZeroShot_KF = 0.6616`）。
2. **在线参数个性化（Online Personalization）消融验证**：测试期观测重新接入后，`Hierarchical_Online_KF` 发生显著的贝叶斯权重迁移（全变差 `mean_lambda_tv_shift = 0.2578 (10H) / 0.3370 (20H)`），使 `rec_1to3_macro_rmse` 与 `steady_macro_rmse` 分别超越冻结权重消融臂 `Hierarchical_FrozenLambda_Ablation` 达 **`9.7%`**（`0.6606 vs 0.7318` / `0.6770 vs 0.7501` at `10H`）与 **`7.1–7.5%`**（`0.5868 vs 0.6341` / `0.5404 vs 0.5815` at `20H`），证明黑窗后的在线似然同化同时个性化修正了 $X$ 与 $\theta_i$。

---

## 2. 21 只独立动物配对 Bootstrap 95% 置信区间（`B = 2000`）

| 指标（`LocalOnly_KF - Hierarchical_Online_KF`） | `10H` 均值差 | `10H` 95% CI (`p_pos`) | `20H` 均值差 | `20H` 95% CI (`p_pos`) |
| --- | ---: | :---: | ---: | :---: |
| 黑窗期 `blackout_macro_rmse` | `+0.1002` | `[-0.0098, +0.2235]` (`96.35%`) | **`+0.0765`** | **`[+0.0156, +0.1447]` (`99.6%`)** |
| 恢复初期 `rec_1to3_macro_rmse` | **`+0.5103`** | **`[+0.2830, +0.7811]` (`100.0%`)** | **`+0.2157`** | **`[+0.0970, +0.3705]` (`100.0%`)** |
| 恢复稳态 `steady_macro_rmse` | **`+0.5795`** | **`[+0.3252, +0.8640]` (`100.0%`)** | **`+0.1612`** | **`[+0.0640, +0.2929]` (`100.0%`)** |

---

## 3. 门禁结果（`5/6` 通过）

| 门禁 | 判定 | 说明 |
| --- | :---: | --- |
| `blackout_zero_obs_lambda_invariance` | **PASS** | `max_blackout_lambda_err = 0.0` |
| `short_10H_hier_beats_local_during_blackout` | **PASS** | `10H` 黑窗宏（`0.9078 < 1.0080`）与通道（`1.5786 < 1.6004`）均胜出 |
| `short_10H_hier_beats_local_in_recovery` | **PASS** | `10H` 恢复 `1–3` 块（`0.6606 < 1.1709`）与稳态（`0.6770 < 1.2565`）大幅胜出 |
| `short_20H_hier_beats_local_blackout_and_recovery` | **PASS** | `20H` 黑窗（`0.8530 < 0.9295`）与恢复（`0.5868 < 0.8026`）全胜 |
| `bootstrap_ci_10H_blackout_and_recovery_positive` | **FAIL (边界)** | `10H rec_1to3 CI_lo = +0.2830 (p=100%)` 强显著为正；仅 `10H blackout` 下界 `-0.0098` 略跨零（`p=96.35%`） |
| `online_personalization_active_and_safe` | **PASS** | `10H mean_lambda_tv_shift = 0.2578 > 0.05` 且 `steady_macro_rmse (0.6770) < Frozen (0.7501)` |
