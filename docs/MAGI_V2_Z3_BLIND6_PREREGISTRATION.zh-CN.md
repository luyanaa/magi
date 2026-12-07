# MAGI v2｜`Z3` Palieri 6 盲测独立鱼群预注册确认方案

> **预注册声明**：本方案在执行任何一条盲测鱼策略打分、建模拟合或黑窗恢复评估前锁定（基于 Gate 1/2 仅元数据与 `/traces` 完整性审计表）。研究运行于独立分支 `exp/magi-v2-sync-objective`；`master`（`70d4626`）、`short_trials/*/imaging/salt/` 及 ZAPBench `taxis` 均保持严格未触碰/封存。

---

## 1. 盲测队列与 Gate 1/2 入库审计（`/Users/yanlu/Library/Caches/magi-zebrafish-crossfish/palieri-10281421-blind6/blind6_intake.json`）

- DOI：`10.5281/zenodo.10281421`（`modality = temperature`）
- 独立个体去重校验：`n_fish = 6`、`distinct_fish_ids = 5`（`"1"` 在 `2021-05-04` 与 `2021-05-14` 各自独立实验）、`distinct_fish_identities = 6`、`distinct_fish_session_pairs = 6`、`any_dev_fish_overlap = False`（开发集为 `5112020_f0_ok` / `201105_f2` / `184742` 与 `5112020_f1_ok` / `201105_f3` / `195205`）。
- 全部 6 条盲测鱼时钟为 `z_scan_hz = 2.0 Hz`（`dt_s = 0.50 s`、`n_planes = 27`、`clock_rel_err = 0.0`），数据集均为 `/traces`（`float32`，`roi_by_time`），且 `all_gate1_4608_rois_pass = True`。

| `fish_key` | `trial_type` | `fish_id` | 采集日期 | `session_id` | 时长 (s) | `/traces` Shape | 全有限行 | 全 NaN 行 | 混合 NaN 行 | 全零行 | 唯一有效 ROI | 信号分位 (`min / p01 / med / p99 / max`) |
| --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `6112020_f2_ok` | `long_trials` | `2` | `2020-11-06` | `143245` | 3780.03 | `[22271, 7560]` | 22,271 | 0 | 0 | 2,021 | 20,250 | `0.0 / 0.0 / 104.156 / 312.519 / 3377.828` |
| `short_fish_0` | `short_trials` | `210504_f0` | `2021-05-04` | `120455` | 2400.02 | `[59608, 4800]` | 41,707 | 17,901 | 0 | 0 | 41,707 | `0.0 / 419.188 / 485.357 / 647.647 / 1170.667` |
| `short_fish_1` | `short_trials` | `1` | `2021-05-04` | `173259` | 2400.02 | `[65372, 4800]` | 43,459 | 21,913 | 0 | 0 | 43,459 | `0.0 / 421.067 / 493.500 / 739.639 / 3564.143` |
| `short_fish_2` | `short_trials` | `210514_f0` | `2021-05-14` | `175131` | 2400.05 | `[54387, 4800]` | 36,798 | 17,589 | 0 | 0 | 36,798 | `0.0 / 439.250 / 519.916 / 689.585 / 1600.200` |
| `short_fish_3` | `short_trials` | `1` | `2021-05-14` | `184351` | 2400.00 | `[77981, 4800]` | 58,034 | 19,947 | 0 | 0 | 58,034 | `0.0 / 440.333 / 522.739 / 725.833 / 3335.833` |
| `short_fish_4` | `short_trials` | `210608_f0` | `2021-06-08` | `151212` | 2400.03 | `[55971, 4800]` | 43,864 | 12,107 | 0 | 0 | 43,864 | `0.0 / 411.333 / 449.472 / 527.926 / 2329.214` |

---

## 2. 冻结预处理、ROI 过滤与时长分段规则

1. **规范顺序**：`BLIND6_FISH = ("6112020_f2_ok", "short_fish_0", "short_fish_1", "short_fish_2", "short_fish_3", "short_fish_4")`；按 SHA-256 校验 `traces.h5` 后转置为 `(T, N_ROI)` `float32`。
2. **整行 NaN / 零方差因果过滤**：
   - 仅利用训练段 `raw[:train_end]` 执行已冻结的 `filter_train_rois(raw_all, train_end)`（全有限、`std > 1e-6` 及 `blake2b-16` 去重）。
   - 因 Gate 1/2 已确认所有 6 条鱼 `mixed_rows == 0`，在抽取互不相交的 `4,608` 个细胞（`DESIGN_CELLS = 4,096`、`TASK_PROBES = 512`、`ELIGIBLE_CELLS = 3,584`、`UNSEEN_PROBES = 512`）后额外断言全时段 `np.all(np.isfinite(raw_sel))`。
3. **等比例因果分段（`3 : 1 : 2 = 50% / 16.7% / 33.3%`）**：
   - `T = 7560`（`6112020_f2_ok`）：`train_end = 3780`、`val_end = 5040`、`eval_end = 7560`、`n_win = 2520 // 155 = 16` 个独立 `155` 帧（`77.5 s`）窗口；前缀不变性审计截断点 `cut = 5140`。
   - `T = 4800`（`short_fish_0..4`）：`train_end = 2400`、`val_end = 3200`、`eval_end = 4800`、`n_win = 1600 // 155 = 10` 个独立 `155` 帧（`77.5 s`）窗口；前缀不变性审计截断点 `cut = 3300`。
   - **盲测总独立黑窗数**：`16 + 5 × 10 = 66` 个评估窗口（`WARM = 30`、`GAPS = (6, 11, 22, 44, 88)`、`EARLY = 10`（`5.0 s`）、`RESTORE = 37`（`18.5 s`）、`RECOVERY_RMS = 0.10`、`RECOVERY_STREAK = 5`）。
4. **独立盲测随机种子**：`BLIND6_SEED = 20261400`；第 `i` 条鱼种子 `BLIND6_SEED + i`；随机对照种子 `RANDOM_SEEDS = tuple(BLIND6_SEED + 100 + j for j in range(8))`。

---

## 3. 冻结臂、实验机制与候选策略

- **两条严格 Level-2 因果预处理臂**：`raw_slow_drift`（显式 `4` 维慢漂移子空间 + `60` 维快动态，总秩 `RANK = 64`）与 `causal_ewma`（`tau = 180 s`，`RANK = 64`）。
- **主非饱和机制 `X-B (2 Hz, k=70, ref=140)`**（物理信息预算 `140 ch/s`，对齐 ZAPBench `128 ch @ 1.094 Hz`）：
  - 全空窗名义恢复（`GAPS = (6, 11, 22, 44, 88)`）及最长空窗 `gap=88` 下的 `2.0 s` 突发掉帧压力测试（全部 `21` 种 `combinations(range(7), 2)` 掉帧位置组合）：
    - `master` 冻结基线与策略：`fixed_random (70)`、`rotating_random (70)`、`fixed_riccati (70)`、`scheduled_riccati (70)`（即 `sched_est`）、`scheduled_ack_cursor (70)`、`fixed_random_ref (140)`；
    - `Z1-S` 分支候选（`gap=88` 名义 + `2.0 s` 掉帧）：`sched_joint_a0.50`（`mode="joint", alpha=0.50, switch_pen=0.0`）、`pareto_a0.50_sw0.05`（`mode="joint", alpha=0.50, switch_pen=0.05`）、`sched_sync_op`（`mode="sync_op", switch_pen=0.0`）。
- **对照复现机制 `X-A (2 Hz, k=128, ref=256)`**：
  - 全空窗名义恢复：`fixed_random (128)`、`rotating_random (128)`、`fixed_riccati (128)`、`scheduled_riccati (128)`、`fixed_random_ref (256)`。
- **核心观测指标**（主面板为 `512` 个独立未见探针 `unseen`；次面板同步记录 `512` 个任务探针 `task`）：
  `early_rmse`、`full_rmse`、`weak16_rmse`、`fast_recovery_rate`、`empirical_j_sync`、`nominal_j_sync_op`、`empirical_j_gain_inj`、`mismatch_excess_j`、`switch_rate`。

---

## 4. 预注册验证假说与判定标准（H1–H5）

| 假说 | 检验内容 | 判定标准（双因果臂 `raw_slow_drift` 与 `causal_ewma`） |
| --- | --- | --- |
| **H1（`X-B` 主优效）** | `scheduled_riccati (70)` vs 随机策略 | 在两条因果臂中，相对 `fixed_random (70)` 在 Unseen Early RMSE 与 Empirical $J_{\mathrm{sync}}$ 上达到 **`6/6` 条鱼全胜**（精确单边符号检验 $p = 1/64 = 0.015625$）且均值 Early RMSE 降幅 $\ge 5\%$；同时相对 `rotating_random (70)` 在两指标上达到 $\ge 5/6$ 胜。 |
| **H2（2× 带宽等效）** | `k` 路调度 vs `2k` 路随机参考 | `scheduled_riccati` 在 `X-B (70 vs 140)` 与 `X-A (128 vs 256)` 上均在 Unseen Early RMSE 优于 `2k` 路 `fixed_random_ref` 至少 **`5/6` 条鱼**。 |
| **H3（`2.0 s` 掉帧压力）** | `scheduled_ack_cursor (70)` 掉帧鲁棒性 | 在 `21` 组 `2.0 s` 掉帧组合下，`scheduled_ack_cursor` 相对 `fixed_random (70)` 在 Unseen Early RMSE 与 Empirical $J_{\mathrm{sync}}$ 达到 **`6/6` 胜**，且在 Empirical $J_{\mathrm{sync}}$ 与快恢率上均优于不感知 ACK 的 `scheduled_riccati`。 |
| **H4（`Z1-S` 样本外泛化）** | 同步收缩算子 $M_T$ 与 Pareto 权衡 | **H4a**：名义恢复中 `sched_joint_a0.50` 相对 `scheduled_riccati` 同时降低 Early RMSE 与 Empirical $J_{\mathrm{sync}}$ 至少 **`5/6` 条鱼**；<br>**H4b**：`pareto_a0.50_sw0.05` 将换道率相对 `scheduled_riccati` 压低 $\ge 40\%$，同时维持不劣/更优的 Early RMSE 与 `2.0 s` 掉帧快恢率；<br>**H4c（机理检验）**：掉帧下 `sched_sync_op` 的实测增益差注入 $\Delta K$ 均严格高于 `scheduled_riccati` 至少 **`5/6` 条鱼**。 |
| **H5（因果性与结构审计）** | Level-2 严格因果与结构稳健性 | `6/6` 条鱼两条因果臂的未来帧扰动最大过去偏差严格为 `0.0`（`strictly_causal = True`）；完整记录 OU $\tau$ 谱、`long_trials`（`n=1`）vs `short_trials`（`n=5`）分层对照及精确符号检验 $p$ 值。 |
