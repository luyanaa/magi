# Toyoshima B1 真实训练结果

_本报告记录已完成的 normative production 真实训练及四折 no-refit replay；记录内的 JSON/NPZ 是数值与身份的权威来源。_

---

## 执行状态

真实训练已按冻结的完整生产 profile 完成，命令 exit 0；记录 `6`、`4` 均为 `ok`，共四个 outer fold。四折 replay 均不 refit，且重新计算的 score/MC/PIT 数组、存储 score summary 与 fold summary 全部匹配。运行身份、授权文字、命令、runtime 与每折 replay 结果见 [`execution_record.json`](training_run_current_readiness/execution_record.json)；实际 train 汇总见 [`training_summary.json`](training_run_current_readiness/training_summary.json)。train 合并 stdout/stderr 与 exit receipt 分别为 [`training_run_current_readiness.execution.log`](training_run_current_readiness.execution.log) 与 [`training_run_current_readiness.execution.exit`](training_run_current_readiness.execution.exit)。

| record | outer fold 1：origins（按 cycle） | outer fold 2：origins（按 cycle） | fold 状态 | replay |
|---|---|---|---|---|
| `6` | 627（342, 285） | 1654（342, 343, 342, 343, 284） | 2/2 `ok` | 2/2 匹配 |
| `4` | 628（343, 285） | 1656（343, 342, 343, 343, 285） | 2/2 `ok` | 2/2 匹配 |

所有四折的 7 个 two-step law 的 NLL/ES 均为 `ok`；没有 unsupported cycle、supported-cycle failure、sampling failure 或 record/fold failure。native NLL 与 Rosenblatt PIT 报告项也均有输出且状态 `ok`。这些是运行完整性/报告状态，不是科学验收。

## 冻结 paired-risk 结果

下列差值均为 `metric(first) - metric(second)`；负值表示 first 的 loss 较低。record 内跨七个不同 test cycles 等权汇总，`negative/valid` 是负差值 cycle 数/有效 cycle denominator；不是 frame-level 检验，也不是独立动物数。两个 record 不合并。

### Primary：`state_composed_2h - state_direct_2h`

| Record | Metric | Cycle-equal mean | Cycle median | Negative / valid cycles |
|---|---|---:|---:|---:|
| `6` | NLL | -0.44512277321039384 | -0.0176929505026846 | 5/7 |
| `6` | ES | -0.004962581967982192 | -0.0039575374582847545 | 5/7 |
| `4` | NLL | -0.06692829932955911 | -0.07035705910493362 | 6/7 |
| `4` | ES | -0.00632238800560495 | -0.004530998756991367 | 6/7 |

折间结果单独保留；cycle support 与 test origins 见上表。负差值计数并非一致优势：record `6` outer fold 1 的 NLL mean 为正，而 outer fold 2 的 NLL cycle 差值为负 5/5。特别是 record `6` cycle `12` 的 NLL 差值为 `-2.654026019818872`，明显拉动该记录的七周期均值；不能将均值描述为均匀跨周期优势。

| Record/fold | ΔNLL：mean / median / negative-valid | ΔES：mean / median / negative-valid |
|---|---:|---:|
| `6` / 1 | 0.022897219514098066 / 0.022897219514098066 / 0/2 | -0.0016924922226805306 / -0.0016924922226805306 / 1/2 |
| `6` / 2 | -0.6323307703001906 / -0.09331396540865189 / 5/5 | -0.006270617866102857 / -0.0039575374582847545 / 4/5 |
| `4` / 1 | -0.03847754726572217 / -0.03847754726572217 / 1/2 | -0.011919316045155892 / -0.011919316045155892 / 1/2 |
| `4` / 2 | -0.07830860015509389 / -0.07035705910493362 / 5/5 | -0.004083616789784572 / -0.004530998756991367 / 5/5 |

### 其余冻结参考配对

每个 pair 在每个 record 的七个计划 test cycles 上均为 7/7 有效；cycle support 依 fold 列于上表。各折逐 cycle 原值、support、缺失原因和 summary scope 均保留在 record summary JSON。

#### Record `6`

| Frozen pair | Metric | Cycle-equal mean | Cycle median | Negative / 7 cycles |
|---|---|---:|---:|---:|
| `state_plus_Y_GMM_direct_2h - fullY_GMM_direct_2h` | NLL | 0.14255119249114578 | -0.03867764505916904 | 4/7 |
| `state_plus_Y_GMM_direct_2h - fullY_GMM_direct_2h` | ES | 0.004213600429038146 | -0.0016945612084328099 | 4/7 |
| `state_direct_2h - fullY_GMM_direct_2h` | NLL | 0.051407542025930404 | -0.40254215605116084 | 5/7 |
| `state_direct_2h - fullY_GMM_direct_2h` | ES | -0.03657258942265592 | -0.02399639435227796 | 4/7 |
| `state_composed_2h - fullY_GMM_direct_2h` | NLL | -0.39371523118446333 | -0.3815457198831709 | 5/7 |
| `state_composed_2h - fullY_GMM_direct_2h` | ES | -0.041535171390638115 | -0.030006469319503015 | 4/7 |
| `state_composed_2h - fullY_Ridge_direct_2h` | NLL | -0.6525254902088207 | -0.5971716293788525 | 5/7 |
| `state_composed_2h - fullY_Ridge_direct_2h` | ES | -0.03676805362531172 | -0.034242565904470945 | 5/7 |
| `fullY_GMM_direct_2h - fullY_Ridge_direct_2h` | NLL | -0.25881025902435734 | 0.14358115237644986 | 2/7 |
| `fullY_GMM_direct_2h - fullY_Ridge_direct_2h` | ES | 0.004767117765326393 | 0.01436461177115822 | 1/7 |
| `clock_product_2h - clock_direct_2h` | NLL | 2.17111052276282 | 1.6179522054387725 | 0/7 |
| `clock_product_2h - clock_direct_2h` | ES | -0.054398090315693905 | -0.028557082078856766 | 6/7 |
| `state_composed_2h - clock_product_2h` | NLL | -4.238163983763937 | -4.210889258582645 | 6/7 |
| `state_composed_2h - clock_product_2h` | ES | -0.694830365757521 | -0.5805311519860537 | 7/7 |

#### Record `4`

| Frozen pair | Metric | Cycle-equal mean | Cycle median | Negative / 7 cycles |
|---|---|---:|---:|---:|
| `state_plus_Y_GMM_direct_2h - fullY_GMM_direct_2h` | NLL | 0.005625224566076392 | -0.012536392133047691 | 4/7 |
| `state_plus_Y_GMM_direct_2h - fullY_GMM_direct_2h` | ES | 0.01152807589778986 | 0.007528770142748553 | 3/7 |
| `state_direct_2h - fullY_GMM_direct_2h` | NLL | -0.34220096651935855 | -0.29778156122430577 | 6/7 |
| `state_direct_2h - fullY_GMM_direct_2h` | ES | -0.052138080513419185 | -0.06653471277034817 | 6/7 |
| `state_composed_2h - fullY_GMM_direct_2h` | NLL | -0.4091292658489178 | -0.38920514382974924 | 5/7 |
| `state_composed_2h - fullY_GMM_direct_2h` | ES | -0.05846046851902414 | -0.06849971965401003 | 6/7 |
| `state_composed_2h - fullY_Ridge_direct_2h` | NLL | -0.2832460922410203 | -0.2727858316144205 | 5/7 |
| `state_composed_2h - fullY_Ridge_direct_2h` | ES | -0.03387133929132164 | -0.04410342289583258 | 6/7 |
| `fullY_GMM_direct_2h - fullY_Ridge_direct_2h` | NLL | 0.12588317360789744 | 0.14761477464984551 | 1/7 |
| `fullY_GMM_direct_2h - fullY_Ridge_direct_2h` | ES | 0.024589129227702494 | 0.015556337608310988 | 1/7 |
| `clock_product_2h - clock_direct_2h` | NLL | 2.2110209772748775 | 2.2063377591623468 | 0/7 |
| `clock_product_2h - clock_direct_2h` | ES | 0.024393038737579982 | 0.018222245966315942 | 0/7 |
| `state_composed_2h - clock_product_2h` | NLL | -4.648946800826674 | -4.7663540320263555 | 7/7 |
| `state_composed_2h - clock_product_2h` | ES | -0.5719544362977516 | -0.5481877727785311 | 7/7 |

历史相关的冻结对比 `state_plus_Y_GMM_direct_2h - fullY_GMM_direct_2h` 在两条记录的七周期平均 NLL/ES 差值均为正（`6`：+0.14255119249114578 / +0.004213600429038146；`4`：+0.005625224566076392 / +0.01152807589778986）。周期级符号并不一致；这既不是普遍的历史净收益，也不是因果历史消融。

## ED、PIT 与拟合诊断

### Energy distance（ED）

现有 `energy_distance` 字段比较 `state_composed_2h` 与 `state_direct_2h`。所列周期均有支持且状态为 `ok`；这里按存储值报告，不进行跨周期检验或设定通过阈值。

| Record/fold | Cycle | ED | Support |
|---|---:|---:|---:|
| `6` / 1 | 10 | 0.009823776947594938 | 342 |
| `6` / 1 | 11 | 0.005629656582099011 | 285 |
| `6` / 2 | 12 | 0.021327221879198516 | 342 |
| `6` / 2 | 13 | 0.014822502854155642 | 343 |
| `6` / 2 | 14 | 0.006756652468041076 | 342 |
| `6` / 2 | 15 | 0.0074553891193868405 | 343 |
| `6` / 2 | 16 | 0.005199245902450547 | 284 |
| `4` / 1 | 10 | 0.011846577520884735 | 343 |
| `4` / 1 | 11 | 0.0062944947165520185 | 285 |
| `4` / 2 | 12 | 0.008897263686528713 | 343 |
| `4` / 2 | 13 | 0.007032127747525601 | 342 |
| `4` / 2 | 14 | 0.006575320084195221 | 343 |
| `4` / 2 | 15 | 0.008728299885470503 | 343 |
| `4` / 2 | 16 | 0.008421609494393335 | 285 |

### Rosenblatt PIT coverage

两个主要 6D law 在所有折的 PIT 报告状态均为 `ok`。下表汇总各折六个坐标及测试周期上 `central_coverage.proportion` 字段的最小值–最大值；完整 10-bin 计数及逐周期/坐标数值保留在 fold summary 中。这些描述性范围不证明预测已校准。

| Record/fold | Law | 50% coverage range | 80% coverage range | 90% coverage range |
|---|---|---:|---:|---:|
| `6` / 1 | composed | 0.392–0.604 | 0.594–0.877 | 0.643–0.954 |
| `6` / 1 | direct | 0.374–0.582 | 0.576–0.863 | 0.640–0.937 |
| `6` / 2 | composed | 0.281–0.685 | 0.535–0.945 | 0.649–0.980 |
| `6` / 2 | direct | 0.266–0.673 | 0.520–0.945 | 0.624–0.980 |
| `4` / 1 | composed | 0.463–0.719 | 0.805–0.930 | 0.898–0.979 |
| `4` / 1 | direct | 0.437–0.716 | 0.723–0.930 | 0.854–0.975 |
| `4` / 2 | composed | 0.456–0.671 | 0.781–0.927 | 0.889–0.988 |
| `4` / 2 | direct | 0.434–0.665 | 0.751–0.939 | 0.880–0.988 |

### 选定配置、温度与 EM 起始诊断

对于每个拟合 head，`K` 取自 `selected_configuration.components`，`eta` 是选定的 GMM 正则化，`lambda` 是 Ridge 正则化。`T_inner` 为 `selected_configuration.temperature`；`T_final` 为 final calibration 后持久化在 `fit_heads[*].temperature` 的值。下表直接读取各折 parameter JSON，温度显示为六位小数（原始精度以链接 JSON 为准）；两种温度对应管线中不同阶段。

| Fitted head | Record 6 / fold 1 | Record 6 / fold 2 | Record 4 / fold 1 | Record 4 / fold 2 |
|---|---|---|---|---|
| `state_h` | K1, η0.05; Tᵢ0.501187→Tᶠ0.630957 | K1, η0.05; Tᵢ0.630957→Tᶠ0.749894 | K1, η0.05; Tᵢ1.258925→Tᶠ0.794328 | K1, η0.05; Tᵢ0.794328→Tᶠ0.562341 |
| `clock_h` | K1, η0.5; Tᵢ0.316228→Tᶠ0.398107 | K1, η1.0; Tᵢ0.473151→Tᶠ0.630957 | K2, η1.0; Tᵢ1.258925→Tᶠ1.333521 | K1, η0.1; Tᵢ1.412538→Tᶠ0.668344 |
| `state_direct_2h` | K1, η0.05; Tᵢ0.530884→Tᶠ0.630957 | K1, η0.05; Tᵢ0.630957→Tᶠ0.707946 | K1, η0.05; Tᵢ1.122018→Tᶠ0.794328 | K1, η0.05; Tᵢ0.794328→Tᶠ0.595662 |
| `state_plus_Y_GMM_direct_2h` | K1, η0.05; Tᵢ1.122018→Tᶠ0.944061 | K1, η0.05; Tᵢ0.944061→Tᶠ0.944061 | K1, η0.1; Tᵢ1.122018→Tᶠ0.749894 | K1, η0.05; Tᵢ0.944061→Tᶠ0.707946 |
| `fullY_GMM_direct_2h` | K1, η0.05; Tᵢ1.122018→Tᶠ0.891251 | K1, η0.05; Tᵢ0.891251→Tᶠ0.944061 | K1, η0.05; Tᵢ1.412538→Tᶠ0.944061 | K1, η0.05; Tᵢ0.944061→Tᶠ0.668344 |
| `fullY_Ridge_direct_2h` | λ1.0; Tᵢ1.258925→Tᶠ1.059253 | λ0.1; Tᵢ1.496236→Tᶠ1.412538 | λ0.1; Tᵢ1.883649→Tᶠ1.258925 | λ1.0; Tᵢ1.258925→Tᶠ0.749894 |
| `clock_direct_2h` | K1, η0.05; Tᵢ0.421697→Tᶠ0.562341 | K2, η0.05; Tᵢ0.749894→Tᶠ1.122018 | K1, η0.05; Tᵢ1.678804→Tᶠ1.188502 | K1, η0.05; Tᵢ1.188502→Tᶠ0.562341 |

除 record `6` fold 2 的 `clock_direct_2h` 和 record `4` fold 1 的 `clock_h` 选为 K2 外，其余选定 GMM configuration 均为 K1。这是超参数选择结果，不是发现多峰、状态切换或机制的证据。28 个 final calibration 均为 `ok`、无温度网格边界标记且 `warning: null`；没有边界警告并不证明校准良好。

序列化的 EM start 诊断最多迭代 500 次，包含 converged 与 finite-at-cap starts。计数覆盖各折所有持久化的模型起始记录，包括候选审计尝试；并非只统计最终选中模型，也不决定选定配置。

| Record/fold | Converged starts | `finite_at_iteration_cap` starts |
|---|---:|---:|
| `6` / 1 | 223 | 17 |
| `6` / 2 | 224 | 24 |
| `4` / 1 | 231 | 17 |
| `4` / 2 | 224 | 16 |
| **Total** | **902** | **74 of 976** |

## 解释边界

primary composed-vs-direct 对比不是历史消融：两个 law 都使用相同状态上下文 `S=(x_t,x_{t-29})`。某一 law 的 held-out 风险较低，不证明两分布相等、不证明诸如 `T2 ≈ T1²` 的关系，也不证明物理/Markov closure。有限模型族容量与估计方差仍是竞争性解释；这些结果不能识别因果或机制效应。

两条记录保持分开。七个周期是记录内支持，不是七只动物。未报告 IID frame/cycle 检验、bootstrap、p 值、跨记录合并分数、动物迁移主张或统一科学验收。数值结果与 replay 一致性不证明科学 efficacy、closure、长期稳定性、B2、PSD/Lyapunov 性质或闭环安全。

## 运行产物

| Record/fold | Parameters | Test arrays | Fold summary | No-refit replay |
|---|---|---|---|---|
| `6` / 1 | [JSON](training_run_current_readiness/record_6_outer_1_parameters.json) | [NPZ](training_run_current_readiness/record_6_outer_1_test_artifacts.npz) | [JSON](training_run_current_readiness/record_6_outer_1_summary.json) | [result](training_run_current_readiness/replay_record_6_outer_1/replay_result.json) · [NPZ](training_run_current_readiness/replay_record_6_outer_1/replay_test_artifacts.npz) |
| `6` / 2 | [JSON](training_run_current_readiness/record_6_outer_2_parameters.json) | [NPZ](training_run_current_readiness/record_6_outer_2_test_artifacts.npz) | [JSON](training_run_current_readiness/record_6_outer_2_summary.json) | [result](training_run_current_readiness/replay_record_6_outer_2/replay_result.json) · [NPZ](training_run_current_readiness/replay_record_6_outer_2/replay_test_artifacts.npz) |
| `4` / 1 | [JSON](training_run_current_readiness/record_4_outer_1_parameters.json) | [NPZ](training_run_current_readiness/record_4_outer_1_test_artifacts.npz) | [JSON](training_run_current_readiness/record_4_outer_1_summary.json) | [result](training_run_current_readiness/replay_record_4_outer_1/replay_result.json) · [NPZ](training_run_current_readiness/replay_record_4_outer_1/replay_test_artifacts.npz) |
| `4` / 2 | [JSON](training_run_current_readiness/record_4_outer_2_parameters.json) | [NPZ](training_run_current_readiness/record_4_outer_2_test_artifacts.npz) | [JSON](training_run_current_readiness/record_4_outer_2_summary.json) | [result](training_run_current_readiness/replay_record_4_outer_2/replay_result.json) · [NPZ](training_run_current_readiness/replay_record_4_outer_2/replay_test_artifacts.npz) |

record-level 汇总见 [`record_6_summary.json`](training_run_current_readiness/record_6_summary.json) 和 [`record_4_summary.json`](training_run_current_readiness/record_4_summary.json)。Replay stdout/stderr 与 exit receipts 保存在 run 目录旁，文件名为 `replay_record_<id>_outer_<fold>.execution.log` 和 `.execution.exit`。