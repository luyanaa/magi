# Toyoshima 连续 RIMR/RMED 模式转移密度 —— 真实 full LOAO 结果

_状态：Gate 1 已通过独立数值/管线审查并获执行放行；完整真实 LOAO 已完成；Gate 2 独立结果复算已通过技术审查（[`review/PHASE_B_REVIEW.zh-CN.md`](review/PHASE_B_REVIEW.zh-CN.md)、[`review/phase_b_review.json`](review/phase_b_review.json)）。本文只是实际运行产物的只读整理；技术复算通过不等于科学 PASS/统计显著性，也未改变模型/支持/估计量。_

## 0. 结论先行与数学对象

在固定 registered support（17 animals / 19 units / 1,176 rows）上，`Mt` 的平均 raw 坐标 `NLL_2` 比 `Mb` 低 `0.5395`，精确 mixture mean `MSE_2` 低 `0.3044`；source-calibrated persistence `P` 比 `Mb` 更低（`-0.6357`），`Mt` 相对 `P` 高 `+0.0962`。这是同一已暴露 cohort 的 fixed-policy 描述结果，不是 PASS、因果或独立复现。

数学对象：

- `Z ∈ R²` 是 ordered `[RIMR, RMED]` 两个 literal channel 的同一个 10 秒窗内 **processed ratio 窗均值**；不是 raw movie、YFP/CFP 原始像素或物理浓度。
- 共同上下文 `B = (g, sin φ_q, cos φ_q, elapsed_cycle)`；`Mb` 预测 `Y = Z_{j+1}` 的条件分布 `q_b(Y|B)`。
- `Mt` 在完全相同的 `B` 上增加 `d = Z_j − g_j`（`g` 已使用 `0..j` 的已见 prefix）；`q_t(Y|B,d)`。
- `P` 以 `g + ρ·d` 作为中心，再叠加一个 source-fitted 的统计 residual 分布：`q_P(Y|B,d) = q_e(Y − g − ρd | B)`。该 residual 分布只是拟合的 mixture density，不是白噪声、物理噪声或已识别的方差成分。

## 1. 执行 provenance（实际捕获）

```bash
REPO="/Users/yanlu/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com/マイドライブ/brain_moe_pinn"
"$REPO/.venv/bin/python" -B "$REPO/experiments/toyoshima_mode_transition_round/runner.py" fit --gate1
# cwd: $REPO
```

- 环境：`PYTHONDONTWRITEBYTECODE=1`；`OMP/OPENBLAS/MKL/VECLIB/NUMEXPR` threads 均为 1；单进程。
- 开始/结束（UTC）：2026-11-03T10:03:57.914230+00:00 / 2026-11-03T10:17:07.319725+00:00；运行 789.401 s；exit 0。
- 运行前后 4 个计算文件与 frozen protocol/design/manifest hash 完全一致（`hashes_unchanged=true`）。
- 完整 stdout/stderr：`receipts/fit_run.stdout.log`、`receipts/fit_run.stderr.log`；执行 receipt：`receipts/full_fit_execution.json`（内含精确 argv/cwd/env/UTC/exit/log hash）。
- 拟合前 `load_dataset` 重新校验冻结 manifest/协议与 20 个整文件 signal SHA，沿用历史 receipt 不改。

## 2. 支持与完成计数

- 固定支持：17 physical animals / 19 `animal×AN` units / 19 panel-supported records / 1,176 target rows。
- 83/83 inner pools `ok`；2,905/2,905 inner grid cells `ok`；19/19 outer pools `ok`；57 个 selected outer unit-family fits（19 units × Mb/Mt/P）。这 57 个模型集合共同产出三个 family 各 1,176 行，即 3,528 条 row-model predictions。
- 1,176/1,176 rows 对 `Mb`、`Mt`、`P` 全部评分；0 个 fit/unit/row 技术失败。
- `record 24`：`unsupported_joint_panel_missing_RIMR`，无 Z、无预测行、权重为 null；`record 23` 保留，`U_a=1, R_u=1, T=54`，row weight `0.0010893246187363833`（分母 918）。

## 3. 固定权重主/次分数（raw 坐标，越低越好）

| 量 | Mb | Mt | P |
|---|---|---|---|
| 固定权重 `NLL_2` 均值 | 1.054234831462536 | 0.5147268676126492 | 0.4185006034454325 |
| 精确 mixture mean `MSE_2` 均值 | 0.48806216919547574 | 0.1836592800675695 | 0.17132178269344414 |

固定支持配对差值（17 animals 等权）：

- `Δ_mode = NLL(Mt) − NLL(Mb) = -0.539507963849887`
- `Δ_persistence = NLL(P) − NLL(Mb) = -0.6357342280171038`
- `Δ_mode_vs_P = NLL(Mt) − NLL(P) = +0.0962262641672167`
- `Δ_MSE2 = MSE(Mt) − MSE(Mb) = -0.30440288912790625`

以上均为 fixed-support 描述值；本文不将其升级为 PASS、效应阈值或因果结论。

## 4. 按 AN / phase / animal 的描述值

AN 表是 **AN 内 unit 等权** 的描述统计：AN0 的 11 个 unit、AN1 的 8 个 unit 分别在层内等权平均，unit 内仍用固定 target row 权重。它**不是**把 registered primary 的 17-animal 行权重限制到单个 AN 后重归一化；physical animal 15 与 17 同时出现在两个 AN，因此 11/19、8/19 的加权表不能反推 primary 总均值。完整说明见 `receipts/report_stats.json` 的 `aggregation_note`。

| AN | units | NLL Mb | NLL Mt | NLL P | Δ_mode | Δ_P−Mb | Δ_Mt−P |
|---|---|---|---|---|---|---|---|
| AN0 | 11 | 1.095470 | 0.616187 | 0.575379 | -0.479283 | -0.520091 | +0.040808 |
| AN1 | 8 | 0.996253 | 0.358798 | 0.189688 | -0.637455 | -0.806565 | +0.169110 |

六相位 `Δ_mode`（每相位 17 animals）：phase0 `-0.589245`，phase1 `-0.469319`，phase2 `-0.451395`，phase3 `-0.569265`，phase4 `-0.544091`，phase5 `-0.613733`。

Per-animal `Δ_mode`：17/17 为负（描述性，不作 all-animal/stratum veto）；最不利 animal 2 为 `-0.303063`，最有利 animal 17 为 `-0.776143`。最大有限单行 NLL：Mb `5.356781`（animal 17 / record 19 / target 55），Mt `11.677055`（animal 5 / record 5 / target 25），P `6.749009`（同 animal 5 / record 5 / target 25）。最差动物均值 NLL 三者均为 animal 5。

## 5. Coverage（固定权重 pooled；by_animal/by_unit 计数与 missing reason 见 receipt）

| model | 50% RIMR | 50% RMED | 90% RIMR | 90% RMED |
|---|---|---|---|---|
| Mb | 0.505075 | 0.499573 | 0.894447 | 0.893339 |
| Mt | 0.645177 | 0.543635 | 0.924731 | 0.895759 |
| P | 0.613909 | 0.547844 | 0.899306 | 0.899547 |

全部 model × channel × 50/90 均为 `defined`；registered support 的 missing=0、unknown=0；19 units 的 required/valid/covered 计数完整。但这是 **marginal 区间覆盖率**，不是整体联合分布、条件分布或 calibration 的证明：`P` 的 90% marginal 约 0.90 并不等于联合/条件校准；中心 50% 的实际覆盖为 RIMR 61.4%（`Mb` 50.5%，`Mt` 64.5%），明显过覆盖，不能笼统称为 calibrated。

## 6. 选择的 η / ρ 与拟合诊断

- Mb：`η=1.0` 7 units，`η=0.1` 6，`η=0.05` 4，`η=0.5` 2。
- Mt：`η=0.05` 16，`η=0.1` 3。
- P：`ρ=0.75,η=0.25` 9；`ρ=1.0,η=0.5` 8；`ρ=0.75,η=0.1` 1；`ρ=1.0,η=0.05` 1。
- cache 中 2,962 个 model JSON 全部 `ok`（2,905 inner + 57 outer）；每个 fit 均有 8/8 valid starts；2,936 个 selected start `converged`，26 个在 500 次 cap 处 `not_converged`（按冻结规则仍为有效 finite SPD 迭代）；选中的 iterations 范围 4–500。
- `results.json` 的 `selected_models` 给出每个 outer model 的 cache key/file、AN、source pool animals/records；`record_ledger` 给出 20 slots；`linked_receipts` 给出 receipt 路径与 SHA，Gate 2 可直接复算。

## 7. 解释边界（必须同时保留）

- `Mt` 增加的是 **current prefix-background deviation d**，不是新增 older history；不能据此证明更早 history 或 Markov 机制。
- `MSE_2` 均值也改善（`Mb 0.4881`、`Mt 0.1837`），说明 **2D 下一窗均值的水平值**是可预测的，且主要可能来自 persistence。但本轮不应预设水平值均值不可预测；同时，`T−B` 的均值收益**不等于**已经找到超越 `P` 的增量/惊异（innovation/surprise）条件均值规律——本运行中 `T` 的平均 MSE/NLL 反而不如 `P`。均值改善也不等于联合校准。
- `P` 在本支持上优于 `Mb`，且选中 `ρ=0.75/1.0`；这是 source-calibrated persistence 的动态预测关联。`Mt` 未胜 `P`（+0.0962）不能当作“无动力学”的证据。
- 本管线未控制 static record variance、slow volatility、measurement/preprocessing 差异；`Mt` 的增益不能区分有序时间耦合与这些竞争解释，也不是内在控制律、生物机制或独立复现。
- 同一已暴露 cohort、processed observable、固定 K=2 条件密度 policy；不是新 cohort preregistration，不是 fresh confirmation，不改旧 metadata flags。
- 19 units 全支持；不做额外逐动物/stratum 效果 veto，不把描述性负值数量升级为科学 PASS。

## 8. 产物与 SHA

| 文件 | SHA-256（前 16） |
|---|---|
| `results.json` | `10e64e0daaf0aad5` |
| `receipts/fit_receipt.json` | `6e3a007fedabe8ad` |
| `receipts/full_fit_execution.json` | `fc98afeb83048a0f` |
| `receipts/report_stats.json`（只读统计；新增 aggregation_note，数值未变） | `797d55c93cb1fe0f` |
| `receipts/fit_run.stdout.log` | `c2dd680892ba8dd6` |
| `receipts/fit_run.stderr.log` | `79c2a0801c5d01c1` |
| `review/PHASE_A_REVIEW.zh-CN.md` | `184fd542f591effb` |
| `review/phase_a_review.json` | `231c9cafc0db1f21` |
| `review/PHASE_B_REVIEW.zh-CN.md` | `607c52d0d36cbbed` |
| `review/phase_b_review.json` | `8965f4f181a62f78` |

注：`receipts/report_stats.json` 中的 `gate2` 字段是统计捕获时点的状态（当时复算尚未完成）；最终 disposition 以 `review/phase_b_review.json` 的 `gate_outcome=pass` 为准，该统计 artifact 的数值与 SHA 不因此改写。

模型 JSON 位于 `cache/fits/AN{0,1}/**`，每文件自带 model/eta/rho/source/input/code identity。

## 9. 候选问题（仅建议；未冻结、未执行，本轮不新增统计或实验）

**H_mean（水平值/条件均值）。** 在固定 source-calibrated persistence 基线后，residual 的条件均值是否还能跨动物降低 `MSE_2`？该问题只问下一窗 2D 均值的增量可预测性，不涉及 shape。

**H_shape（中心化误差分布）。** 在各对照共享同一 source-fitted 条件均值、且控制仅由 `0..j` 构造的 prefix 二阶/volatility 背景后，额外的 current `d` 是否仍改善中心化预测误差分布的 log score？该问题只问 shape/尺度，不能与 H_mean 混成“只预测 variance”。

**边界与证伪。** 两个问题必须分开报告。H_shape 的负/非负差值只约束该具体 finite policy，不能等同于物理噪声机制；H_mean 的正收益也不能被解释为 shape gain。两者都只是候选问题，尚未冻结、尚未执行，也不据现有结果改变任何模型/支持。
