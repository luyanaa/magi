# Current 二次项（BQ）对照：真实 full 执行结果

**状态：真实 smoke 与 full 已执行；独立 Fraction/QR 重算对 full 与 smoke 均为 `PASS`、`0 mismatch`。这是数值/技术核对，不是统一科学验收：没有 p-value、CI、bootstrap、全局 winner 或自动科学 accept/reject。BQ 的 `ψ_C²` 是冻结 `ψ_C` 的确定性函数，因此它不引入新的观测信息。**

本文只根据现有 `results.json`、`run_receipt.json`、smoke 产物与独立 audit 产物据实报告。有限方向的人类解释见末节，均限定在该 finite cohort/common domain 上，不转写为机制结论。

## 证据与绑定

| 角色 | 路径 | SHA-256 |
|---|---|---|
| Full results | `results.json` | `354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762` |
| Full receipt | `run_receipt.json` | `55bec2cfc3a305d2a6f6a9bc4a7f3c9fd1624069b4feae5d5ba7ad284d719556` |
| Smoke results | `smoke_results.json` | `3cdbc35188b576795d210a68a884b5d09f67e2f2aad320ddc245fe17b5bb0553` |
| Smoke receipt | `smoke_receipt.json` | `64f8a3505553cdaf39fe911d024e022ab8f30ca19f3e82e8729fa90ec97895f0` |
| 独立数值 receipt | `audit/numerical_run_receipt.json` | `4d0043654788fe2b4c10576edefa85e08f3b2264b1b90e0d0804a745e91bbe39` |
| Full 独立重算 report | `audit/full_reconciliation.json` | `3cd5953728d028687bbe5efcb0f708e22acd5c3649b5c5cb7c52022f95934cdb` |
| Smoke 独立重算 report | `audit/smoke_reconciliation.json` | `3ffb5cce4556435893ae82ec538105ac78e124d5c2276f8a893568a87d9834d7` |
| Claim review receipt（路径；将绑定最终 docs） | `audit/claim_review_receipt.json` | — |

Full 独立报告：`status=PASS`、`mismatch_total=0`；checked `document=14, identity=67, snapshot=30980, unit=1218, fold=16605, fit=6992, episode=11132, record=1184, stratum=440`。Smoke 独立报告同样 `PASS`、`0 mismatch`。旧 B0/B1/BH 逐值继承；新 BQ 在 abs/rel `1e-10` 内一致。没有记录 scalar “最大误差”值，因此本文不声称存在该 scalar。

独立 QR 审计由 `BQIndependentReview` 完成；只读 replay 命令由 Fast execution session 执行，`BQIndependentReview` 复核了该 replay 证据。durable 输出为 `audit/full_reconciliation.json`；replay 的精确命令、exit、耗时与前后哈希记录在 claim review receipt（以及本目录 README）。

## 数据与固定估计量

- 固定 cohort：20 records、17 physical animals、19 animal×AN、65 anchors、860 block rows、260 episode-neuron slots、80 record-neuron slots、76 animal×AN×literal-neuron units、8 AN×neuron strata。
- 外层留出单位是整只 physical animal 的 animal×AN×literal-neuron unit；该动物所有 AN 的 records 均从其 donor/context 排除。Donor 限同 AN/literal neuron，并需全部 expected records/anchors 的完整 P/H/C/F 支持。
- `Q_noH = L_BQ − L_B1`（primary；在 B1 上加入确定性 `ψ_C²` 列）。
- `H_vs_Q = L_BH − L_BQ`（primary；**非嵌套**替换：以 `ψ_H` 列替换 `ψ_C²` 列，不是加入 H 的增量效应）。
- 符号方向分别定义：`Q_noH<0` 表示 BQ 的 finite held-out MSE 低于 B1，`Q_noH>0` 表示高于 B1；`H_vs_Q<0` 表示 BH 低于 BQ，`H_vs_Q>0` 表示 BQ 低于 BH。
- Secondary：`Q_minus_B0`、`BH_minus_B0`、`H_noP`。`H_noP = L_BH − L_B1 = Q_noH + H_vs_Q`（同一 mask 上的代数恒等）。
- Unit 级保留 4 个 losses 与 5 个 contrasts；stratum 的 median/range/sign counts 只针对两个 primary。
- 所有 full BQ fits 的实际列名与顺序均为：`onehot_s_C=-1`、`onehot_s_C=+1`、`psi_C`、`psi_C_squared`（ASCII；`K=2`、`p=4`）。
- `ψ_C²` 是 `ψ_C` 的确定性函数：`sigma(s_C, ψ_C, ψ_C²) = sigma(s_C, ψ_C)`，没有新增观测信息。两者均为 full-rank、unregularized WLS 且 p=4，因此 training hat-matrix trace/rank 各为 4；相同 p 只匹配参数维数，不保证相同 source-design geometry、leverage/extrapolation 风险或 held-out estimator variance。

## 支持域与估计状态

- 实际 common complete-estimable domain 为 **62/76 units**，与旧 scored ID 集合逐 ID 完全相同（old 62 = new 62，无新增、无 resurrection）。
- 逐 stratum complete/expected：6/11、7/11、11/11、11/11、7/8、6/8、7/8、7/8。
- 计分 episodes：**207/260**；计分 records：**64/80**。它们不是 64 次独立采集。
- Folds：76/76 `fits_estimable`；BQ **76/76 full_rank**，`rank=4`、`p=4`、`K=2`；无 BQ rank 导致的缩域。
- 继承 B0/B1/BH 逐值原样；BQ 由自己的 source rows/weights 独立 WLS 求解。Canonical prediction 为 public unscaled `float64(x_row @ beta)`；helper 仅提供 leverage/诊断状态，canonical-vs-helper prediction discrepancy 数为 **0**。
- 14 个旧 `unsupported_target_unit` 保持 unsupported；无 score-based mask、无 minimum-norm/ridge/clip/fallback。
- 若干 target unit 的 `ψ_C`、`ψ_C²` 或 `ψ_F` 超出 source range；这些仅以 `target_extrapolation` 标记保留，不删除、不改变 mask 或 MSE。

## 八个 stratum 的 primary 与 secondary means

Primary 为 common domain 内 unit 等权 mean；secondary 为同一 mask 的标量 mean。括号为 `n/expected`。

| Stratum | n/expected | Q_noH | H_vs_Q | Q−B0 | BH−B0 | H_noP |
|---|---:|---:|---:|---:|---:|---:|
| AN0 · ASEL | 6/11 | -4.7597e-3 | 5.9212e-3 | -2.3160e-2 | -1.7239e-2 | 1.1615e-3 |
| AN0 · ASER | 7/11 | -1.8213e-3 | -2.3050e-3 | 3.8008e-3 | 1.4958e-3 | -4.1264e-3 |
| AN0 · BAGL | 11/11 | -9.3518e-5 | 9.1984e-4 | -3.1143e-3 | -2.1945e-3 | 8.2632e-4 |
| AN0 · BAGR | 11/11 | -1.5458e-3 | 3.8754e-3 | 1.6266e-3 | 5.5020e-3 | 2.3295e-3 |
| AN1 · ASEL | 7/8 | -1.0255e-2 | 1.3562e-2 | 3.8390e-3 | 1.7401e-2 | 3.3069e-3 |
| AN1 · ASER | 6/8 | 1.7189e-2 | -1.0151e-2 | 1.8307e-2 | 8.1556e-3 | 7.0371e-3 |
| AN1 · BAGL | 7/8 | 9.2320e-4 | -3.4225e-4 | 1.1313e-3 | 7.8906e-4 | 5.8095e-4 |
| AN1 · BAGR | 7/8 | 1.6038e-3 | -5.1329e-4 | 3.0036e-3 | 2.4904e-3 | 1.0905e-3 |

Primary 的 secondary 描述（median、min–max、negative/zero/positive unit counts）：

| Stratum | median Q_noH | median H_vs_Q | range Q_noH | range H_vs_Q | signs Q_noH | signs H_vs_Q |
|---|---:|---:|---|---|---|---|
| AN0 · ASEL | -2.9599e-3 | 2.9081e-3 | [-2.0665e-2, 4.6435e-3] | [-4.5234e-3, 2.5619e-2] | 4/0/2 | 1/0/5 |
| AN0 · ASER | -2.2868e-3 | 1.6284e-3 | [-5.8801e-3, 3.9850e-3] | [-2.6276e-2, 7.6608e-3] | 6/0/1 | 2/0/5 |
| AN0 · BAGL | -7.3492e-5 | -2.5733e-5 | [-9.3174e-3, 9.8559e-3] | [-6.2952e-3, 1.7793e-2] | 6/0/5 | 6/0/5 |
| AN0 · BAGR | -1.8012e-4 | -5.9292e-5 | [-3.4643e-2, 2.3571e-2] | [-2.3062e-2, 4.6408e-2] | 7/0/4 | 6/0/5 |
| AN1 · ASEL | -6.6888e-3 | 9.2085e-3 | [-6.2210e-2, 1.1849e-2] | [-2.2265e-2, 5.2478e-2] | 4/0/3 | 2/0/5 |
| AN1 · ASER | 3.8829e-3 | -5.7063e-3 | [6.3362e-5, 8.5462e-2] | [-3.3264e-2, 6.6209e-4] | 0/0/6 | 5/0/1 |
| AN1 · BAGL | -1.6639e-5 | 2.0531e-4 | [-4.4204e-5, 4.6387e-3] | [-5.2911e-3, 1.9513e-3] | 4/0/3 | 3/0/4 |
| AN1 · BAGR | 1.2430e-3 | 1.0039e-4 | [1.1879e-5, 4.3235e-3] | [-4.6097e-3, 1.9834e-3] | 0/0/7 | 3/0/4 |

四模型 mean loss（同一 common domain）：

| Stratum | B0 | B1 | BH | BQ |
|---|---:|---:|---:|---:|
| AN0 · ASEL | 6.2241e-2 | 4.3840e-2 | 4.5001e-2 | 3.9080e-2 |
| AN0 · ASER | 3.9975e-2 | 4.5597e-2 | 4.1471e-2 | 4.3776e-2 |
| AN0 · BAGL | 1.8430e-2 | 1.5410e-2 | 1.6236e-2 | 1.5316e-2 |
| AN0 · BAGR | 1.1473e-2 | 1.4645e-2 | 1.6975e-2 | 1.3100e-2 |
| AN1 · ASEL | 2.2469e-2 | 3.6564e-2 | 3.9871e-2 | 2.6308e-2 |
| AN1 · ASER | 1.9330e-2 | 2.0448e-2 | 2.7485e-2 | 3.7637e-2 |
| AN1 · BAGL | 4.9711e-3 | 5.1792e-3 | 5.7601e-3 | 6.1024e-3 |
| AN1 · BAGR | 7.5162e-3 | 8.9160e-3 | 1.0007e-2 | 1.0520e-2 |

## 有限方向描述（人工、非机制）

以下只描述该 finite common domain 上的 unit-equal mean/median/sign 方向，不把任何方向解释为机制、memory、Markov、控制律或因果。

- **AN0 · ASER**：`Q_noH` mean 为负（BQ 的 finite MSE 低于 B1）；`H_vs_Q` mean 也为负（BH 低于 BQ），但只有 2/7 个 unit 的 BH 更低，median 为正。BQ mean loss 4.3776e-2 与 BH 4.1471e-2 仍都高于 B0 3.9975e-2；因此没有“普遍 H 收益”或 memory 证据。
- **AN0 · BAGR**：BQ mean loss 1.3100e-2 低于 B1 1.4645e-2 与 BH 1.6975e-2，但仍高于 B0 1.1473e-2（`Q_minus_B0=+1.6266e-3`，`BH_minus_B0=+5.5020e-3`）；不能作为 optimal/winner 证据。
- **AN1 · ASEL**：BQ mean loss 2.6308e-2 低于 B1 3.6564e-2 与 BH 3.9871e-2，但仍高于 B0 2.2469e-2（`Q_minus_B0=+3.8390e-3`，`BH_minus_B0=+1.7401e-2`）；同样不是 optimal 证据。
- **AN0 · ASEL**：`Q_noH` mean 为负但 unit 符号 4/0/2，`H_vs_Q` mean 为正且 1/0/5；BQ 3.9080e-2 与 BH 4.5001e-2 均低于 B0 6.2241e-2（两项 baseline 对照 mean 均为负），但 mixed signs 不支持单一方向结论。
- **AN0 · BAGL**：`Q_noH` mean 为 -9.3518e-5、符号 6/0/5；`H_vs_Q` mean 为 +9.1984e-4、符号 6/0/5；BQ 1.5316e-2 与 BH 1.6236e-2 均低于 B0 1.8430e-2，但 unit 方向混合。
- **AN1 · ASER**：`Q_noH` 的 unit 符号为 0/0/6，全部为正（BQ 全部高于 B1）；`H_vs_Q` mean 为负（BH 低于 BQ）且 5/6 unit 为负，但 BQ 3.7637e-2 > BH 2.7485e-2 > B0 1.9330e-2，BH 仍高于 B0。
- **AN1 · BAGR**：`Q_noH` 的 unit 符号为 0/0/7，全部为正；`H_vs_Q` mean 为负，BQ 1.0520e-2 > BH 1.0007e-2 > B0 7.5162e-3，BH 仍高于 B0。
- **AN1 · BAGL**：`Q_noH` mean 为 +9.2320e-4、符号 4/0/3；`H_vs_Q` mean 为 -3.4225e-4、符号 3/0/4。BQ 6.1024e-3、BH 5.7601e-3、B1 5.1792e-3 均高于 B0 4.9711e-3（`Q_minus_B0=+1.1313e-3`，`BH_minus_B0=+7.8906e-4`）；不是 BQ 或 BH 优于 B0 的证据。
- 一个固定 current-only quadratic basis 在若干 stratum 未改善，不能反驳所有 current-only 非线性形式；同一 basis 在别处的方向也不证明它捕获了 conditional information。
- 没有跨 stratum 合并 score、全局 winner、p/CI/equivalence/non-inferiority 或科学 accept/reject；全 8 个 stratum 必须一起报告。

## 解释边界

- 本 cohort、scalar/current `ψ`、BH 结果与 BQ 候选均已暴露；这不是 blind preregistration，也没有新的独立 replication。
- `ψ_C²` 是 `ψ_C` 的确定性函数。两者均为 full-rank、unregularized WLS 且 p=4，training hat-matrix trace/rank 各为 4；相同 p 只匹配参数维数，不保证相同 source-design geometry、leverage/extrapolation 风险或 held-out estimator variance。
- 有限 OLS held-out MSE 的方向只描述指定 processed-observation predictor 在该 common complete-estimable domain 上的误差变化；不识别 Bayes conditional information、unique latent coordinate、neural memory、Markov closure、控制律、因果 gain 或 online forecast。
- 未知的非不变 filter/fill/QC temporal support、edge handling、float32 quantization 与缺少实测 physical clock/input 仍限制结论；这里不是 online/causal/physical-stimulus forecast。
- 全 8 个 stratum 已报告，不挑选单层作为整体结论。

## 执行与修订记录

1. Parent 先发 producer REAL GO；真实 smoke 与 full 各执行一次，create-only 写出上述 results/receipts。
2. 随后 Parent 发 HOLD（等待 controlled fixture repair）。真实输出未重跑、未覆盖、未删除。
3. **初始运行前的 synthetic fixture 中，继承 B0/B1/BH 事实是硬编码且不满足 coherent source eligibility 的，不能作为有效 legacy-fact 证据。** 真实执行后，仅 fixture/test 被修复为用 `state_core` generic WLS 在精确 eligible whole-animal source rows/weights 上生成继承 fits/predictions/losses，并按 equal-anchor record、equal-record unit 聚合；因此 repaired coherent proof **并非**先于真实执行存在。修复不改变 core/runner/schema/science/real outputs。
4. 执行时 code pins 与后续 active pins 分离保存：`execution_code_pins.json` SHA `3235a9f8fab246b9e040e173b32780c6d83fc757b540bfded59833d01cc4bcd3`；active `code_pins.json` 更新了 synthetic fixture/test，SHA `23f17e296d6756bf7124a5f0879a53a08271181d46b57aa11562bb73c5e821e3`。core `b747c8f3…`、runner `04d94948…`、schema `66485a7c…` 与真实 receipt 绑定一致。
5. Matched episode 的 `model.status` / `leverage_status` 是 coarse 状态；`undefined_source_fit` 等详细原因保留在 `unit.status` 与 `fold.status`/`fits.BQ`，**不在** model-entry diagnostics。
6. 独立 QR 重算由 `BQIndependentReview` 完成；只读 replay 由 Fast execution session 执行、`BQIndependentReview` 复核。没有第三方人工审计。

## 下一个候选（未执行）

只建议固定四模型（B0/B1/BH/BQ）在预先声明的 per-animal / per-stratum / source-support / extrapolation 风险下做解释与稳健性评估；**不**在本轮增加新的 basis、阶数、窗口或正则，也不以本轮 MSE 方向作为机制证据。
