# Current+H（BH）消融：真实 full 执行结果

**状态：真实 full 已执行；独立 Fraction/QR 技术核对已完成，smoke revision 2 与 full 均为 `INDEPENDENT_REFERENCE_MATCH`（0 mismatch、0 warning、lineage findings 空）。** 这是技术核对，不是统一科学验收：没有 p/CI/global winner，也没有自动科学 accept/reject。先前首个 smoke QR 的 316 条 metadata 映射差异 receipt（`cf5e65…`）保留为历史证据；修复后 revision 2 与 full receipt 分别为 `95b2656…`、`d03595d…`。

本文件只据现有 `results.json` 据实报告执行结果；有限解释经父会话人工边界审阅，不把技术 MATCH 或 MSE 方向当作机制证明。

技术核对证据：full `audit/numerics/full_qr_receipt.json`（SHA `d03595db37a958096f7a1f7c7ade374192577136c3df12d8bb48a400c09c5b67`）；smoke revision 2 `audit/numerics/smoke_qr_receipt_revision_2.json`（SHA `95b2656a691ba5cbd85c89c4686f46653833dbc0c557e96c23bb6c0655b79898`）；首个 316 metadata 差异失败 receipt `audit/numerics/smoke_qr_receipt.json`（SHA `cf5e65ecfe37ff12ba89e58b023d3d34fc20da95ac83171265a63051936ecaa8`）永久保留。没有 scalar BH 最大误差记录；只报告 abs/rel `1e-10` 内 0 differences。

## 数据与固定估计量

- 固定 cohort：20 records、17 physical animals、19 animal×AN、65 anchors、860 block rows、260 episode-neuron slots、80 record-neuron slots、76 animal×AN×literal-neuron units、8 AN×neuron strata。
- 外层留出单位是整只 physical animal 的 animal×AN×literal-neuron unit；该动物所有 AN 的 records 均从其 donor/context 排除。Donor 限同 AN/literal neuron，且需全部 expected records/anchors 的完整 P/H/C/F 支持。
- Source 权重为 exact `Fraction(1, D·R_a·J_r)`，target 权重为 exact `Fraction(1, R_u·J_r)`；record 内 anchor 等权、record 间等权、stratum 内 unit 等权。权重是声明的 nested estimand，不是 precision/inverse-variance 权重。
- B0 为 `onehot(s_C)`，是当前 sign 的饱和 baseline，不是无状态常数；B1/B2/B3 的 fits、predictions、losses 从冻结旧 snapshot 继承，不重拟合、不改舍入。BH 为新增真实 WLS：`onehot(s_C)` + `ψ_C` + `ψ_H`，不含 P、无 intercept、无 P×H 项。
- 这里的“不含 P”只指 BH predictor 列去掉 `ψ_P`；P/H/C/F 的完整支持仍进入 eligibility 与 common-domain gate，并未把 P 从数据或支持条件中移除。

```mermaid
flowchart LR
    accTitle: BH factorial cell
    accDescr: Four factorial cells share current sign and current shape; BH adds only local history while omitting the early proxy.
    b0["B0<br/>onehot(s_C)"]
    b1["B1<br/>+ psi_C"]
    b2["B2<br/>+ psi_P"]
    bh["BH<br/>+ psi_H"]
    b3["B3<br/>+ psi_P + psi_H"]
    b0 --> b1
    b1 --> b2
    b1 --> bh
    b2 --> b3
    bh --> b3
```

## 共同域与支持

- 实际 common complete-estimable mask：**62/76 units**；14 个 unit 为 `unsupported_target_unit`，不是零效应或零损失。
- 旧域同为 62/76；逐 stratum complete 数一致（6, 7, 11, 11, 7, 6, 7, 7），本轮未出现 BH rank 导致的额外缩域。
- Source folds：76/76 `fits_estimable`；继承 B0–B3 共 304/304 个 fit `full_rank`；BH 共 76/76 `full_rank`，rank = 4，p = 4，K = 2，beta 非空 76/76。
- 计分 episodes：207/260 个 anchor×neuron episodes；计分 records：64/80 个 record×neuron 条目。它们不是 64 次独立采集。
- 所有 8 个 stratum 的 `exact_constant_ψ_F` 均为 `false`；`ψ_F` 范围/加权 population variance 非空。非零方差不等于排除 near-constant，也不以 near-constant cutoff 改变 mask 或 MSE。

## 八个 stratum 的 primary means

四个 primary 都按同一 unit 的 held-out losses 定义：`H_noP=L_BH−L_B1`、`H_withP=L_B3−L_B2`、`P_noH=L_B2−L_B1`、`P_withH=L_B3−L_BH`。负值表示新增 predictor 列对应的 finite-OLS held-out MSE 较低，正值表示较高；它只描述该有限预测，不识别 conditional information 或机制。

数值为 common domain 内 unit 等权 mean；括号为 `n/expected`。表内为显示精度，精确 float64 见 `results.json`。`BH−B0` 是同 mask 上的 secondary 实际基线对照，不是模型选择标准。

| Stratum | n/expected | H_noP | H_withP | P_noH | P_withH | BH−B0 |
|---|---:|---:|---:|---:|---:|---:|
| AN0 · ASEL | 6/11 | 1.162e-3 | 1.705e-3 | 1.318e-3 | 1.862e-3 | -1.724e-2 |
| AN0 · ASER | 7/11 | -4.126e-3 | -5.243e-3 | 7.403e-3 | 6.286e-3 | 1.496e-3 |
| AN0 · BAGL | 11/11 | 8.263e-4 | 7.652e-4 | 4.381e-4 | 3.770e-4 | -2.194e-3 |
| AN0 · BAGR | 11/11 | 2.330e-3 | 2.299e-3 | 7.407e-4 | 7.106e-4 | 5.502e-3 |
| AN1 · ASEL | 7/8 | 3.307e-3 | 9.698e-3 | -1.742e-3 | 4.649e-3 | 1.740e-2 |
| AN1 · ASER | 6/8 | 7.037e-3 | -1.951e-2 | 2.598e-2 | -5.642e-4 | 8.156e-3 |
| AN1 · BAGL | 7/8 | 5.809e-4 | 1.405e-3 | 4.146e-4 | 1.239e-3 | 7.891e-4 |
| AN1 · BAGR | 7/8 | 1.090e-3 | 1.884e-5 | 4.448e-3 | 3.376e-3 | 2.490e-3 |

## H_noP 的 secondary 描述

Primary 是 unit 等权 mean；median、range、负/零/正 unit 计数只作 secondary，不能替代 primary，也不能改变 primary 的方向陈述。

| Stratum | median | min | max | negative / zero / positive |
|---|---:|---:|---:|---:|
| AN0 · ASEL | 2.748e-4 | -3.316e-4 | 4.954e-3 | 1 / 0 / 5 |
| AN0 · ASER | 4.447e-4 | -3.034e-2 | 5.660e-3 | 3 / 0 / 4 |
| AN0 · BAGL | -9.675e-5 | -1.302e-3 | 8.475e-3 | 7 / 0 / 4 |
| AN0 · BAGR | -3.103e-4 | -5.053e-4 | 1.624e-2 | 8 / 0 / 3 |
| AN1 · ASEL | -2.977e-3 | -1.585e-2 | 6.069e-2 | 4 / 0 / 3 |
| AN1 · ASER | -1.446e-3 | -6.039e-3 | 5.220e-2 | 4 / 0 / 2 |
| AN1 · BAGL | 2.343e-4 | -6.524e-4 | 3.250e-3 | 2 / 0 / 5 |
| AN1 · BAGR | 1.163e-3 | -2.862e-4 | 3.398e-3 | 3 / 0 / 4 |

## 保守的结果描述

- **AN0 · ASER**：`mean(H_noP)` 为负（无 P 时 H 添加的 finite-OLS held-out MSE 较低），但仅 3/7 个 unit 的该对照为负，median 为正；同时 BH 的 mean loss 仍高于 B0（`BH−B0` 为正）。这不能表述为 memory 证据。
- **AN1 · ASER**：`mean(H_noP)` 为正、`mean(H_withP)` 为负、`mean(P_noH)` 为正，符合预先定义的人工 P-dependent loss-compensation **描述性兼容条件**；这是模式描述，不是补偿机制认定。
- 其余 6 个 stratum 的 `mean(H_noP)` 与 `mean(H_withP)` 均非负；这不反驳底层 conditional information，也不证明 absence of memory。
- **AN0 · ASEL / BAGL**：BH 的 mean loss 低于 B0（`BH−B0` 为负），但 H 加入相对 B1 的 `H_noP` mean 为正；不能把 current-C 的有限预测收益归因于 H。
- 不同 AN 的方向不同只作分层异质性描述；本研究没有做 cross-AN transfer 测试，也没有 pool 成 global score 或 winner。
- 没有 p-value、CI、bootstrap、跨 stratum 合并 score、global winner 或统一科学 accept/reject；`BH−B0` 只是同 mask 的 secondary 基线对照。

## 解释边界

- Cohort、scalar/current `ψ` 与旧结果均已暴露，这不是 blind preregistration。
- 有限 OLS held-out MSE 的方向只描述指定 processed-observation predictor 在该 common complete-estimable domain 上的误差变化；不识别 Bayes conditional information、time-homogeneous Markov closure、unique latent coordinate、neural memory、控制律或 causality。
- 未知的非不变 filter/fill/QC temporal support、edge handling、float32 quantization，以及缺少实测 physical clock/input，仍限制结论；这里不是 online/causal/physical-stimulus forecast。

## 唯一未来候选（未执行）

可作为下一轮独立候选：固定同列数的 current-only `BQ = onehot(s_C) + ψ_C + ψ_C²`，与 BH、B0 在相同 source/weights/whole-animal holdout/common mask（以 BQ 实际 full-rank 为 gate）下比较，仅用于检验某个固定 nonlinear current 基函数是否也能解释观察到的有限 H 收益。它不预设 B1 已被证明错设；同列数不等于完全相同的 effective complexity 或估计方差。只此一个候选，不扫描阶数、窗口或正则；现在不拟合、不写已验证。即使 BH 优于 BQ，也不证明 memory、Markov closure 或控制律识别。
