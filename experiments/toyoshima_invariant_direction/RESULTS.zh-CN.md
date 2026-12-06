# 全队列结果（回顾性、探索性）

**状态：** producer 报告 `FULL_COMPLETED`；综合独立审计收据 [`audit/independent_audit_receipt.json`](audit/independent_audit_receipt.json) 状态 `INDEPENDENT_SMOKE_AND_FULL_AUDITS_PASSED`，SHA-256 `3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da`。Full 细节见 [`audit/independent_full_audit.json`](audit/independent_full_audit.json)，机器可读 producer 输出为 [`results.json`](results.json)。精确有理值、整数、status/sign 相等，数值字段以绝对/相对容差 `1e-10` 独立重建通过；160 个 feature-row 对照中含 30 个 missing-label null-status 行，实际非空 U/sign 只来自 130 个 supported feature cases，不应称为 160 次实际非空 U 计算。这里报告的只是冻结的三周期方向预测器，不是对所有神经动力学的检验。

## 范围与实现

按冻结协议逐记录从现有 processed Y 读取 20 条 primary20，完整 donor pool 包含这些记录；目标包括全部 17 只动物与 19 个 animal×AN 单位。固定每个 stratum 的动物分母为 AN0 `n=11`、AN1 `n=8`。16 个 strata 是两种 AN × 四个 literal neuron（ASEL、ASER、BAGL、BAGR）× 两个 gap（1、5）。target animal 的所有记录（跨 AN）均从该动物的 source pool 排除。只用完整 donor animals/repeats，记录权重为 `1/(D*k)`；类别顺序 `[-1,0,1]`。Brier 为三类平方误差之和，不除以 3。

全量结果包含：20 条输入记录、40 行 geometry、160 feature rows、152 source-fold rows、160 target record-score rows、152 animal-stratum rows、16 stratum summaries。所有 152 个 source folds 均为 `computed`，source pool 完整。Feature 与 record-score 的 160 行包括 30 个 null missing-label 状态；实际非空 U/sign 仅对应 130 个 supported feature cases。

三周期均值向量在 R³ 中，nuisance 基线和线性趋势张成 `span{1,c}`；在中心 `c_i` 两两不同的前提下其维数为 2，正交补只剩 1 维。冻结的系数 `B=(c3-c2,c1-c3,c2-c1)` 消去这两个 nuisance 分量，`U=B·m` 是这组**压缩后的三周期均值**的自然一维 contrast；再对正的全局尺度取商后，只保留符号。它不是完整神经轨迹的 complete invariant，也不是对其它特征或整段时间序列的充分描述。

## 支持状态与来源类别覆盖

- Feature rows：130 `ok`，30 `missing_label`。Target record rows：130 `supported`，30 `missing_label`；相应 conditional status 是 130 `defined`、30 `unsupported_target`。没有 `undefined_source_category` conditional status。没有观察到其它 feature failure status。
- Animal-stratum rows：124 `scored`、28 `unsupported_expected_repeat`。这 28 个单位因至少一个预期 target repeat 缺少该 literal neuron label 而整单位不计分；同一缺标签记录可影响多个 strata。配对 prior 与 conditional 的完整单位 mask 在全部 16 个 strata 中一致（`prior_defined_n = defined_paired_n`）。没有 prior-only 完整单位落在配对 mask 外。
- 下表是每个 frozen animal-held-out source fold 中，restricted source mass 对各类别为正的 fold 数；类别顺序均为 `[-1,0,+1]`，分母是该 stratum 的固定动物数。它是类别支持计数，不是 source record 个数或预测分数。

| AN | neuron | gap | source past P `[-1,0,+1]` | source future F `[-1,0,+1]` |
|---:|---|---:|---:|---:|
| 0 | ASEL | 1 | 11/0/11 | 10/0/11 |
| 0 | ASEL | 5 | 11/0/11 | 10/0/11 |
| 0 | ASER | 1 | 11/0/11 | 11/0/11 |
| 0 | ASER | 5 | 11/0/11 | 11/0/11 |
| 0 | BAGL | 1 | 11/0/11 | 11/0/11 |
| 0 | BAGL | 5 | 11/0/11 | 11/0/11 |
| 0 | BAGR | 1 | 11/0/11 | 11/0/11 |
| 0 | BAGR | 5 | 11/0/11 | 11/0/11 |
| 1 | ASEL | 1 | 8/0/8 | 0/0/8 |
| 1 | ASEL | 5 | 8/0/8 | 0/0/8 |
| 1 | ASER | 1 | 8/0/8 | 8/0/7 |
| 1 | ASER | 5 | 8/0/8 | 8/0/7 |
| 1 | BAGL | 1 | 8/0/8 | 8/0/7 |
| 1 | BAGL | 5 | 8/0/8 | 8/0/7 |
| 1 | BAGR | 1 | 8/0/8 | 8/0/8 |
| 1 | BAGR | 5 | 8/0/8 | 8/0/8 |

因此 source past `P=0` 和 future `F=0` 均在 152 folds 中没有正质量；future `F=-1` 在 134/152 folds、`F=+1` 在 148/152 folds 有正质量。`P=0` 的 conditional 明确为 undefined（不回退、不平滑）；本次 130 条有目标支持的 record-score 均落在已有 source 类别，因此 conditional status 都是 `defined`。

## 16 个 strata 的分层摘要

每行的 p0、p1 Brier 都仅对该 stratum 的 complete paired-unit mask 汇总。`Δ_i = conditional Brier_i − prior Brier_i` 先逐单位计算，再给出 `median(Δ_i) [min,max]`；不是两种边际中位数之差。表内全为输出中的 exact rational 值。`paired n / unsupported n` 给出该 stratum 的支持 mask；`+ / − / 0` 是每单位 paired delta 的描述性符号计数。

| AN | neuron | gap | fixed n | paired / unsupported | p0 Brier median [min,max] | p1 Brier median [min,max] | Δ median [min,max] | Δ +/−/0 |
|---:|---|---:|---:|---:|---|---|---|---:|
| 0 | ASEL | 1 | 11 | 6 / 5 | `2/25 [2/25, 2]` | `2/9 [0, 2]` | `16/225 [-2/25, 32/225]` | 3/2/1 |
| 0 | ASEL | 5 | 11 | 6 / 5 | `2/25 [2/25, 2]` | `1/4 [0, 2]` | `-1/25 [-2/25, 21/50]` | 2/3/1 |
| 0 | ASER | 1 | 11 | 7 / 4 | `2/9 [2/9, 25/18]` | `1/2 [2/9, 2]` | `5/18 [0, 11/18]` | 4/0/3 |
| 0 | ASER | 5 | 11 | 7 / 4 | `2/9 [2/9, 25/18]` | `1/2 [2/9, 2]` | `5/18 [0, 11/18]` | 4/0/3 |
| 0 | BAGL | 1 | 11 | 11 / 0 | `1/2 [1/2, 18/25]` | `8/9 [1/2, 8/9]` | `38/225 [0, 7/18]` | 7/0/4 |
| 0 | BAGL | 5 | 11 | 11 / 0 | `1/2 [1/2, 18/25]` | `32/49 [50/121, 128/121]` | `-82/1225 [-21/242, 51/98]` | 4/7/0 |
| 0 | BAGR | 1 | 11 | 11 / 0 | `49/200 [49/200, 9/8]` | `5/18 [8/121, 2]` | `-4329/24200 [-185/392, 7/8]` | 3/8/0 |
| 0 | BAGR | 5 | 11 | 11 / 0 | `49/200 [49/200, 9/8]` | `1/2 [1/8, 2]` | `-3/25 [-29/200, 7/8]` | 4/7/0 |
| 1 | ASEL | 1 | 8 | 7 / 1 | `0 [0, 0]` | `0 [0, 0]` | `0 [0, 0]` | 0/0/7 |
| 1 | ASEL | 5 | 8 | 7 / 1 | `0 [0, 0]` | `0 [0, 0]` | `0 [0, 0]` | 0/0/7 |
| 1 | ASER | 1 | 8 | 6 / 2 | `2/25 [2/25, 2]` | `2/9 [0, 2]` | `16/225 [-2/25, 32/225]` | 3/2/1 |
| 1 | ASER | 5 | 8 | 6 / 2 | `2/25 [2/25, 2]` | `2/9 [0, 2]` | `16/225 [-2/25, 32/225]` | 3/2/1 |
| 1 | BAGL | 1 | 8 | 7 / 1 | `1/18 [1/18, 2]` | `1/8 [0, 2]` | `5/72 [-1/18, 5/72]` | 4/2/1 |
| 1 | BAGL | 5 | 8 | 7 / 1 | `1/18 [1/18, 2]` | `0 [0, 2]` | `-1/18 [-1/18, 4/9]` | 2/4/1 |
| 1 | BAGR | 1 | 8 | 7 / 1 | `2/9 [2/9, 25/18]` | `8/9 [0, 8/9]` | `-2/9 [-1/2, 2/3]` | 2/5/0 |
| 1 | BAGR | 5 | 8 | 7 / 1 | `2/9 [2/9, 25/18]` | `8/9 [0, 8/9]` | `-2/9 [-1/2, 2/3]` | 2/5/0 |

所有 strata 的 `prior_all_defined_brier_summary` 与 paired p0 摘要完全相同，因为 prior-defined 单位数都等于 paired n；本次没有独立的 prior-only 单位可另作摘要。AN1×ASEL 的两个 gap 中 source future 质量在全部 8 个 folds 均只落在 `+1`，每个 gap 的 7 个有支持 target records 的真实 future 符号也全为 `+1`，p0 与 p1 Brier 均为 0。这是 nondiscriminating/ceiling 情况，不能作为有无记忆的证据。

## 对冻结分层候选命题的探索性映射

历史设计卡把 AN×literal neuron×gap 的 strata 分开询问，并没有设一个适用于全部 strata 的普遍方向假设。此处只把 `median(Δ_i)` 的符号映射回各自 stratum 的候选命题（过去方向条件预测是否相对 source-only prior 降低 Brier）：

- BAGR 的四个 strata 中位 `Δ` 都为负（AN0/gap1 `-4329/24200`、AN0/gap5 `-3/25`、AN1/gap1 和 gap5 均 `-2/9`），所以本 cohort 的中心配对结果在这四格呈 conditional Brier 较低；但四格的 delta 范围都有正值尾部，不能据此称为普遍或平均风险下降。
- ASER 四个 strata 的中位 `Δ` 均为正（AN0/gaps1/5 `5/18`；AN1/gaps1/5 `16/225`）。BAGL 则随 gap 变化：两个 AN 下 gap1 中位 `Δ` 为正（AN0 `38/225`、AN1 `5/72`），gap5 为负（AN0 `-82/1225`、AN1 `-1/18`）。ASEL 也不是统一方向：AN0 gap1 为正、gap5 为负；AN1 两格是 constant-future、zero-loss ceiling。
- 因而本结果对每个 stratum 的描述并不支持把条件预测优势概括为跨 strata 同方向；若将来提出新预测命题，应保持分层并考虑 stage/background-dependent pair association，而不是由这些结果挑选赢家。负的中位配对 delta 不建立平均风险或 population risk 的下降。AN 间共享目标动物，且同一 target future block F 同时用于两个 gap；这些 strata/gap 不是独立重复。

这是观测后的探索性更新，不修改历史卡或预先冻结的分析。它也不是记忆、状态充分性或因果控制的检验。


## 边界、限制与后续结构问题

本次数据来自已经暴露的 primary20 processed cohort，因此是回顾性、同队列 animal-held-out 预测，不是盲法预注册或独立外部复现。30 个 `missing_label` feature status 导致 28 个 whole-unit 支持缺失；source donor eligibility 也按冻结的完整 animal-repeat 规则变化。既有未记录的滤波/QC 与采集来源限制仍在；对存储 float32 做精确有理运算不能消除此前量化。Brier 是本次方向分类新分数，不应与旧历史分析的 mean-MSE 数值比较，也不构成其结果复现。

这里没有合并科学分数、显著性检验、置信区间、赢家判断、额外特征/模型、triple count 或转移拟合。结果只针对这个冻结 predictor，不证明符号状态充分，也不识别所有动力学。下一个结构性问题可比较 stage/background-dependent association 与同一齐次 Markov observable process：对当前 windows `S0=P_g5=[N-11,N-8)`、`S1=P_g1=[N-7,N-4)`、`S2=F=[N-3,N)`，在明确的**同一个齐次 Markov observable process**假设下，8-cycle kernel 应与两个 4-cycle kernels 的组合 `K4²` 对应。本 run 没有计算 triple tables/operators，也没有测试 `K8=K4²`。source 的 `P=0` 与 `F=0` 类在所有 folds 均无质量，未来未支持的 0-class 行/路径必须保持未定义、不能填补；即使未来有限估计矩阵不相等，差异本身也不能自动作科学拒绝，必须单独考虑类别支持与估计限制。
