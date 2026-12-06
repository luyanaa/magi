# Toyoshima 状态充分性与上下文竞争：全队列结果

*本报告是已执行 full phase 的描述性记录；独立数值审计已通过。它不作因果、latent-state、在线预测或“无 memory”判断。*

---

## 范围与固定比较

分析仅使用已配置的 processed float32 `Y[channel, frame]` 与逐记录 literal calcium ID 行，不读取原始 YFP/CFP 电影，也不复用旧研究已计算的 feature、fit、score 或特定窗口结果。几何重建复用冻结旧 [`window_plan.json`](../toyoshima_state_recency_design/window_plan.json) 中的 full-precision nominal cycle clock/geometry metadata；P 的支持集可以与既有数据窗口相同，但本卡的 P/H/C/F block boundaries 与 states 均依据这些冻结 metadata 重新构造/提取。全队列包括 20 条记录、17 只动物、19 个 animal×AN 单位、65 个 record-anchor、80 个 record×literal-neuron 槽、260 个 episode×literal-neuron 槽、76 个 animal×AN×neuron 单位及 8 个 AN×neuron 分层。完整 frame 几何与 label/mask 来自冻结的 [`source_plan.json`](source_plan.json)，科学约定见 [`CARD.zh-CN.md`](CARD.zh-CN.md) 与 [`protocol.json`](protocol.json)。

各块用冻结的精确 `ψ_B=Ũ_B/√s²_B` 定义，P/H/C/F 各用自身 block 尺度；`ψ_F` 是连续 response label，F 的局部归一化只定义 label，不进入 predictor，也不是 lookahead。模型为：B0=`onehot(s_C)`；B1=B0+`ψ_C`；B2=B1+`ψ_P`；B3=B2+`ψ_H`。结果增量定义为 `Δ_C=L_B1−L_B0`、`Δ_P=L_B2−L_B1`、`Δ_H=L_B3−L_B2`。负值表示相应固定有限模型在 held-out unit 上的 MSE 较低；正值表示较高。四模型使用同一 source rows/weights 与共同 complete-estimable target domain。目标 unit 由整只 physical animal 跨 AN 留出；stratum 内 unit 等权，unit loss 按 anchor→record 层级等权汇总。

## 全队列执行与支持状态

full phase 覆盖全部 17 个 target animals，source pool 为 20 records。固定输出槽均完整保留：860 block rows、260 episode rows、80 record rows、76 source-fold rows、76 unit rows、8 stratum rows。状态计数为：

| 层级 | 状态计数 |
|---|---:|
| Block | 692 `supported`；168 `missing_label` |
| Episode | 207 `scored`；53 `unsupported_target_unit` |
| Record | 64 `scored`；16 `unsupported_target_unit` |
| Unit | 62 `scored`；14 `unsupported_target_unit` |
| Source fold | 76 `fits_estimable`；0 个 fold-level fit failure |

76 个 source folds 的四个模型均满秩：B0 `rank/p=2/2`、B1 `3/3`、B2 `4/4`、B3 `5/5`。每个 fold 均观察到两个 current-sign source 类别；`s_C=-1` 的贡献 donor 数为 4–10、episode rows 为 4–24；`s_C=+1` 的贡献 donor 数为 3–10、episode rows 为 5–22。上述秩与 donor 诊断并不把计算可估性等同于外部科学支持。未评分的 14 个 target units 保留为 unsupported，不被解释成没有时间依赖或没有 memory。

## Primary：分层等 unit 均值

`n/expected` 是共同 complete-estimable unit 数 / 固定 expected unit 数。`ψ_F` 方差是 stratum 内共同评分 target episode 的 nested-weighted population variance；exact-constant 是按冻结 exact-pair 规则判断，所有 stratum 均为 `false`。

| Stratum | n/expected | mean Δ_C | mean Δ_P | mean Δ_H | weighted Var(ψ_F) | exact-constant ψ_F |
|---|---:|---:|---:|---:|---:|---|
| AN0 ASEL | 6/11 | −0.018400748579 | +0.001318296011 | +0.001705376668 | 0.056667498006 | false |
| AN0 ASER | 7/11 | +0.005622153500 | +0.007403230003 | −0.005243202527 | 0.037753130676 | false |
| AN0 BAGL | 11/11 | −0.003020790841 | +0.000438109495 | +0.000765179638 | 0.016529725191 | false |
| AN0 BAGR | 11/11 | +0.003172463185 | +0.000740683986 | +0.002299440515 | 0.011898446305 | false |
| AN1 ASEL | 7/8 | +0.014094499011 | −0.001741708026 | +0.009697701507 | 0.017015597323 | false |
| AN1 ASER | 6/8 | +0.001118506092 | +0.025979552743 | −0.019506663337 | 0.012740521472 | false |
| AN1 BAGL | 7/8 | +0.000208113968 | +0.000414606460 | +0.001404890090 | 0.006417948316 | false |
| AN1 BAGR | 7/8 | +0.001399865290 | +0.004447819295 | +0.000018840701 | 0.006462633187 | false |

exact-constant 标志仅描述；不存在 near-constant cutoff。无论 variance 大小或 exact-constant 状态，都不改变已定义的 MSE、common mask 或 indeterminate 判定。

## Secondary：unit 增量中位数、范围与符号计数

以下为各分层 unit-level increment 的描述性统计，不替代 primary 等 unit 均值。表中 median 与 `[min, max]` 四舍五入至 8 位小数；符号计数按 `negative/zero/positive` 排列。

| Stratum | Δ_C median [min, max] | Δ_P median [min, max] | Δ_H median [min, max] |
|---|---|---|---|
| AN0 ASEL | −0.01722131 [−0.10227260, 0.06882901] | −0.00082714 [−0.00302996, 0.00922507] | +0.00076033 [−0.00051184, 0.00506044] |
| AN0 ASER | +0.00203911 [−0.00227899, 0.03165544] | −0.00001443 [−0.00043369, 0.05127044] | +0.00042824 [−0.03864469, 0.00605031] |
| AN0 BAGL | −0.00041978 [−0.02482540, 0.00439933] | −0.00004985 [−0.00075784, 0.00509224] | −0.00015120 [−0.00194065, 0.00865369] |
| AN0 BAGR | +0.00019553 [−0.00029462, 0.03234274] | +0.00004244 [−0.00186902, 0.00518258] | −0.00030471 [−0.00060967, 0.01604205] |
| AN1 ASEL | +0.00647313 [0.00054083, 0.05856932] | −0.00564213 [−0.01209405, 0.01418056] | −0.00235234 [−0.01422417, 0.07336269] |
| AN1 ASER | +0.00005419 [−0.00179716, 0.00502951] | −0.00003194 [−0.00200026, 0.15907323] | −0.00381675 [−0.10239323, 0.00149668] |
| AN1 BAGL | −0.00016096 [−0.00065290, 0.00172227] | +0.00039023 [−0.00007640, 0.00152200] | +0.00013198 [−0.00071526, 0.00957986] |
| AN1 BAGR | +0.00026399 [0.00000043, 0.00519433] | +0.00116525 [−0.00086759, 0.02062540] | −0.00056112 [−0.00234774, 0.00384735] |

| Stratum | Δ_C n−/n0/n+ | Δ_P n−/n0/n+ | Δ_H n−/n0/n+ |
|---|---:|---:|---:|
| AN0 ASEL | 5/0/1 | 3/0/3 | 2/0/4 |
| AN0 ASER | 3/0/4 | 4/0/3 | 3/0/4 |
| AN0 BAGL | 6/0/5 | 6/0/5 | 7/0/4 |
| AN0 BAGR | 4/0/7 | 4/0/7 | 8/0/3 |
| AN1 ASEL | 0/0/7 | 5/0/2 | 4/0/3 |
| AN1 ASER | 3/0/3 | 3/0/3 | 5/0/1 |
| AN1 BAGL | 4/0/3 | 1/0/6 | 3/0/4 |
| AN1 BAGR | 0/0/7 | 2/0/5 | 4/0/3 |

例如 AN0 BAGR 的 11 个 unit 中有 8 个 `Δ_H<0`，但 primary mean Δ_H 仍为 `+0.002299440515`。符号计数/中位数不能覆盖 primary 等 unit 均值，也不用于翻转主结论。

## 既有 loss 的代数核对

从 `results.json` 的原始 unit losses 做的一次性算术核对（没有重新提取 signal、构造 feature、拟合或运行 producer）确认每个共同评分 unit 都满足

`L_B3 − L_B1 = (L_B2 − L_B1) + (L_B3 − L_B2) = Δ_P + Δ_H`。

在八个 stratum 内逐 unit 等权平均后，`mean(L_B3−L_B1)=mean(Δ_P)+mean(Δ_H)` 仅有 binary64 舍入差异，且八个差值均大于零。两个 ASER 分层分别为 AN0 `+0.002160027475763510`、AN1 `+0.006472889406173656`。因此，虽然这两层的 Δ_H 均为负（即相对较差的 B2，加入 H 后 loss 降低），该降低不足以抵消加入 P 相对 B1 的 loss 增加；不能说 H 的改善超过 B1，也不能称为 memory 识别。这只是已执行比较的代数说明，不是新实验或验收门槛。

## 独立核验与保留的失败记录

full producer artifact [`results.json`](results.json) SHA-256 为 `3b26f37b2339d2a61b649b100314f009266b3a8489d174deb0f2bdbe0d092253`；当前 code-bound input receipt [`run_receipt_revision_2.json`](run_receipt_revision_2.json) SHA-256 为 `726bd6b2f1f86b4fe5cb405cff70d6baeb398e5097d4a882bf6500f486b20448`。独立 full audit receipt [`audit/full_independent_receipt.json`](audit/full_independent_receipt.json) SHA-256 为 `2f1c4146b3d9c7eee9f31e246eb79d7e282e56fcc6f5ab996fc4275b70d4f90c`：`INDEPENDENT_NUMERICAL_MATCH`，860/260/80/76/76/8 个固定 rows 均已核对，数值 mismatch=0，连续量 abs/rel tolerance 为 `1e−10`；exact frame/label/fraction/weight/membership/status/column/category support 等契约字段按精确匹配。该审计核验可复现性，不单独赋予科学因果解释。

执行历史中的技术问题均保留，不能从记录中抹除：

1. 首次 smoke 在 `_score_requested_unit` 因读取 feature-only 字典中不存在的 `record_id` 抛出 `KeyError`；失败证据 [`smoke_failure_evidence.json`](smoke_failure_evidence.json) SHA-256 `ea6bedbe75ca1ae3ab7a5a71018090e10da654c55d1a8ae396aca36f20019416`。该次已读取 Y 并完成 860 block state，但未完成 target loss，也没有完整 score artifact；最小修复改为从 canonical episode metadata 取 record ID。没有改变科学模型、support、窗口、score 或 mask。
2. 首次 smoke independent audit 将 incomplete unit 的 whole-unit target ranges 报成 8 个 range-domain mismatch；原失败 [`audit/smoke_independent_failure.json`](audit/smoke_independent_failure.json) SHA-256 `91a5884d8d9f8d8457381e7518ff5a336e26599a39f05170539914df4bfdda56`。规则澄清为：只有全部 expected target 数据完整时才报告 whole-unit ranges；这不是 model-estimability gate，不隐藏 partial blocks 或 unsupported 状态。该次修正只在 independent audit reference 中，未改 producer、输入或科学定义。最终 smoke independent audit [`audit/smoke_independent_receipt.json`](audit/smoke_independent_receipt.json) SHA-256 `ef9547587de07a0b405657230ced90d13ffa02bd0baa677bbffa1b12f3d3b325` 数值/membership/status 差异为零。

## 解释边界

本研究给出的是有限、线性、source-fit OLS 对 processed-observation `ψ_F` 的 retrospective held-out-animal 预测误差；它不测完整相位、幅度或 neural state，也不识别 Bayes conditional information、因果效应、神经增益、Markov closure、memory mechanism 或刺激控制。即使 model MSE 正/负变化，也只对应本分析限定的 estimator/domain；unsupported query 不能判成“无 memory”。在实数变换模型 `Y'_t=a+b t+cY_t`、`c>0` 下，`ψ_B` 代数不变；这不保证实际存储 float32 转换/量化后严格相等，有限精度量化仍可能破坏精确不变性，作为竞争解释保留。因此，已知 affine/global-scale 分量仅在该理想实数变换模型下抵消，不能据此断言实际 pipeline 的全局 future dependence 已消失。未知非不变 filter/fill/QC temporal support、边缘处理、量化及未测量物理刺激/时钟仍限制解释。`ψ_F` 的局部 normalizer 是 label 定义，不进入 predictor。没有 online/causal/Markov 或“无 memory”裁定，也没有 p 值、CI、bootstrap、跨 strata 汇总或 global winner。
