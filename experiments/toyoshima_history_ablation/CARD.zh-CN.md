# Current+H 消融（BH）实验卡

*状态：Gate1 合同已写，未拟合 BH、未预测、未计算任何 BH score。旧 study 的 `NEXT_CARD.zh-CN.md` 继续保留其历史 UNEXECUTED 标记，本卡不修改旧文件；本卡只登记新 study 的执行合同。*

## 目的

在既有 current-sign + `ψ_C` 基础上补齐 P/H 2×2 消融的缺失格：`BH=current+H、无 P`。BH 是唯一新增模型；B0/B1/B2/B3 的 source fits、episode predictions/losses 与 membership 全部继承上一轮已独立核验的冻结 snapshot，不重拟合、不改舍入。所有比较仍是同一批 processed-signal held-out animal×AN×literal-neuron unit 上的有限 OLS 预测误差，不是因果、信息论或记忆机制检验。

## 固定模型

K 为该 fold 的 eligible source episodes 中实际出现的 current sign 类别集合，取 `[-1,0,+1]` 的数值升序子集；只从 source 建列，不加 intercept，不新增 P×H 乘积列，不扩模型菜单。

| 模型 | P | H | 固定 predictor columns | 维数 |
|---|---|---|---|---:|
| B0 | — | — | `onehot(s_C)` | K |
| B1 | 无 | 无 | `onehot(s_C)`, `ψ_C` | K+1 |
| B2 | 有 | 无 | `onehot(s_C)`, `ψ_C`, `ψ_P` | K+2 |
| **BH（新算）** | **无** | **有** | `onehot(s_C)`, `ψ_C`, `ψ_H` | **K+2** |
| B3 | 有 | 有 | `onehot(s_C)`, `ψ_C`, `ψ_P`, `ψ_H` | K+3 |

B0 只是原始 baseline，不是 2×2 factorial 的一格，也不因某格表现较差就被称为“最优”。`ψ_P/ψ_H/ψ_C/ψ_F` 仍为既定 per-block local 曲率/RMS 标量；不做新滤波、填补、归一化、圆整时钟或边界 epsilon。

## 冻结输入与复用（条件于已验证 snapshot）

本 study 不读原始 `.npy` 信号、不读 movies/pixels、不重新提取 Y、不生成新 feature 或新 cohort。输入为上一轮已由独立 audit 数值核对过的冻结产物；本卡明确声明“条件于已验证的上一轮 snapshot”，不声称本轮重新独立核查原始信号。

| 角色 | 路径 | 固定 SHA-256 |
|---|---|---|
| 冻结结果 snapshot | `experiments/toyoshima_state_sufficiency/results.json` | `3b26f37b2339d2a61b649b100314f009266b3a8489d174deb0f2bdbe0d092253` |
| 运行 receipt | `experiments/toyoshima_state_sufficiency/run_receipt_revision_2.json` | `726bd6b2f1f86b4fe5cb405cff70d6baeb398e5097d4a882bf6500f486b20448` |
| source plan | `experiments/toyoshima_state_sufficiency/source_plan.json` | `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe` |
| 旧 protocol | `experiments/toyoshima_state_sufficiency/protocol.json` | `d026ab4f8ebd4936ff1031d59c8661d62811d7b75dc4af3c5d3db32c548f8917` |
| 父候选卡 | `experiments/toyoshima_state_sufficiency/NEXT_CARD.zh-CN.md` | `a1d211dc7f40f846aceb72a5069571ccc9db61952eb0c7a8e93dbc425bceff3e` |
| 独立数值 receipt | `experiments/toyoshima_state_sufficiency/audit/full_independent_receipt.json` | `2f1c4146b3d9c7eee9f31e246eb79d7e282e56fcc6f5ab996fc4275b70d4f90c` |
| 独立 claim review receipt | `experiments/toyoshima_state_sufficiency/audit/claim_review_receipt.json` | `739102e54278c5cccad2cda4a121b3bb2457232cd8d2d68b2b79f5e139f8222d` |
| 通用数值 primitive | `experiments/toyoshima_state_sufficiency/state_core.py` | `892274332729801a439d23d368ec9eff921a8f0d3724db855bcdecdd685ddb4a` |

复用语义：

- **860 block rows**：`block_id`、exact `U_tilde`/`s2` 字符串、`sign`、float64 `psi`、cycle means/centers/bounds、支持状态全部从 snapshot 无损继承；`missing_label` 的 168 行也保留，不裁剪 partial blocks。
- **260 episode rows**：`episode_id`、animal/AN/neuron/record_id/anchor_index/target_unit_id、`block_refs`、`target_weight_exact` 只从 canonical episode metadata 读取；feature/label 值从 `block_refs` 指向的 block rows 取，绝不从 feature-only dict 反查元数据。上一轮真实 smoke 曾因从 feature-only dict 取元数据失败，本 study 禁止重犯。
- **76 source fold rows**：eligible donor animals、heldout record ids、source episode ids、exact source weights、category support、source ranges、target ranges 与 B0–B3 fits 全部继承。source 权重按 `Fraction` 字符串恢复；JSON float 按 binary64 原值读回。
- **80 record rows / 76 unit rows**：unit、record、expected record/anchor membership 与旧 B0–B3 losses/predictions 继承；不因 BH 新增结果重新挑选 anchor/record 平均。
- **8 stratum rows**：stratum id、expected units 与 neuron/AN 归属继承；primary 估计量按本卡重算，不继承旧的 delta_P/delta_H 定义作为新对照。

仅拟合 **BH**。BH 行向量为 `onehot(s_C)`（source 类别顺序）+ `ψ_C` + `ψ_H`，由新的少量直白局部矩阵代码构造；数值求解必须通过 `experiments.toyoshima_state_sufficiency.state_core` 的 generic `fit_weighted_ols` 与 `predict_and_leverage`（FQ import）。BH 系数必须用其自己的 source rows/weights 重新求解，**不得**从 B3 系数删除 `ψ_P` 项、不得复用 B1 系数、不得以任何代数捷径代替 BH WLS。禁止复制旧 runner、复制旧 `model_columns`/`predictor_row`/`aggregate`/`summarize` 的硬编码 B0–B3 逻辑，禁止 monkeypatch `MODEL_NAMES`/globals，禁止把 BH 强塞进旧模型函数。

## Source 与 target 合同

- 20 records、17 physical animals、19 animal×AN units、65 anchors（AN0=45、AN1=20）、860 block rows、260 episode-neuron slots、80 record-neuron slots、76 animal×AN×neuron units、8 AN×neuron strata 全部固定；不扩 cohort、不外推。
- 每个 target 是整只 physical animal 的 animal×AN×literal-neuron unit；该动物所有 AN 的 primary records 均从 donor/context 排除。Donor 限同 AN/literal neuron；source animal 必须拥有全部 expected matching-AN records 及全部 anchors 的完整 P/H/C/F 支持；缺一项即整只 donor 排除并保留原因。该 eligibility 与权重集合直接从 snapshot 继承；若 metadata 复核不一致则中止，不静默改成员。
- `w_source=Fraction(1,D*R_a*J_r)`，`D` 为 eligible donor animal 数，`R_a` 为该 animal 的 expected matching-AN record 数，`J_r=N_r−12`；animal→record→anchor 先 exact Fraction 后一次转 float64。`w_target=Fraction(1,R_u*J_r)`；anchor→record 嵌套平均，stratum 内 unit 等权。BH 与 B0–B3 使用完全相同的 source rows/weights 和 target weights，不因模型另建池。
- 权重是声明的等动物/等 record/等 anchor 估计权重，不是 inverse-variance/precision 权重。

## Common domain / mask

对每个 target unit，只有同时满足以下条件才进入 common complete-estimable domain：

1. 全部 expected target records 与 anchors 的 P/H/C/F 支持完整、finite、`s²>0`；
2. 所有 target `s_C` 都在该 fold 的 source 类别集合中；
3. B1/B2/BH/B3 在该 fold 均可满秩估计；
4. 无 `undefined_prediction`/nonfinite 情形。

B0 在同一 mask 上作为原 baseline 报告；由正权重 source 类别可知 B0 列线性独立，但仍记录其实际 fit 状态作为 invariant 检查，而不是额外按模型缩域。

mask 是计算估计状态，不因 loss 好坏、anchor/record 平均或模型单独删减；complete-estimable 不等于科学支持。新 domain 必须按 BH 实算 rank 确定，**不得硬编码旧域的 62/76**；若 BH 导致域小于旧域，必须显式报告 exclusions、fold、模型、rank/status 与计数差异，不得悄悄缩域。旧域的 62/76、64/80 records、207/260 episodes、76/76 estimable folds 只是继承参考事实；原 4 模型 304/304 fits 满秩已由旧 audit 核对。

Target whole-unit ranges 仅在全部 expected target data 完整时报告，且不以 model fit 为 gate；partial unit 的 target ranges 保持 null，不隐藏 partial blocks/status。Source ranges 按 eligible source data 继承/报告，不因 target 缺 label 抹掉。空域时，结构性 counts（`expected_units`、`complete_estimable_units`（可为 0）、`undefined_units`、`scored_episode_count`）始终是整数；coverage 以两个整数 `n` 与 `expected`（或显式 `n/expected` 表示，比值本身不是整数）报告；分布、均值、median、range、variance、sign counts、exact-constant 等估计/分布统计为 `null`，不得用 `0` 或 `all([])=true` 代替。

## 估计量

对同一 unit 的五个模型 losses `L_B0,L_B1,L_B2,L_BH,L_B3`，固定四个 primary paired contrasts：

| ID | 定义 | 含义 |
|---|---|---|
| `H_noP` | `L_BH − L_B1` | 无 P 时增加 H |
| `H_withP` | `L_B3 − L_B2` | 有 P 时增加 H（与旧 `Δ_H` 同 estimand） |
| `P_noH` | `L_B2 − L_B1` | 无 H 时增加 P |
| `P_withH` | `L_B3 − L_BH` | 有 H 时增加 P |

- Unit 级保留全部 5 个 losses 与 4 个 contrasts。
- 每个 AN×neuron stratum 的 primary 估计量是 common domain 内 unit 的 **等权 mean**，分别报告四个 contrast、expected/complete-estimable/undefined unit 数与 `n/expected`。
- Secondary 仅描述：unit contrast median、range、negative/zero/positive 计数；各模型 mean loss。
- `DiD_H = H_withP − H_noP`（等价于 `P_withH − P_noH`）只作 unit/secondary 差异描述，不拟合 interaction predictor，不单独成为科学验收量。
- `BH_minus_B0 = L_BH − L_B0` 作为同 mask 上的明确 secondary 实际 baseline 对照，避免“优于较差 B1 即自称最优”。
- 无 p-value、CI、bootstrap、跨 stratum pooled global score、global winner 或自动 scientific accept/reject。

负值表示新增列对应的 finite-OLS held-out MSE 较低；正值表示较高。任何 finite MSE 方向都不识别 Bayes conditional information、latent/neural memory、控制律或 causality。

## 竞争模式（人工解释用，不由程序输出）

以下 pattern 只在同一已定义 common domain 上、按 stratum 的 primary means 人工判断；不合并 strata，不形成全局赢家。程序只输出四个 mean、secondary 统计与原始 contrasts，**不输出 pattern flag，不自动选择、接受或拒绝任何科学候选**；pattern ID 仅供人工表述。

| Pattern ID（人工标签） | 条件 | 允许的有限表述 |
|---|---|---|
| `H_noP_improves` | `mean(H_noP) < 0` | 与无 P 时该 finite-OLS held-out MSE 降低相容；同时报告 `mean(H_withP)` |
| `P_loss_compensation_compatible` | `mean(P_noH) > 0` 且 `mean(H_noP) >= 0` 且 `mean(H_withP) < 0` | 仅与该 cohort/common domain 中的 P-dependent loss-compensation pattern 相容；是人工描述，不是补偿机制认定 |
| `stratified_heterogeneity` | 两个 H 或两个 P 对照方向/大小不同 | 报告分层异质性；DiD 仅描述 |
| `both_H_contrasts_nonnegative` | `mean(H_noP) >= 0` 且 `mean(H_withP) >= 0` | 只与相应 finite-OLS directional predictions 不相容；不反驳底层 conditional information，不证明无 memory |
| `indeterminate` | 无 common domain、source sign 类别缺失、block support/positive-scale 失败、source rank deficiency、target unit 未满足 expected records/anchors 或模型不可估 | 所有 matched contrasts 为 indeterminate/unsupported；不转译成零效应 |

当空域或任一 mean 为 null 时，上述人工描述不可评估/不成立；程序不编码该判断，也不偏向任何解释。`ψ_F` exact-constant/near-constant 仅描述，不改变 mask、MSE 或上述边界，也不设 near-constant cutoff。

## 数值与诊断

- 仅 float64 weighted OLS；source-only positive weighted-L2 列缩放 `d_k=sqrt(sum_e w_e X_e,k²)`，不中心化、不加 intercept、不改 span。`A=diag(sqrt(w))X_scaled`，`b=diag(sqrt(w))y`。
- `τ=eps64*max(n,p)*σ_max(A)`；只有全部声明列满秩才 SVD/OLS 求解；无 ridge、minimum-norm、clip、epsilon 调整或 fallback。BH 的 rank/τ/singular values 必须实算并报告；`WLSFit.beta` 是 `original_unscaled_declared_columns` 基，内部 scaled theta 不得与 beta 混淆。
- 复用 inherited B0–B3 fit diagnostics 与 loss/predictions；BH 新 fit 用同一 source rows/weights。BH shared columns 的 source column norms 可作 invariant 描述，但不强制等于旧值（不得因此改值）。
- 诊断保留：source/target min-max、extrapolation flags（仅标记不删）、BH/各模型 weighted leverage（仅 source-weighted extrapolation 描述，不是 prediction variance/CI）、source sign category support（episode 数、exact weight mass、donor 数）、nominal df（仅名义自由度）。
- 不给 observation-noise variance、prediction interval、precision weight 或 CI。
- 数值比较容差：float64 absolute/relative `1e-10`；ids、labels、frame bounds、Fraction 字符串、weights、membership、statuses、声明的列集合、anchor 血缘关系、category support、exact-constant flag 精确比较。

## 输出合同

新 study 目录：`experiments/toyoshima_history_ablation/`；`audit/` 由独立 worker `HistoryAblationAudit` 独占，本 worker 不写。旧 `experiments/toyoshima_state_sufficiency/` 全部文件只读。

计划输出（create-only，不覆盖旧文件）：

- `results.json`：固定 semantic rows
  - `block_rows` 860：从 snapshot 无损继承并嵌入（不重算、不改舍入；实现可复用不可变对象引用，序列化仍保留全部行）；
  - `episode_rows` 260：metadata/block_refs 继承；`models` 为 `B0,B1,B2,BH,B3`（B0–B3 在 common unit 上逐值继承，BH 新算），`snapshot_models` 保留旧 B0–B3 原值供审计；
  - `source_fold_rows` 76：继承字段 + BH fit diagnostics；
  - `record_rows` 80、`unit_rows` 76：固定 losses/contrasts/status；
  - `stratum_rows` 8：四个 primary equal-unit means、secondary 描述与 null 语义；不输出 pattern flag 或自动候选判断。
- `run_receipt.json`：输入/代码 SHA、runtime、phase、row counts、create-only 状态、无原始 `.npy` 读取声明。
- smoke 阶段对应 `smoke_results.json` / `smoke_receipt.json`，同样 create-only；requested targets 沿用 target animals `1,15,17,23` 的全部 AN×neuron units（24 requested），其余 unit 标 `not_requested_smoke`，但 source fold 逻辑与权重必须与 full 一致，不得用简化/占位拟合。`snapshot_models`/`snapshot_losses` 只是旧 full 观测的继承血缘；对 `not_requested_smoke` unit 不得把旧 full 结果呈现为本次 smoke 的新 score，new `models`/`losses`/status 仍按本次 scope 与 common domain 生成。
- 独立重算与 claim/repro review 由 audit owner 写入新 `audit/`；本 worker 不写、不覆盖。

输出固定 IDs：`target_unit_id`、`episode_id`、`block_id`、`record_neuron_id`、`stratum_id`；模型 ID 固定 `B0/B1/B2/BH/B3`；contrast ID 固定 `H_noP/H_withP/P_noH/P_withH/DiD_H/BH_minus_B0`。空值必须显式为 `null`，不得把空域写成 0 或 `all([])=true`。

## 执行阶段与 review gates

1. **Gate1（本轮）**：合同/输入冻结。产出本卡、`protocol.json`、`input_plan.json`、progress；只做 metadata-only 核查（SHA/布局/计数/membership 规则），不计算 BH 真实拟合/预测/score。由 `HistoryAblationAudit` 做一次合同一致性 review；父会话核对 hash 后单独 GO。
2. **Gate2**：实现 + 唯一 synthetic end-to-end acceptance test + 真实 smoke + full + 独立重算。永久 regression 测试 `experiments/toyoshima_history_ablation/test_history_ablation_snapshot_e2e.py` 必须在临时目录写入**真实 JSON 文件格式**的合成 snapshot、source plan 与 input manifest（是合成文件 fixture，不是 mock 对象，也不是绕过 loader 手造 feature），通过同一个 production loader → canonical episode metadata → `block_refs` → BH fit/predict → loss/aggregate 全路径；配置路径作为明确函数参数传入，CLI 仍只读冻结真实 `input_plan`，测试不得 monkeypatch 全局、改真实 artifact 或 pins。测试应断言已知解析解 predictions/MSE、nested weights 与 common domain，并以实际 pipeline 数值回归抓上一轮“从 feature-only dict 取 record_id”的 KeyError；不新增额外 validation 或固定 dict-shape 测试。永久测试不读真实 snapshot 数值、不拟合真实 BH；真实 snapshot 端到端由另获 GO 的 smoke/full 证明。该测试通过后才允许真实 smoke/full；独立 review 聚焦 source identity、expected repeats/anchors、feature 来源、weights、BH rank/status、common mask、数值重算与隔离；无独立数值 match 不得进入结论阶段。
3. **Gate3**：结论/复现。独立 review 聚焦 claim-to-evidence 边界与 read-only 复现；不要求覆盖/重跑 create-only 结果。旧 study 文件继续保持只读。

运行约定（Gate2 才执行）：`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m experiments.toyoshima_history_ablation.runner --phase smoke|full`。已知 Python 3.11.17、NumPy 2.4.6；实际 runtime 在 receipt 捕获。仅使用 package CLI；不运行旧 direct script。若 native eval 先设 `sys.dont_write_bytecode=True`。

## 解释边界

- 本卡使用已暴露的 cohort、scalar/current `ψ` 与旧结果，不是 blind preregistration。
- 有限 OLS held-out MSE 的变化只说明指定 processed-observation predictor 在该 common complete-estimable domain 上的误差变化；不能证明 conditional information、unique latent coordinate、neural state sufficiency、memory、causal gain、physical stimulus control 或 online forecast。current+H 若改善也仅是该有限预测结果。
- 非改善可能来自有限样本估计误差、线性族错设、source→target 分布/预处理迁移；不构成 information 或 memory 的反证。
- 未知非不变 filter/fill/QC temporal support、edge handling、float32 quantization 与缺少实测物理 clock 仍限制结论；只作 retrospective processed-observation prediction。
