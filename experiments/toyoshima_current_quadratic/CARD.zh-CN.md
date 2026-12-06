# Current 二次项（BQ）对照实验卡

*状态：Gate1 合同与输入冻结已写；未拟合 BQ、未预测、未计算任何 BQ score（真实或合成）。本卡是本轮新 study 的科学合同，冻结后不追改；runtime 状态另写 `README.zh-CN.md`。*

## 目的

在同一批冻结 source rows、exact weights 与 whole-physical-animal holdout 上，只新增一个 **固定** current-only quadratic 模型：

`BQ = onehot(s_C) + ψ_C + ψ_C²`

并与继承的 `B0/B1/BH` 比较，检验这个固定非线性 current 基函数是否能在有限 OLS held-out 预测中给出与 `ψ_H` 相当或不同的误差表现。BQ 与 BH 列数相同，但 effective complexity、共线风险与估计方差不必相同；本研究不预设 B1 已被证明错设，也不因 BQ 与 BH 同列数就称二者等价。

## 固定模型

K 为该 fold 的 eligible source episodes 中实际出现的 current sign 类别集合，取 `[-1,0,+1]` 的数值升序子集；只从 source 建列，不加 intercept，不新增 P×H、C×H 或其它乘积列，不扫描阶数/窗口/正则。

| 模型 | 固定 predictor columns | 维数 | 来源 |
|---|---|---:|---|
| B0 | `onehot(s_C)` | K | 继承，不重拟合 |
| B1 | `onehot(s_C)`, `ψ_C` | K+1 | 继承，不重拟合 |
| BH | `onehot(s_C)`, `ψ_C`, `ψ_H` | K+2 | 继承，不重拟合 |
| **BQ（新算）** | `onehot(s_C)`, `ψ_C`, `ψ_C_squared` | **K+2** | 本 study 独立 WLS |

- `ψ_C_squared := float64(ψ_C) * float64(ψ_C)`：对冻结 block row 中已存在的 binary64 `ψ_C` 做一次 binary64 自乘。不得由 `U_tilde_exact`/`s2_exact` 重算有理平方，不得转 higher precision，不得 clip、中心化、正则化或改用另一 basis。
- **BQ 的唯一 target prediction 定义**：`float64(x_row @ WLSFit.beta)`，其中 `beta` 是 `original_unscaled_declared_columns` 基的 public 系数，`x_row` 按同一 unscaled declared 列顺序构造；继承的 B0/B1/BH predictions 逐值复用，不重算。训练仍在内部使用 source-only positive L2 列缩放与 `beta = theta / d`；预测不回到 scaled theta，也不访问私有 `_beta_scaled`/`_vt`，不重新分解。
- `predict_and_leverage` 只用于取得 source-weighted leverage 与诊断 status；其返回的 prediction 不作为 canonical prediction，`h` 非 finite 时只把 leverage 置 `null` 并保留诊断 status，**不得**因此把 canonical prediction finite 的 unit 移出 common domain。
- `ψ_C`、`ψ_H`、`ψ_F` 仍为既有 per-block local 曲率/RMS 标量；不做新滤波、填补、归一化、圆整时钟或边界 epsilon。
- `B2 = onehot + ψ_C + ψ_P` 与 `B3 = onehot + ψ_C + ψ_P + ψ_H` 存在于继承 snapshot，但**本轮不是比较对象**：不重拟合、不进入 result rows 的模型集合、不参与 contrast。
- 实现中的实际列名固定为 ASCII：`onehot_s_C={category:+d}`（source category `0` 时为 `onehot_s_C=+0`）、`psi_C`、`psi_C_squared`。本卡中的 `ψ_C`、`ψ_C²` 等写法只是人类可读记号，不进入列名或 JSON key。

## 冻结输入与复用

本 study 不读原始 `.npy` 信号、不读 YFP/CFP movies/pixels、不读 calcium label 文件、不重抽 feature、不做新采集或新 cohort。输入为上一轮已真实执行并由独立 Fraction/QR 路径核对的冻结产物；本卡声明“条件于已验证的 BH snapshot”，不声称本轮重新独立核查原始信号。

| 角色 | 路径 | 固定 SHA-256 |
|---|---|---|
| 冻结结果 snapshot | `experiments/toyoshima_history_ablation/results.json` | `580c394829b39991e7fd9568b2d5d138d30c8c10c3ca85dae7cd2f253222eb72` |
| 冻结运行 receipt | `experiments/toyoshima_history_ablation/run_receipt.json` | `45ff3ba9666d1f24e24908af61c834646cc57c00746d77136a803c975e9d3d9e` |
| BH 科学合同 CARD | `experiments/toyoshima_history_ablation/CARD.zh-CN.md` | `539e499922381afaba645372d577a93e6b8c971bf5f29512c06e31ed6f792a49` |
| BH protocol | `experiments/toyoshima_history_ablation/protocol.json` | `80b705dd0686e315cff95c3e06a954a978193b6a470f19a5d2c0e28d9bb21148` |
| BH input plan | `experiments/toyoshima_history_ablation/input_plan.json` | `efbc16d52e06fd3feddbdb4b6a30f160ddd4daf29af184e8c567ab7c1c5053d1` |
| BH result schema | `experiments/toyoshima_history_ablation/result_schema.json` | `7c50b0e6f63375535fd92d8eda528d33ed69528acef284b226ee78c0dafacb8b` |
| BH RESULTS（BQ 候选来源） | `experiments/toyoshima_history_ablation/RESULTS.zh-CN.md` | `67f27e4fedb67ef132dd779282db7745f353f3a3e135a7502e2cd3222125e183` |
| BH README（状态/边界） | `experiments/toyoshima_history_ablation/README.zh-CN.md` | `5a843fa579252255348024db51023b88edb423a10ea0d40e21edcdfd0541b1c8` |
| Full QR receipt | `experiments/toyoshima_history_ablation/audit/numerics/full_qr_receipt.json` | `d03595db37a958096f7a1f7c7ade374192577136c3df12d8bb48a400c09c5b67` |
| Claim review receipt | `experiments/toyoshima_history_ablation/audit/claim_review_receipt.json` | `acc5df6f4be16fe693c718533efd991a1d1886a2fa69a7e5876301e00940b535` |
| canonical metadata source plan | `experiments/toyoshima_state_sufficiency/source_plan.json` | `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe` |
| generic 数值 primitive | `experiments/toyoshima_state_sufficiency/state_core.py` | `892274332729801a439d23d368ec9eff921a8f0d3724db855bcdecdd685ddb4a` |
| 可复用 snapshot 解析接口 | `experiments/toyoshima_history_ablation/history_core.py` | `cedd610a505fe839b295361fad96ea0f5119927c1c37f25a3bc73836164c15fd` |

复用语义：

- **860 block rows**：`block_id`、exact `U_tilde`/`s2` 字符串、`sign`、float64 `psi`、cycle means/centers/bounds、支持状态全部从 snapshot 无损继承；`missing_label` 的 168 行保留，不裁剪 partial blocks。
- **260 episode rows**：`episode_id`、`target_unit_id`、animal/AN/neuron/record_id/anchor_index、`block_refs`、`target_weight_exact` 只从 canonical episode metadata 读取；feature/label 只从 `block_refs` 指向的 block rows 解析。上一轮真实 smoke 曾因从 feature-only dict 反查 record 元数据失败，本 study 禁止重犯。
- **76 source fold rows**：`target_animal`、heldout record ids、eligible donor animals、source episode ids/weights、category support、source ranges、target ranges 与 B0/B1/BH fits 继承。source 权重按 `Fraction` 字符串恢复；JSON float 按 binary64 原值读回。
- **80 record rows / 76 unit rows**：unit、record、expected record/anchor membership 与继承的 B0/B1/BH losses/predictions/leverages 继承；不重新挑选 anchor/record 平均。
- **8 stratum rows**：stratum id、expected units 与 neuron/AN 归属继承；primary 估计量按本卡重算，不继承旧 4-primary 定义。

**允许复用的公开接口**（均按 pin 的 SHA 只读导入）：

- `history_core.build_episode_features(snapshot)` → `resolve_episode`：canonical episode metadata、P/H/C/F `psi`、`sign_C`、F exact signature、`target_weight_exact`。
- `history_core.expected_target_episode_ids`、`history_core.verify_target_weights`、`history_core.verify_fold_membership`：model-agnostic 的 membership/weight 核对。只对完全 supported 的 target units 调 `verify_target_weights`（与继承 production 路径一致）。
- `state_core.fit_weighted_ols`、`state_core.predict_and_leverage`：p 任意，`beta` 已在 `original_unscaled_declared_columns` 基。canonical prediction 只用 public `beta` 的 unscaled dot product；`predict_and_leverage` 仅提供 leverage 与诊断 status。

**禁止复用**：`history_core._inherited_models_scored`（只看旧 4 模型、不含 BH）、`history_core.score_unit`/`summarize_stratum`/`run_pipeline`（硬编码 5 models/4 primary）、`state_core.aggregate_unit_losses`/`aggregate_target_unit_losses`/`summarize_stratum`（`MODEL_NAMES` 硬编码旧 4 模型）、`state_core.model_columns`/`predictor_row`（模型名闭合）。不 clone 这些函数，不 monkeypatch `MODEL_NAMES`/globals，不建立兼容分支，不另造通用框架。BQ row、loss、nested aggregate 与 stratum summary 用少量本地显式代码实现。

## Source 与 target 合同

- 固定 cohort：20 records、17 physical animals、19 animal×AN、65 anchors（AN0=45、AN1=20）、860 block rows、260 episode-neuron slots、80 record-neuron slots、76 animal×AN×neuron units、8 AN×neuron strata；不扩 cohort、不外推。
- 每个 target 是整只 physical animal 的 animal×AN×literal-neuron unit；该动物所有 AN 的 primary records 均从 donor/context 排除。Donor 限同 AN/literal neuron；source animal 必须拥有全部 expected matching-AN records 及全部 anchors 的完整 P/H/C/F 支持；缺一项即整只 donor 排除并保留原因。该 eligibility 与权重集合直接从 snapshot 继承；若 metadata 复核不一致则中止，不静默改成员。
- P/H 虽不进入 BQ predictor 列，其完整支持仍进入 eligibility 与 common-domain gate；不得因 BQ 不用 P/H 而放宽支持域。
- `w_source = Fraction(1, D*R_a*J_r)`，`D` 为 eligible donor animal 数，`R_a` 为该 animal 的 expected matching-AN record 数，`J_r = N_r − 12`；animal→record→anchor 先 exact Fraction 后一次转 float64。`w_target = Fraction(1, R_u*J_r)`；anchor→record 嵌套平均，stratum 内 unit 等权。
- B0/B1/BH/BQ 使用完全相同的 source rows、exact weights 与 target weights；不因模型另建池、另选 anchor 或另定 mask。权重是声明的等动物/等 record/等 anchor 估计权重，不是 inverse-variance/precision 权重。

## Common domain / mask

对每个 target unit，新 common complete-estimable domain 为以下条件的交集：

1. 该 unit 在继承 snapshot 中为 `scored`（旧 complete-estimable domain；14 个 `unsupported_target_unit` 保持 unsupported，绝不 resurrect）；
2. 全部 expected target records/anchors 的 P/H/C/F 支持完整、finite、`s²>0`，且 target `s_C` 都在该 fold 的 source 类别集合中（继承条件）；
3. B0/B1/BH 的继承 fit 状态为 `full_rank`（invariant；若异常则报告，不修补）；
4. **BQ 在该 fold 实际满秩**，且全部 expected target episodes 的 canonical `x_row @ beta` prediction finite。Leverage 是否 finite 不进入 common-domain gate。

规则：

- 新 domain **必须按 BQ 实算 rank 确定**，不得硬编码旧 62/76；旧域 62/76、64/80 records、207/260 episodes、76/76 folds、B0/B1/BH 共 228/228 full_rank 只是继承参考事实。
- 同列数不保证 BQ 满秩：`ψ_C_squared` 可能与 onehot 与 `ψ_C` 线性相关（Gate2 合成用例给出 `C²=(1/4)d⁻−(1/8)d⁺+(3/4)C` 的 rank-3 反例），因此新 common 可比旧 BH 域小。
- 若 BQ 导致域缩小，必须显式列出被排除 unit ID、fold、BQ rank/status/tau/singular values 与 old-vs-new counts；不得静默缩域。
- 缩小后，所有继承模型（B0/B1/BH）的 stratum 对照 means **在同一个新 mask 上重算**（只对继承 unit losses 做等权平均，不 refit、不改舍入）；不得沿用不同域上的旧 mean。
- mask 是计算估计状态，不因 loss 好坏、median、sign count 或模型单独删减；complete-estimable 不等于科学支持。
- B0 在同一 mask 上作为原始 baseline 报告；其 fit 状态作为 invariant 记录，不额外按模型缩域。

## 估计量

对同一 unit 的四个模型 losses `L_B0, L_B1, L_BH, L_BQ`（unit loss 为 exact target weights 下 anchor→record 嵌套平均）：

| ID | 定义 | 角色 |
|---|---|---|
| `Q_noH` | `L_BQ − L_B1` | **primary**：无 H 时增加 current 二次项 |
| `H_vs_Q` | `L_BH − L_BQ` | **primary**：非嵌套 BH vs BQ——以 `ψ_H` 列替换 `ψ_C_squared` 列的配对风险差；不是增量 H 效应 |
| `Q_minus_B0` | `L_BQ − L_B0` | secondary 实际 baseline 对照 |
| `BH_minus_B0` | `L_BH − L_B0` | secondary 实际 baseline 对照 |
| `H_noP` | `L_BH − L_B1` | secondary，与旧 `H_noP` 同 estimand |

- 负值表示“新增/替换 predictor 列对应的 finite-OLS held-out MSE 较低”；正值表示较高。它只描述指定有限预测，不识别 conditional information、memory、Markov closure、控制律或 causality。`H_vs_Q` 不是 nested 对比。
- Unit 级保留全部 4 个 losses 与 5 个 contrasts，全部为 float64 或 `null`。
- 每个 AN×neuron stratum 的 **primary** 估计量是 common domain 内 unit 的等权 mean，仅两个 key：`Q_noH`、`H_vs_Q`。
- Primary 的 secondary 描述：unit contrast median、min-max range、negative/zero/positive counts，仅这两个 key。
- 其余 secondary 对照 `Q_minus_B0/BH_minus_B0/H_noP` 只在 stratum 上报告**标量 mean**；不报告其 median/range/sign counts，避免 6-key/4-key 误配。
- 各模型 mean loss：`B0/B1/BH/BQ` 四个 key。
- 无 p-value、CI、bootstrap、跨 stratum pooled score、global winner 或自动 scientific accept/reject；不做 model selection。

## 人工解释边界（程序不输出 pattern）

程序只输出 primary/secondary means、median/range/sign counts（仅 primary）与原始 contrasts；**不输出 pattern flag、不排序、不自动选择/接受/拒绝任何候选**。人工表述仅限：

- `mean(Q_noH) < 0`：与“在该 common domain 上，加入固定 current 二次项后 finite-OLS held-out MSE 较低”相容；同时报告 `mean(H_vs_Q)` 与 `mean(BH_minus_B0)`。
- `mean(H_vs_Q) < 0`：只表示在该 basis 与 domain 上 BH 的 finite-OLS held-out MSE 低于 BQ；不证明 H 携带 memory/information，也不证明 Markov closure。
- `mean(H_vs_Q) >= 0`：仅表示在该 common domain 的 finite unit-equal mean 上未显示 BH 的 finite-OLS held-out MSE 比 BQ 低；不构成 equivalence 或 non-inferiority，不是 H 效应或 memory 证据，也不证明 B1 正确。
- 若同一 stratum 同时 `mean(Q_noH) < 0` 且 `mean(H_vs_Q) >= 0`：只描述该固定 finite basis 与 common domain 上“current 二次项改善、且 BH 未优于 BQ”的相容模式；不是 equivalence/non-inferiority 证明，不是 H 效应或 memory 证据，也不是模型选择。
- 两个 primary mean 的符号或大小在 8 个 stratum 间不同：仅报告分层异质性；不得挑选 ASER/ASEL 等单层作为整体结论，也不得合并成全局 score。
- 无 common domain、source sign 类别缺失、支持/正尺度失败、BQ rank deficiency、target 不满足 expected records/anchors、prediction 非 finite：matched contrasts 为 `null`/indeterminate，不转译成零效应。

## 数值与诊断

- 仅 float64 weighted OLS；source-only positive weighted-L2 列缩放 `d_k = sqrt(sum_e w_e X_e,k²)`，不中心化、不加 intercept、不改 span。`A = diag(sqrt(w)) X_scaled`，`b = diag(sqrt(w)) y`。
- `τ = eps64 * max(n,p) * σ_max(A)`；只有全部声明列满秩才 SVD/OLS 求解；无 ridge、minimum-norm、clip、epsilon 调整或 fallback。BQ 的 rank/τ/singular values 必须实算并报告；`WLSFit.beta` 是 `original_unscaled_declared_columns` 基，内部 scaled theta 不得与 beta 混淆。
- Canonical BQ target prediction 固定为 `float64(x_row @ beta)`（unscaled declared basis）。`predict_and_leverage` 的 prediction 字段忽略，仅用于 leverage 与诊断 status；若其 scaled-dot 与 canonical dot 在 `1e-10` 外不一致，记录 discrepancy，不静默切换定义。`h` 非 finite 时仅 `weighted_leverage=null` 且保留 diagnostic status，不删 unit、不 gate common domain。
- BQ 必须由其自己的 source rows/weights 独立求解；不得从 BH 删除 `ψ_H`、不得复用 B1、不得用任何代数捷径。
- 继承 B0/B1/BH 的 folds/episode predictions/losses/leverages 与 unit/record losses 逐值复用，不重拟合、不重算、不改舍入。
- 诊断保留：source/target 的 `ψ_C`、`ψ_C_squared`、`ψ_F` min-max；target 值超出 source range 的 extrapolation flag（仅标记，不删）；各模型 source-weighted leverage（仅外推描述，不是 prediction variance/CI）；source sign category support（episode 数、exact weight mass、donor 数）；nominal df（仅名义自由度）。
- Target whole-unit ranges 仅在全部 expected target data 完整时报告，且不以 model fit 为 gate；partial unit 的 target ranges 为 `null`，但 partial blocks/status 仍可见。Source ranges 按 eligible source data 报告，不因 target 缺 label 抹掉。
- `exact_constant_ψ_F` 由 exact `(sign(U_tilde_F), U_tilde_F² / s_F²)` Fraction 对是否全部相同判定，要求 `s_F²>0`；不使用 EPS/near-constant cutoff。
- 数值比较容差：float64 absolute/relative `1e-10`；ids、labels、frame bounds、Fraction 字符串、weights、membership、statuses、声明列集合、anchor 血缘、category support、exact-constant flag 精确比较。

## 输出合同

新 study 目录：`experiments/toyoshima_current_quadratic/`；`audit/` 由独立 reviewer `BQIndependentReview` 独占，本 worker 不写。旧 `experiments/toyoshima_history_ablation/`、`experiments/toyoshima_state_sufficiency/` 及其它 experiments 全部只读。

计划输出（create-only，不覆盖任何旧文件）：

- `results.json`：`block_rows` 860（继承）、`episode_rows` 260（4 models：B0/B1/BH 继承 + BQ 新算；`snapshot_models` 保留 B0/B1/BH 原值）、`source_fold_rows` 76（继承字段 + `fits` 中 B0/B1/BH 继承、BQ 新算）、`record_rows` 80、`unit_rows` 76、`stratum_rows` 8。
- `run_receipt.json`：输入/代码 SHA、runtime、phase、row counts、create-only 状态、无原始 `.npy` 读取与旧文件只读声明。
- smoke 对应 `smoke_results.json` / `smoke_receipt.json`，同样 create-only；requested targets 沿用 animals `1,15,17,23` 的全部 AN×neuron units（24 requested），其余 unit 标 `not_requested_smoke`。smoke 必须使用完整 fold 逻辑与 exact inherited weights，不得用简化/placeholder 拟合；`snapshot_models`/`snapshot_losses` 只是旧 full 观测的继承血缘，对未 requested unit 不得把旧 full 结果呈现为本次 smoke 的新 score。

固定 IDs：`target_unit_id`、`episode_id`、`block_id`、`record_neuron_id`、`stratum_id`。模型 ID 固定 `B0/B1/BH/BQ`。Contrast ID 固定 `Q_noH/H_vs_Q/Q_minus_B0/BH_minus_B0/H_noP`。

Status 词表：unit `scored` / `unsupported_target_unit` / `undefined_source_sign_category` / `undefined_source_fit` / `undefined_prediction` / `not_requested_smoke`（仅 smoke scope，不计入 undefined）；fold `fits_estimable` / `source_fit_undefined` / `unsupported_no_eligible_donor` / `not_requested_smoke`（仅 smoke scope）；episode `scored` / `unsupported_target_unit` / `not_requested_smoke`（仅 smoke scope）；stratum `complete_domain` / `empty_common_domain`。`requested` boolean 与 scope status 分离，`undefined_units = requested_units − complete_estimable_units`，未 requested 的 unit 不进入 undefined。

空域语义：结构性 counts（`expected_units`、`requested_units`、`unrequested_units`、`complete_estimable_units`（可为 0）、`undefined_units`、`scored_episode_count`）始终为整数；coverage 以两个整数 `n` 与 `expected` 报告，比值本身不是整数。估计/分布统计（means、median、range、sign counts、variance、exact-constant flags）在空域或未定义时为顶层 `null`，不得用 `0` 或 `all([])=true` 代替；不输出 pattern flag。

## 执行阶段与 review gates

1. **Gate1（本轮）**：合同/输入冻结。产出本卡、`protocol.json`、`input_plan.json` 与 progress；只做 metadata-only 核查（SHA/布局/计数/身份/权重与 membership 接口核对），不计算 BQ 真实或合成拟合/预测/score。`BQIndependentReview` 做合同一致性 review；Parent 核 hash 后单独 GO 实现。
2. **Gate2**：实现 + 唯一永久 synthetic end-to-end regression（真实 JSON 文件 fixture，经同一 production loader → canonical episode metadata → `block_refs` → BQ fit/predict → loss/aggregate） + 真实 smoke + full + 独立重算。测试至少覆盖：已知解析 BQ beta/prediction/leverage/MSE；`ψ_C²` 只来自冻结 `ψ_C`；exact nested weights；BQ rank-deficiency 的 fold/target 标不可估且 matched loss/contrasts 为 `null`、ranges 保留；不得 minimum-norm、不得 hardcode 旧 62；create-only 拒绝覆盖。Gate2 的解析 oracle 与 rank-3 反例见 `protocol.json` 的 `analytic_oracles`（均为推导，不是已观察 cohort 结果）。
3. **Gate3**：结论/复现。独立 review 聚焦 claim-to-evidence 边界与 read-only 复现；不要求覆盖/重跑 create-only 结果。

运行约定（Gate2 才执行）：`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m experiments.toyoshima_current_quadratic.runner --phase smoke|full`。仅使用 package CLI；不运行旧 direct script。若 native eval 先设 `sys.dont_write_bytecode=True`。

## 解释边界

- 本卡使用已暴露的 cohort、scalar/current `ψ`、旧 BH/BQ 候选与旧结果，不是 blind preregistration；旧 cohort 已暴露。
- 有限 OLS held-out MSE 的变化只说明指定 processed-observation predictor 在该 common complete-estimable domain 上的误差变化；不识别 Bayes conditional information、unique latent coordinate、neural state sufficiency、memory、causal gain、physical stimulus control 或 online forecast。
- 同列数不等于相同 effective complexity 或估计方差；BQ 的二次项可能与 onehot/`ψ_C` 共线并在个别 fold 不可估，这是估计状态而非科学结论。
- 非改善可能来自有限样本估计误差、线性族错设、source→target 分布/预处理迁移、共线导致的方差；不构成 information 或 memory 的反证。
- 未知非不变 filter/fill/QC temporal support、edge handling、float32 quantization 与缺少实测物理 clock/input 仍限制结论；只作 retrospective processed-observation prediction。
- 全 8 个 stratum 必须报告，不能只挑 ASER/ASEL 或任一 layer；没有 pooled score、global winner 或统一科学 accept/reject。
