# BQ 独立设计审阅与 Gate1

**审阅范围：**仅独立数学合同、估计量/共同域、数值精度、消费者接口与可支持的 claims。文档先在新 CARD/protocol/input plan 出现前记录候选设计初审；父会话落盘合同后，已完成并在下文记录了 Gate1 批次一致性 review。审阅基于 BQ 候选、history-ablation 文档、冻结结果/审计元数据、state source plan 与 `state_core.py` 的只读内容。未计算 BQ、未拟合/预测/计分、未用 synthetic；未读取原始 `.npy`、YFP/CFP、pixels 或 calcium label 值。旧 experiments 只读。

## 结论摘要

固定比较 `BQ = onehot(s_C) + ψ_C + ψ_C²` 与继承的 `B1`、`BH`，在同一源 rows/weights、同一 whole-physical-animal holdout 和实际共同 complete-estimable mask 上，**在预先固定的有限 basis/processed-signal 预测问题上可证伪且边界足够窄**。这里能问的是：这一项指定的 current-only 二次 basis 是否在指定 held-out MSE 上减少了 B1 的误差，及 BH 与该固定 BQ 的误差方向如何；不是对任意非线性 current 模型的全面检验，也不是“记忆/因果/Markov”检验。

建议 primary 仅为每个 AN×literal-neuron stratum 的同 unit 等权均值：

- `Q_noH = L_BQ − L_B1`：负值表示固定二次 BQ 的有限 held-out MSE 低于 B1。
- `H_vs_Q = L_BH − L_BQ`：负值表示 BH 的有限 held-out MSE 低于 BQ；正值表示 BQ 低于 BH。它是**非嵌套模型比较**，不是“加入 H”的增量参数效应。

人工条件 `mean(Q_noH)<0` 且 `mean(H_vs_Q)>=0` 仅与“这个固定二次 basis 可产生与观察到的有限 H 收益相容的误差模式”相容。`H_vs_Q>=0` 不构成等效性/非劣证明，也不能证明 BQ 解释或消除了 H 信息；无 CI、预设等效界值或精度设计时，措辞必须保持为有限样本描述。反向 `H_vs_Q<0` 只表示 BH 在本共同域的该 basis 对比中有较低 MSE，不识别 memory、信息或机制。`Q_noH>=0` 也只表示该固定二次列在本次拟合下未降低均值损失，不反驳其它非线性形式。同一单位有恒等式 `(L_BH−L_B1) = H_vs_Q + Q_noH`；`BH−B1` 可作 secondary，并能检查 primary 是否用了同一 common mask。

## 合同要点与具体建议

1. **列构造严格固定。** 每个 fold 的 one-hot categories 取该 fold eligible source episodes 实际 `s_C` 的数值升序子集 `[-1, 0, +1]`；`onehot(s_C)` 饱和当前 sign，随后列为 `ψ_C`、`ψ_C²`。无 intercept、无额外列、无中心化、无其他 basis/menu；因为 source/target 可用 signs 均由 one-hot 覆盖，常数列已是 one-hot 列之和，新增 intercept 会精确共线。`ψ_C²` 应是从冻结结果按 binary64 读回的 stored `ψ_C` 自乘；不要从 `Ũ/s²` 重建、转换精度、舍入，或在 target 上估计缩放。
2. **必须真实重解 BQ。** 对每个 target fold，用与继承模型完全相同的 eligible source rows 和 exact source weights，对 BQ 自己的列矩阵单独解 WLS；不能从 BH/B3 删除列、由 B1/BH 系数代数拼接，或把相同列数当作同一个拟合。BQ 与 BH 均是 `K+2` 列，但有效复杂度/估计方差不因此相同。
3. **复用与新算边界清楚。** B0/B1/BH 的 frozen fits、predictions、losses 原值继承，不 refit、不修舍入。仅新算 BQ fit/prediction/loss 与新 contrasts；即使新 BQ common mask 缩小，也须在新共同 mask 上重汇总 B0/B1/BH 的 stratum means，不能把旧 62-unit 的旧均值直接拼进来。保留所有预定 semantic ID/slot，unsupported 不是零损失。
4. **共同域须逐 target fold 实算。** 以 history 原 complete domain 为基底：完整 expected target records/anchors 的 P/H/C/F support、finite 且 `s²>0`，source sign 类别覆盖、B0/B1/BH 原可用状态，再与 **实际 BQ full-rank 且全 expected target prediction finite** 相交。P/H 不进入 BQ predictor，仍要作为支持/完整度条件，避免给 BQ 不公平地放宽目标样本。旧 62/76 只是历史参考，绝不可硬编码。mask 不得由 loss/contrast/均值方向选择；BQ rank 或预测失败时报告 fold/unit、status、rank 与旧/新域计数，并在相同缩域上重算全部模型均值。
   关键 rank 反例（Parent 提供的代数 fixture；本轮未运行、不是观察数据）：source `C=[−1/4,−1/4,1/4,1/2]`、`H=[0,1/4,0,0]`，且 `C²=(1/4)d−−(1/8)d++(3/4)C`，其中 `d−, d+` 是两类 one-hot。于是 B1 rank=3、BH rank=4，但 BQ rank=3；BH full rank **不能**推得 BQ full rank。应保留实际 BQ rank gate，不能用旧 BH full-rank 或相同列数替代。可将此作为唯一关键新增 consumer regression 边界（只验证秩/状态与 no-fallback；本轮不实现或执行），并按实际 common-ID intersection 重汇总旧模型均值。
5. **权重与精度。** source `Fraction(1/(D·R_a·J_r))` 按 eligible donor → expected record → anchor 分组恢复，并用 source plan 交叉核验；仅一次转 binary64 进入拟合。target 权重 `Fraction(1/(R_u·J_r))` 保证 anchor-record nested mean；stratum 内 target units 等权。它们是声明的估计量权重，不是 precision weights。沿用 source-only positive weighted-L2 scaling `d_k = sqrt(sum w x²)`，`A=sqrt(w)X/d`，不中心化；rank 阈值 `τ=eps64·max(n,p)·σmax`，严格 `σ_i>τ` 且所有列满秩才可解，无 ridge/minimum-norm/clip/epsilon/fallback。`beta` 仍是未缩放声明基。名义 df、source-weighted leverage 只作诊断，不是独立 n、CI 或 prediction variance。
6. **精度证据要分两层。** 近似 float64 数值（beta/pred/loss/summary）按约定 abs/rel `1e-10` 比较；ID、列名/顺序、Fraction、source/target membership、权重、status、单位/anchor 血缘、category support 与 exact flags 必须精确相等。独立核对路径应独立恢复 Fraction/按 source plan 分组重建权重，再对 BQ 源矩阵做独立 QR solve；不能 import producer 的 fit helper或拿旧 SVD/scorer 当 oracle。生产者与独立 reference 的唯一 prediction 定义建议均为 `float64 target_row @ public unscaled beta`；不要把 scaled-helper dot 当成溢出/误差时 fallback。QR 用于求解不能导致悄然采用不同 rank 判据。
7. **统计摘要/空值。** 保留 unit 级 B0/B1/BH/BQ losses 与两个 primary contrasts。Secondary 均值对照为 `BQ−B0`、`BH−B0`、`BH−B1`，另报每个模型的 mean loss；median/range/negative-zero-positive counts 仅对应两个 primary。每个 stratum 结构计数始终为整数；均值、median/range/sign counts 等统计在空域时为顶层 `null`，不可用 0 或 `all([])`。smoke 中 `requested`、requested-but-undefined、`not_requested_smoke` 分开；未请求不计为 undefined 或本次 score，旧 full snapshot 值只作 lineage 不冒充 smoke 结果。source ranges 依据 source eligibility 独立保留；target whole-unit ranges 只以全部 expected target data 完整为 gate，不依赖模型 fit；精确常量检查用 `Fraction(sign(Ũ), Ũ²/s²)` 对，零容差，无 epsilon/near-constant cutoff。

## 易错的消费者接口

- `episode_rows` 的 canonical metadata 才是 `record_id/anchor_index/animal/AN/neuron/target_unit_id` 来源；`block_refs` 仅用于从完整 `block_rows` 取 block feature/value。不可从 feature-only dict 反向拿 episode metadata；这是既往 pipeline 已出现过的接口失配类型。
- `source_fold_rows` 中继承的 eligible donors、source episode IDs、exact Fraction weights、source categories 是权威值；不能按 BQ 改 source pool。BQ 的类别顺序从数值排序重建，不能按 JSON 首遇顺序或 map 顺序。
- `state_core.py` 里旧 `MODEL_NAMES` 只覆盖 B0/B1/B2/B3；不得把 BQ 硬塞进旧模型包装/聚合器或 monkeypatch 全局。通用 producer primitive 的接口可复用，但独立审计不能以其结果为 oracle。历史 BH/B3 四格和旧 `Δ_H` 不应误作本轮 primary；本轮只评 BQ/B1/BH 及声明的 secondary。
- `ψ_C²` 必须由与 fit 一样的 stored `ψ_C` binary64 值自乘；target prediction 使用训练时同一列次序和 source norms。任何 target scaling、截距、跨模型单独删 anchor/record、因 rank/score 之外条件移除 unit 都会改变合同。
- 最小 boring prediction/leverage 方案：新 BQ 预测只用 public `WLSFit.beta`（原声明列基）构造 float64 `target_row @ beta`，这是唯一的 prediction definition，不是错误时 fallback；不依赖私有 `_beta_scaled/_vt`。调用未修改的 `predict_and_leverage` 仅取 leverage/status，忽略其 prediction。它的 combined `nonfinite_prediction_or_leverage` 只应令 leverage 记 `null` 并保留 diagnostic status；只要 canonical dot finite，不得由 leverage/status 移出 common mask。canonical dot 本身 nonfinite 才是 prediction gate。这个语义避免 status coupling，但未缩放 dot 可能与 helper scaled-dot 因 binary64 运算顺序不同，或在极端值下 overflow；须把非有限 dot 当作明示 undefined prediction、把超出既定容差的数值差异报告为 mismatch，绝不静默切换定义。
- 结果消费者不得把 `null`、unsupported、unrequested、数值零混同；均值 denominator 是当前 stratum common-mask 的 units，不是 episodes/records，也不是 `17` 个动物的 independent-replicate CI。

## Claims 与外推边界

固定 cohort 为 20 records、17 physical animals、19 animal×AN、65 anchors、860 block rows、260 episode-neuron slots、80 record-neuron slots、76 animal×AN×literal-neuron units、8 strata；旧 common domain 是 62/76 units、207/260 episodes、64/80 records，均为历史对照而非本轮可硬编码的结果；units 不是 76 个独立动物。整只 physical animal 的所有 AN records 从其 donor/context 排除是必要的 leakage firewall，但同只动物的不同 AN/neuron unit 仍非独立采集。应报告分层有限预测描述，不做跨 strata pooled/global winner、p/CI/bootstrap 或自动科学接受/拒绝。

这不是 blind preregistration：cohort、scalar/current ψ 与旧结果已暴露。未知 filter/fill/QC temporal support、edge handling、float32 quantization、physical clock/input 均限制外推；结论只能落在该已处理信号、该 cohort、该 finite basis 和该 common complete-estimable domain。有限 H-vs-Q 方向不能证明/否定 neural memory、Markov closure、conditional information、causal control 或物理刺激预测。一个二次基失败不反驳任意 current-only nonlinear basis；BH 较优也不证明 memory。

## Gate1 一致性复核（通过；仅合同/metadata gate）

已读当前 CARD/protocol/input_plan，完成一次批次合同审阅；**Gate1 审阅通过**。实际 SHA：CARD `3e9f7d075d25d45ef50ddead6eef1f0d897ac2c325edd2318c7c20af31cb1136`、protocol `6eaf0f19b9c99af301f329d967100bdc8782d1497cfcab357bfb130bb85c69c1`、input_plan `54dd07426b86a31b7cbaf826bfff8ee2f9c8159373a14bb4657ab588983e85e1`。protocol 对 CARD/input_plan 的 pins 与实值相符，input_plan 对 CARD 的 pin 相符；14 个 input-plan pins（含全部只读旧 artifacts）已实际 SHA-256 复核并匹配。Gate1 结论仅为合同/metadata 接口一致；Parent 仍须按合同核 hash 后单独发 Gate2 implementation GO。本次未做任何 BQ fit、prediction、score 或 synthetic。

- CARD/protocol/input_plan 均规定唯一 BQ prediction 是原声明列基 public `WLSFit.beta` 的 float64 `x_row @ beta`；继承 B0/B1/BH predictions/losses/leverages 逐值复用、不重算。未修改的 `predict_and_leverage` 只作 leverage/status 诊断，h/status 不 gate 有限 canonical prediction。协议 numeric-fit 文字也已限定为新算 BQ。
- 独立数值路径明确用自有 Fraction 恢复/source-plan 分组 weights + QR solve，无 normal equations/minimum-norm/fallback；只读旧 producer/helper pins。`H_vs_Q` 是 BH−BQ 非嵌套替换 predictor 对照；`Q_noH`/`H_vs_Q` 为仅有的 primary，`Q_minus_B0/BH_minus_B0/H_noP` 为均值-only secondary；共同域实际 BQ rank/prediction gate、若缩域则同域重汇总继承 losses 的规则一致。
- smoke `not_requested_smoke` 与 requested boolean、undefined/scored 分开；ASCII 列名与顺序 `onehot_s_C={category:+d}`（零类 `+0`）、`psi_C`、`psi_C_squared` 固定；empty summaries 为 null、counts 为整数。Rank-3 反例明示旧 BH rank 不推出 BQ rank、且不提供任何 BQ cohort 数值。

Unscaled public-beta dot 与内部 scaled dot 在数学上等价但 binary64 运算顺序可能不同；合同把 public-beta dot 设为唯一 BQ 定义，超出 `1e-10` 记录 discrepancy、不做 fallback；canonical dot nonfinite 才记 `undefined_prediction`。此数值风险透明且不破坏合同一致性；h/status 仅诊断，旧 helper 未修改。


## 最小证据路径（后续阶段建议；本轮未执行）

1. Gate1 先核新 CARD/protocol/input_plan 实际文件哈希与交叉一致性：列/列序、source类别规则、继承 vs 新算、固定 cohort/weights/whole-animal exclusion、common-mask、两个 primary、null/status、no-fit 声明与 claim boundary；任何 mismatch 先修合同，不计算。
2. 经 Parent 单独 GO 后，仅实现预定 BQ 流程。对冻结 history snapshot/metadata/input pins 做只读哈希与结构检查；从 canonical episodes/block_refs/source folds 恢复 features、exact Fraction 和 categories；构造 BQ 列并用同一 source rows/weights 独立重解；target predictions/losses 只在新共同域完成后形成 unit losses/contrasts。
3. 以独立 Fraction/source-plan/QR reference 做一条完整数值对照：拟合状态与 rank/tau、unscaled beta、target predictions、losses、common ID set、单位层 nested aggregation 与 stratum summaries；近似数值按 `1e-10`，结构/血缘字段精确。审阅 receipts 与输出文件确实未写入任何旧路径；claim review 只核有限解释边界，不给 unified acceptance。history audit 可参考 pin-before-parse、receipt 与 compare 的**接口/语义**，但应只实现 BQ 所需的窄 reference，不复制其大型 reference/fixtures 或旧 SVD/scorer。

## 只读 pin 核验记录

审阅时通过实际 SHA-256 复核且与用户提供值匹配：

| 只读 artifact | SHA-256 |
|---|---|
| history `results.json` | `580c394829b39991e7fd9568b2d5d138d30c8c10c3ca85dae7cd2f253222eb72` |
| history `run_receipt.json` | `45ff3ba9666d1f24e24908af61c834646cc57c00746d77136a803c975e9d3d9e` |
| history `audit/numerics/full_qr_receipt.json` | `d03595db37a958096f7a1f7c7ade374192577136c3df12d8bb48a400c09c5b67` |
| history `audit/claim_review_receipt.json` | `acc5df6f4be16fe693c718533efd991a1d1886a2fa69a7e5876301e00940b535` |
| state `source_plan.json` | `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe` |
| state `state_core.py` | `892274332729801a439d23d368ec9eff921a8f0d3724db855bcdecdd685ddb4a` |

旧 results/README/CARD/protocol/input_plan/result_schema/run receipt 与 state source plan/code 仅读。history receipt 的技术 `MATCH` 是指定数值复算结果，不是科学机制验收；本次没有复跑它们，也没有读取原始信号/标签数值。

## Gate2 受控数值证据与状态语义

Parent 已澄清：episode 的 `target_status` 与未评分 episode model 的 `status`/`leverage_status` 使用同一粗粒度支持状态词表（`scored`、`unsupported_target_unit`、`not_requested_smoke`）。详细拟合/预测失败仍由 `unit_rows.status` 与 `source_fold_rows.status`/`fits.BQ` 保留；episode/model 的粗粒度共同域支持状态不代表继承 B0/B1/BH 的 source fit 失败。`snapshot_models` 仍逐值保留冻结血缘。reference 按该语义比较状态；没有放宽数值容差。

合成 fixture 修复后，我从受控 JSON 独立完成了以下核对（未打开真实结果）：

- `python -B -m unittest experiments.toyoshima_current_quadratic.audit.test_bq_reference`：**6/6 通过**；`OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS`、`NUMEXPR_NUM_THREADS` 均设为 `1`。
- full 与 smoke 的只读 consumer CLI 均 `PASS`、0 mismatch：
  `python -B -m experiments.toyoshima_current_quadratic.audit.bq_reconcile --manifest /var/folders/cp/gpj50sc52kz0z19vb19v9dvh0000gn/T/bq_fixture_proof_v2_52lpk_n5/fixture/input_plan.json --results /var/folders/cp/gpj50sc52kz0z19vb19v9dvh0000gn/T/bq_fixture_proof_v2_52lpk_n5/full/results.json`
  以及将 `--results` 换为 `/var/folders/cp/gpj50sc52kz0z19vb19v9dvh0000gn/T/bq_fixture_proof_v2_52lpk_n5/smoke/smoke_results.json` 的同一命令。临时篡改动物 1 的 BQ unit loss `+0.01` 后，CLI exit `1`、返回 `MISMATCH`（1 个数值 mismatch）。
- 独立 source-plan 重建验证了整只目标动物排除、每折 3 个 eligible donors 且各 donor exact weight mass 为 `1/3`、source-fold row/weight 精确一致、冻结 B0/B1/BH fits 均 full-rank，以及旧事实 `episode squared residual → anchor 等权 record loss → record 等权 unit loss` 一致。手推 BQ 受控 case 恢复 beta `[1/8, 1/4, 1/2, -1/4]` 与 unit loss `7/256`；4 折 BQ rank 为 `4,4,3,4`，动物 3 的 BH rank 为 4。旧 scored IDs 为 4 个合成 unit，新 common IDs 为动物 1、2、4。smoke 仅 request 动物 1，动物 2–4 为 `not_requested_smoke`。
- 受控输入/输出 SHA-256：manifest `4afeb4c7846abbc8f9d95472ae40a20977a1be2f70e23a72c06e11af80a95920`；snapshot `6ac4180951e65620969f99fd802007becea61e46599b4d4fdaf74d1ea686ab05`；source plan `ed0563de43f6d0b0c8bbecbe595bae2adb6839f654c816037cb25d4093b190a6`；full results `6986bb7b0070066f606245bb9a7ee288703b86c88808262d002419b9b22605f6`；smoke results `f40a9f758a959813a663cdd2549f0d69cbe146832c56f2058461bcfd85e61cfd`。

audit 自有代码 SHA-256：`bq_reference.py` `b2e846f425a0d354669fa788cac1075b4abeedf890da3860cf65b74fb8a16482`；`bq_reconcile.py` `366769f527a4f791d2929b48cc1fbca9af3a2d223c72b5fa7912cc5ac2e3b2b9`；`test_bq_reference.py` `f4de668fcc8880855ad701641a1843ba825cbfe5920263e7c4bbaf797fb1caae`。

## Producer GO/HOLD 时序与独立真实数据 audit（Gate2）

据 Parent/producer 报告，producer real GO 先送达 BQExperiment，后续 synthetic-fixture HOLD 再到；smoke 后 full 在已授权窗口各执行一次成功。真实结果/receipt 保留，未重跑、覆盖或删除。真实执行早于修复后的 synthetic legacy-fact fixture，因此后修 fixture 仅作为受控证据，不能追溯声称真实执行使用过 coherent legacy synthetic facts。执行时的 `execution_code_pins.json` SHA-256 为 `3235a9f8fab246b9e040e173b32780c6d83fc757b540bfded59833d01cc4bcd3`；之后仅 fixture/test 与 active code-pins 更新，core `b747c8f3cf400aded509113a1d1efec90d56f6f6bb21c3f484aecc134b8f724a`、runner `04d949481b03beff2a7bc2adc3b424e3ca264b07a5ea56eed09ae1a53a85fe8f`、result schema `66485a7c8b548e02acfd125966542145bf636b4f0dd7e12d8b20698b9c4ecafa` 及冻结科学输入均未变。Producer 的真实 smoke/full artifacts 与 receipts 实际 SHA、执行 pins 与后续 controlled fixture 的时序见 `numerical_run_receipt.json`。

## Gate2 独立真实 QR reconciliation（PASS；不含科学结论）

- 独立预检重新核对 CARD `3e9f7d075d25d45ef50ddead6eef1f0d897ac2c325edd2318c7c20af31cb1136`、protocol `6eaf0f19b9c99af301f329d967100bdc8782d1497cfcab357bfb130bb85c69c1`、input plan `54dd07426b86a31b7cbaf826bfff8ee2f9c8159373a14bb4657ab588983e85e1`；plan 声明的 14 个 frozen inputs 实际 SHA-256 全部匹配。未读取原始 `.npy`、YFP/CFP、pixels 或 calcium label 数值。
- 审计只读既有 producer smoke/full JSON 与 frozen history/source-plan metadata；未重新运行 producer、未重拟合 B0/B1/BH、未改真实结果/receipts/科学文件/旧 experiments。独立 reference `bq_reference.py` / reconciler `bq_reconcile.py` / tests 的 SHA 分别见 `numerical_run_receipt.json`。Audit 自有 create-only 报告：`audit/smoke_reconciliation.json`（SHA `3ffb5cce4556435893ae82ec538105ac78e124d5c2276f8a893568a87d9834d7`）、`audit/full_reconciliation.json`（SHA `3cd5953728d028687bbe5efcb0f708e22acd5c3649b5c5cb7c52022f95934cdb`）；两阶段 exit 0、`PASS`、0 mismatch。
- 实际命令、环境、退出码、`/usr/bin/time -p` 输出、报告与输入/代码 SHA 都收录于 receipt。实际包装命令设定了五个约定线程/bytecode 环境变量，并额外设 `NUMEXPR_NUM_THREADS=1`；不将其误报为严格的五变量命令。smoke `real 0.59s`、full `real 0.67s`；没有报告或推断 scalar max-delta。
- Producer row counts 两阶段均为 block/episode/fold/record/unit/stratum `860/260/76/80/76/8`。full：76 个 BQ fold 全为 rank 4、p=4、`fits_estimable`；列名固定为 `onehot_s_C=-1`, `onehot_s_C=+1`, `psi_C`, `psi_C_squared`。旧 scored 与新 common ID set 完全相同（62），BQ/finite-prediction 导致的旧域排除为 0；unit 62 scored、14 unsupported target，episode 207 scored、53 unsupported，record 64 scored、16 unsupported。
- smoke：old full scored domain 62；仅 17 个 requested old-scored IDs 与 new common IDs 相同，未请求的 45 个 old-scored IDs 是 `not_requested_smoke` scope exclusions，不是 BQ rank exclusions；24 个 requested folds 均 rank 4、p=4，另 52 folds 为 `not_requested_smoke`、没有 BQ rank。units 17 scored、7 unsupported target、52 not requested；episodes 63 scored、25 unsupported target、172 not requested；records 19 scored、9 unsupported target、52 not requested。
- 分层 full/smoke 的 8 个 coverage、两个 primary 的 mean/median/range/strict sign-count、三个 secondary means 与每模型 mean loss 均逐行收录在 receipt；unit losses/contrasts 保留于 producer JSON。source ranges 有 76/76；whole-target data 完整的 target ranges 为 62/76，另 14 为 null（不作 fit gate）。独立重算的 `psi_C` / `psi_C_squared` / `psi_F` extrapolation flags 与 producer flags 在所有 76 folds 精确一致：full/全数据分别为 true/false `14/48`, `16/46`, `12/50`；smoke requested-and-target-complete 的 17 folds 分别 `7/10`, `5/12`, `2/15`。flags 是范围诊断，不是机制结论。
- source donor/record/anchor Fraction 权重、whole-physical-animal exclusion、BQ stored-binary64 `psi_C²`、SVD rank/tau gate 与独立 QR/public unscaled-beta prediction 核对均无 mismatch；继承 B0/B1/BH fits/predictions/losses/snapshot lineage 保持严格原值比较。BQ 新数值按 abs/rel `1e-10` 对照；producer helper discrepancy rows 为 0。完整精确 ID sets、排除明细、per-fold rank/ranges/flags、8 个 stratum rows、执行 receipt/hash、检验计数见 create-only `audit/numerical_run_receipt.json`（SHA `4d0043654788fe2b4c10576edefa85e08f3b2264b1b90e0d0804a745e91bbe39`）。
- 此处仅确认指定数值合同下的有限样本实现与冻结输入对照一致；不作模型优劣、等效/非劣、总体 winner、机制、memory/Markov、因果 control 或任意 current-only 非线性主张。


