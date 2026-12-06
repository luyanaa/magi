# Gate1 独立合同审阅

**结论：ACTION REQUIRED；两项合同澄清完成前，不建议父会话冻结 Gate1 并授权 Gate2。**

## 审阅边界与核实

只审阅本轮 CARD、`protocol.json`、`input_plan.json` 与旧冻结 snapshot 的元数据/代码；未运行 BH、未取新 BH outcome、未读本轮结果文件、未读取原始 `.npy`/movie/pixel/label 值，未改旧 study 或 `.slim`。

本轮三个合同文件的实测 SHA-256 与 producer 提供值一致：

- `CARD.zh-CN.md`: `7f95b1b80b6c5cae9cb2fdea92f839250aa1648f474c8d6158227bc3b5d58155`
- `input_plan.json`: `62dae92c154856e0ebcc3dd907e44c539dd95ee3e81427a68f1ff581c8c9ec67`
- `protocol.json`: `9bd7de2c26baf0a895881340dcc58fcb30dcbb4a08ab04c9cbe032f08024d8b9`

指定旧 artifact 的实测 SHA-256 与合同 pin 一致；另取旧 `audit/claim_review_receipt.json` 实测值 `739102e54278c5cccad2cda4a121b3bb2457232cd8d2d68b2b79f5e139f8222d`。旧 `NEXT_CARD.zh-CN.md` 已完整读取。

旧冻结 `results.json` 的结构具备本研究所需复用路径：block rows 有精确 U/s²、sign、stored ψ、状态与 frame 血缘；episode rows 有 canonical metadata、block refs、target weights 与旧四模型结果；fold rows 有旧四模型 fits、类别支持、donor/source membership 和 exact source weights；record/unit/stratum skeleton 可继承。旧 source plan 明确固定 20 records、17 animals、19 animal×AN、65 anchors、860 block / 260 episode / 80 record / 76 unit / 8 strata，并给出 channel-first float32、6000-frame 布局和原路径模板。旧 snapshot 元数据核实为 62/76 complete units、14 unsupported units、76/76 estimable folds、304/304 旧模型满秩。

旧完整 audit receipt 报告 860 block、260 episode、80 record、76 fold/unit、8 stratum 的独立数值比对 `mismatch_count=0`（绝/相对容差均 1e-10）。我同时核对了其 full `--go` 路径：独立 adapter 从原配置 float32 数组只读映射，独立 exact-Fraction block math 检查有限值并重建 feature，comparison 对 bounds、精确 U/s²、sign 与 ψ 等逐行核对。receipt 中 `metadata_only` 的“未读值”声明只描述 metadata preflight 子阶段；完整数值 audit 的 `run_independent_reference(..., reviewed_go=True)` 是另一明确分支。新合同正确把本研究限定为“条件于已核验 snapshot”，未声称本轮重读/重验原始信号。

模型列、K 的 source-only 数值顺序、唯一新增 BH、B0/B1/B2/B3 的继承边界、四个 paired contrasts、whole-animal holdout、完整 donor repeat/anchor 支持、共同 mask、目标 ranges 的 complete-data gate、null pattern、描述性 DiD/secondary BH−B0、权重、float64 rank/τ 合同、finite-OLS claim ceiling 和禁止推断均与旧卡及给定新合同一致。`record23/24 ASER` 的 snapshot 元数据也相符：23 的两个 ASER anchors 有支持，24 的 ASER 缺 literal label，whole animal=23 / AN0 / ASER unit 不可计分，旧 `target_ranges` 为 null；新合同没有复活 partial-unit range。新文件目录当前只有合同文件，没有任何 Gate1 BH 结果产物。

## 需要解决的两项

1. **空域计数/null 语义自相矛盾。** CARD §Common domain 写“所有空域统计（…counts…）为 null”，CARD §估计量又要求报告 expected/complete/undefined counts 和 `n/expected`。Protocol `evaluation_and_diagnostics.denominators` 要报告这些计数，`empty_rule` 却规定空域的所有 counts 为 null。请在 Gate1 合同中统一：建议 `expected`、`complete/undefined` 与 `n/expected` 始终作为已定义的域/分母元数据（空域可为 `n=0/expected`），而 mean/median/range/contrast/DiD/baseline/pattern 等估计量在无域时为 null；或者明确另一种能同时满足所需 `n/expected` 的编码。不得把空域估计量编码成 0，也不得让 count/null 语义由实现自行决定。

2. **Gate2 缺少明确的 synthetic end-to-end 验收条款。** CARD Gate2 与 protocol `execution_gates.gate2` 写了实现、真实 smoke/full、独立核算，但没有规定 synthetic coverage。用户合同要求永久测试通过真实 snapshot loader→episode feature assembly→score consumer 路径，专门防止旧 KeyError（从 feature-only dict 取 `record_id`）；不能用额外手造 metadata 掩盖路径 bug。请把它列为 Gate2 明确验收项，并约束测试模块 basename 为唯一 `test_history_ablation_*.py`；测试须覆盖真实 consumer 行为，而非 wiring/forward/mock-echo/source-text/仅字典 shape 测试。

## Gate2 审计计划约束（非当前运行许可）

后续独立核对将从冻结 snapshot + source plan / block support 自行重建 membership、expected repeats/anchors、exact weights 与 feature 对齐；不把新 producer 或旧 scorer 当 expected oracle。旧 B0–B3 scores 只作为已核验既有观测逐值继承。BH expected 将由独立 QR 实现核对，不导入旧 `state_core` fit helper；producer 则按 pin 使用其 generic `fit_weighted_ols` / `predict_and_leverage`，不改旧 `MODEL_NAMES`。这些工作都需父会话另发 Gate2 GO 后进行。

## 定向复核补充（contract amendment）

新合同 SHA-256 已实测匹配 producer 更新值：CARD `b349953b06d7f94f301887eede11251926b6606feff78d0c46a40758bf04c41f`、input plan `20b2d6531601b237f64bd8a4628eb74e536972f8911031f166f96483fadaf3fb`、protocol `16ef0850e1dbf9734c593e776d6f4d1e15efa781190c473506a38523b8f66fa3`。

1. 空域语义已解决：结构性分母/count（含 `n/expected`）保持定义整数，估计性 summary/contrast/pattern 为空域时 `null`；CARD、protocol、input plan 三处一致。
2. Gate2 条款已要求唯一 end-to-end test、真实 loader→canonical metadata→block refs→BH scorer 路径并回归旧 `record_id` KeyError，且禁止 mock/monkeypatch/绕过 loader 的手工 fixture；但仍未满足原定 **synthetic** end-to-end 要求：protocol 同时要求该测试读取 pinned 真实 `results.json` / `source_plan.json`、用真实 source rows 和 target units 打分，并明说 synthetic arrays 只可做局部 equation check、不可作 end-to-end evidence。该测试是有用的真实 snapshot integration check，不是 synthetic end-to-end test。请在 Gate2 contract 中明确 synthetic 路径：让有效的序列化 synthetic snapshot 经过真实 production loader、canonical episode metadata 与 `block_refs`，再走实际 feature/label、BH fit/predict/score；不得用 mock loader/scorer、绕过 loader 的手工 consumer fixture，或额外补 metadata 掩盖 `record_id`/anchor 血缘 bug。真实 smoke/full 仍单独承担冻结 snapshot 的实际运行核查。

因此第一项 finding 已关闭，第二项仅部分落实；Gate1 review 仍有一个具体 synthetic-test contract discrepancy，父会话决定是否在 hash freeze/GO 前补齐。未拟合 BH、未读本轮结果或原始信号；无 Gate2 GO。
