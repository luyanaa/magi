# 更新记录

## revision_2（2026-10-30）

- 新建独立版本化实现目录；唯一活动 E5 CLI 改为 `revision_2/e5_experiment.py`，v1 driver/helper/freeze/失败运行保留为不可变 ancestry，不作为 shim。
- 修复唯一冻结 alias 映射缺失：使用 `targets[].aliases` 将逻辑 early/ell5 映射至既有 early/onset_bridge 物理 cell；每记录仍 11 cells，不增加评分单元或重复拟合。
- revision_2 明确使用原 `experiments` 项目根读取设计与数据；v1 freeze、failed-smoke run-state、v1 source/helper 和 reviewer-owned audit plan 均只读且由新 freeze 哈希绑定。
- 不修改 protocol、independent audit plan、数值比较、cohort/selection、source β、normalization、windows、tau、metrics 或科学解释上限。
- revision_2 preflight、4-record smoke（含 partial rollup 和 serialized no-refit roundtrip）、primary20 full run 与 no-refit replay 均实际执行；原 full run 当时完成 20/220，但其 loose records 后来变得不完整。按用户授权以相同冻结实现另行执行 full verification repeat + replay，结果 20/220、无数值差异，并为其创建 portable archive/index；详见 `RESULTS.zh-CN.md` 与 `RUN_REPRODUCE.zh-CN.md`。
- v1 的 `KeyError ('early', 'ell5')` 失败 smoke 保持未改，并如实计入 revised freeze 的先前 RAM 计算/暴露说明。
- `RESULTS.zh-CN.md` 补充 channel×cell×arm fit/score 与 channel×calibration-block×arm status 覆盖，以及 stationary-colored-residual 的条件性数学说明；后者不是拟合、模拟或 E5 数据结果。
- `RESULTS.zh-CN.md` 增加 frozen E5 执行卡、按 ID 的五项冻结假设结果状态、E6 未执行的决策卡及 indeterminate/模型特异失败解释，并区分旧 G2 mask coverage 与新 joint-mask animal-record support；README/reproduction 文档说明 archive 含既有 processed-ratio snapshots，而非 raw imaging/新 causal data。
- Original `040730` 的 manifest/rollup 留作历史 evidence，当前缺失的旧 record bytes 未恢复。新 `055838` verification run 的 43-member archive 有逐成员 SHA index；40/40 新 record digests 匹配旧 manifest 预期值，primary sensory numeric rollup 2,718 字段完全一致。该 repeat 不是独立生物重复或 blinded analysis。
- E6/E7 未执行。独立数值审计为 `PASS_NUMERICAL_AUDIT`（6,286,748 checks、0 failures；`scientific_acceptance=false`），receipt `../independent/audit_receipt.json` SHA-256 `209fa95ebc03d8f1e724bd92d04306943b525b7d11889c91df9471d951a2c13d`；仅表示数值复核，不是科学接受或 human approval。reviewer 报告与实际 CLI：`../independent/INDEPENDENT.zh-CN.md`、`RUN_REPRODUCE.zh-CN.md`。