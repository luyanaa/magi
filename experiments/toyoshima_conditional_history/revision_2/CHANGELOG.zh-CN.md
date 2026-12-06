# revision_2 变更记录

## 实现修复与冻结

- 在已知 target `(S0,S1)` 的空 source 路径中先识别 `no_source`，再访问 computed-only history table；输出仍为 `undefined_source_prior` 与 null probabilities/scores，不引入 fallback、平滑或错误抑制。
- 修复结果 schema 的 `recordRow.forecasts` 闭合，使原有 definitions 回到根 `#/$defs`；109 个本地 `$ref` 全部可解析，既有 record/unit/stratum 字段及结果 schema 版本不变。未运行标准 JSON Schema validator（`.venv` 无 `jsonschema`，未安装依赖）。
- 旧目录为历史冻结快照，旧 producer/schema/tests/receipt/results/audit 未改动。revision_2 的 code-bound receipt [`input_receipt.json`](input_receipt.json) SHA-256：`bee7c99eece8599fe93ce942d443dda40767263642a67ecadad3d09539ef035d`。

## 验证与执行

- 主合成套件：11 tests 通过；独立审计提供的空来源边界测试：1 test 通过。Throwaway `source_fold_output(empty) → make_record_row(valid past) → summarize_unit` 实跑回执见 [`empty_source_smoke_receipt.json`](empty_source_smoke_receipt.json)，仅为 synthetic。
- Smoke：`SMOKE_COMPLETED`，目标动物 `1,15,17,23`，80 record slots / 76 unit slots / 8 strata；结果 SHA-256 `6e07a88664a501e10b074d69a06c91054762166841ac08c094121d1bcc7b985d`；独立审计 `INDEPENDENT_AUDIT_PASSED`。
- Full：`FULL_COMPLETED`，全部固定目标 units，80/76/8 输出槽；结果 SHA-256 `9c4f3fd565f193ead406169ae9efbb2dedbb06db3587f1ca63ae414ce4814835`；独立审计 `INDEPENDENT_AUDIT_PASSED`。
- Full 独立 reviewer 以 integer-LCM 从 pinned cached triples 重建 76 个 source J folds、核对 684 pair rows；smoke 核对 24 个 requested folds、216 pair rows。`source_folds`, `record_rows`, `unit_rows`, `stratum_summaries` 四个科学 payload 与旧结果逐字段完全一致；current/prior 直接 parity 计数亦 exact match。详见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md) 与 `audit/*_independent_receipt.json`。
- Receipt、smoke/full 结果和独立审计回执均 create-only。实际命令、完整输出与审计 receipt hashes 见 [`README.md`](README.md) / [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)；不覆盖或删除既有工件。