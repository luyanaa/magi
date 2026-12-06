# Toyoshima 条件历史探针：revision 2

## 状态

`revision_2` 是旧冻结分析的独立实现修复，不是新科学实验。它修复已知过去状态的空 source 分支顺序，并修正 `recordRow.forecasts` schema 闭合/definitions 根层级；科学协议、输入、评分与结果字段不变。根目录 producer、协议/schema、测试、receipt、结果与 audit 是历史冻结快照，除根 README 新增入口外保持原样。`CARD.zh-CN.md` 是冻结前的计划/状态快照；实际执行状态以本 README 和 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md) 为准。

## 产物

- [`CARD.zh-CN.md`](CARD.zh-CN.md)、[`protocol.json`](protocol.json)、[`result_schema.json`](result_schema.json)：修订设计、路径绑定与结果契约。
- [`run_experiment.py`](run_experiment.py) 与 [`test_conditional_history_revision_2.py`](test_conditional_history_revision_2.py)：冻结 producer 与11个合成测试。
- [`input_receipt.json`](input_receipt.json)：metadata freeze 已授权并完成；SHA-256 `bee7c99eece8599fe93ce942d443dda40767263642a67ecadad3d09539ef035d`。
- [`smoke_results.json`](smoke_results.json) / [`results.json`](results.json)：实际 smoke/full 产物；详见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。
- [`empty_source_smoke_receipt.json`](empty_source_smoke_receipt.json)：清楚标注的 synthetic API smoke；throwaway runner 已删除。
- [`audit/`](audit/)：独立 smoke/full receipts、LCM source-J rebuild 与逐字段 parity 检查。
- [`CHANGELOG.zh-CN.md`](CHANGELOG.zh-CN.md)：本修订变更摘要。

## 验证摘要

- Producer synthetic tests：11 tests 通过；auditor 独立边界测试：1 test 通过。
- revision schema 的109个本地 JSON Pointer `$ref` 全可解析；对照旧 schema 有27个未解析引用。`.venv` 无 `jsonschema`，未安装依赖，故没有声称通过标准 JSON Schema validation。
- 空源 API 实跑覆盖 `source_fold_output(empty) → make_record_row(valid past) → summarize_unit`：三个预测器维持 `undefined_source_prior`/null 概率与损失，unit 仍 `supported`；证据为 synthetic 回执，不是正式结果。
- Smoke：`SMOKE_COMPLETED`，目标动物 `1,15,17,23`，80/76/8固定槽，结果 SHA-256 `6e07a88664a501e10b074d69a06c91054762166841ac08c094121d1bcc7b985d`；独立 receipt 为 `INDEPENDENT_AUDIT_PASSED`。
- Full：`FULL_COMPLETED`，全部固定目标 units，80/76/8固定槽，结果 SHA-256 `9c4f3fd565f193ead406169ae9efbb2dedbb06db3587f1ca63ae414ce4814835`；独立 receipt 为 `INDEPENDENT_AUDIT_PASSED`。
- Integer-LCM audit 重建 smoke 的24个 requested folds/216 pair rows 与 full 的76 folds/684 pair rows。四个 scientific payload（source folds、records、units、stratum summaries）与旧冻结结果逐字段完全相同；current/future-prior 的65 record probability、65 record Brier、62 unit loss 各自 exact parity。Receipt hashes、canonical payload hashes 与审计范围见结果报告。

## 实际运行命令与不可覆盖规则

下列为本次实际命令；环境固定 `.venv/bin/python`、禁止 bytecode、所有计算线程为1：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/revision_2/run_experiment.py --freeze-input-receipt --reviewed --director-metadata-freeze
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/revision_2/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/revision_2/run_experiment.py --phase full --go
```

Receipt、smoke/full results 与独立审计 receipts 均 create-only；不要覆盖或删除既有工件来重跑。实际结果与审计 SHA、exact parity 和 source-J 复核证据见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。

## 后续研究导航

本轮独立的来源动物敏感性研究见 [README](../../toyoshima_source_sensitivity/README.md) 与 [全量结果及假说更新](../../toyoshima_source_sensitivity/RESULTS.zh-CN.md)；此入口不修改 revision_2 冻结结果或审计。
