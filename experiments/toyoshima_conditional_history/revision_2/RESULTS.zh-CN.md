# revision_2 执行与独立审计记录

## 状态与范围

- Producer 状态：`FULL_COMPLETED`；完整输出 [`results.json`](results.json)，SHA-256 `9c4f3fd565f193ead406169ae9efbb2dedbb06db3587f1ca63ae414ce4814835`。包含 80 条固定 record rows、76 个 unit rows、8 个 AN×literal-neuron summaries；覆盖全部固定 target units。
- Smoke 状态：`SMOKE_COMPLETED`；目标动物为 `1, 15, 17, 23`，80/76/8 固定输出槽；[`smoke_results.json`](smoke_results.json) SHA-256 `6e07a88664a501e10b074d69a06c91054762166841ac08c094121d1bcc7b985d`。独立重建核对 24 个 requested folds 与 216 个 pair rows。
- 两个结果文件均通过独立审计：[`audit/smoke_independent_receipt.json`](audit/smoke_independent_receipt.json) SHA-256 `8a3708aa88803ee97221ae5c125bca3608692e7295219e2eab6d3e1a1f693867`；[`audit/full_independent_receipt.json`](audit/full_independent_receipt.json) SHA-256 `73ac8b2f8f099a570e55463d45cd86d5e33b57d897a00b23449eef4243392eb9`；两者状态均为 `INDEPENDENT_AUDIT_PASSED`。
- 这是旧冻结科学协议的实现修复，不是新科学实验。科学问题、缓存输入、概率/评分/支持规则及结果字段均未变；这里记录的是运行与完整性证据，不复述或扩写新的科学结论。旧根目录源码、协议/schema、测试、receipt、smoke/full results 与 audit 均未改写。
- [`CARD.zh-CN.md`](CARD.zh-CN.md) 是冻结前的计划/状态快照，不代表实际完成状态；实际执行状态以本页和 [`README.md`](README.md) 为准。

## 冻结身份与输入

- Code-bound receipt：[`input_receipt.json`](input_receipt.json)，SHA-256 `bee7c99eece8599fe93ce942d443dda40767263642a67ecadad3d09539ef035d`；协议 SHA-256 `09a06197a79acaab7acfaf34b3c6d9ac3e6549dd0994ed321666ab90c223b60c`。
- Receipt 绑定 producer `4939150546ac95ee4c9a8a5e14e785a2ead21c8dbb224a487ad36070dacd6793`、schema `697b72854b470cb1dc3dc60e9e777a800e2289f6f70586b182bfac77e087ca00`、card `3860da58597fbb7e5ed81546f8bfae0f086b9fef696cc5fc94bded206aee94ef`、最终主测试 `886b852e49fa49bfa230e6d4cd809f2cef4f31c10635873345f35851dc93c6b7`。
- 唯一分析来源仍为已存在的缓存一致性结果；receipt 中五个输入路径与 SHA 固定不变。未读取 rawY、`.npy`、电影或新特征；未新增模型、筛选或统计。

## 空来源修复实跑与测试

- 11 个 producer synthetic tests 通过；auditor 的独立边界测试 [`audit/test_empty_source_revision_2.py`](audit/test_empty_source_revision_2.py) 1 test 通过，源码哈希固定于独立 full receipt。
- Throwaway API smoke 已实跑 `source_fold_output(empty) → make_record_row(valid past) → summarize_unit`，随后删除脚本；其合成限定证据在 [`empty_source_smoke_receipt.json`](empty_source_smoke_receipt.json)，SHA-256 `c8f2ece496e320d59ee2fa7d53baf178a9697ef07c4c894afa645680a34be384`。`S0=0,S1=1,S2=-1` 时 source 为 `no_source`；history/current/future-prior 均为 `undefined_source_prior` / `forecast_undefined`，概率、Brier、TV 与 unit score 为 null；unit 仍为 `supported`，missing-target-repeat 计数为 0。此回执只记录 synthetic，不是 production result。

## 独立核验与兼容性

- 独立 reviewer 从 pinned cached triples 以 integer-LCM 重建缓存 `J`；full 核对 76/76 个来源折、684 个 pair rows，smoke 核对 24 个 requested folds、216 个 pair rows。两阶段独立审计均为 `INDEPENDENT_AUDIT_PASSED`。
- 独立审计复用了 pinned 共享旧 exact-math library，SHA-256 `0f9339c40da48280ab44086cf71cd863f4656f9ca72422afe1ef834d7c898b4c`；auditor 的17项 fixture checks 也是 pinned fixture dependency，本轮未重跑。
- 四个科学 payload 均逐字段 exact match。新旧 canonical JSON SHA-256 相同：`source_folds`（76）`a07d78cd631cf8c3f7ffaca119c4a850693ba6e1fc67119598cb5ed4448a2f4b`；`record_rows`（80）`68bbb7c48b8b533892c7121485572e82f8bf38e47e078b832d95a52c5cd7dc93`；`unit_rows`（76）`374113ec6370036a8f82193a7f1388bb15b17a98e64cf137577deecd8c7b69da`；`stratum_summaries`（8）`b133d39d90d986f4db76021e7d9ea836e3ebfc3721426dd1d254da679b9ae4bf`。
- 新旧 current/future-prior direct parity 计数 exact match：每模型 65 条 record probability、65 条 record Brier、62 个完整 unit loss。审计报告除版本/执行 Python 与 revision-specific provenance path/hash 外无非科学字段差异。
- 修订 schema 的 109 个本地 JSON Pointer `$ref` 均可解析；旧 schema 有 27 个未解析引用。`.venv` 没有 `jsonschema`，未安装依赖；因此这不是标准 JSON Schema validator 校验，不能据此声称已通过标准 schema validation。

## 实际命令与 create-only 规则

以下均为本次实际执行命令，固定 `.venv/bin/python`、单线程并禁止 bytecode 写入：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/revision_2/run_experiment.py --freeze-input-receipt --reviewed --director-metadata-freeze
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/revision_2/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/revision_2/run_experiment.py --phase full --go
```

Receipt、smoke/full JSON 与审计回执均为 create-only；不可为重跑而覆盖或删除。独立审计实际命令及 runtime pins 固定在各自 receipt 中。