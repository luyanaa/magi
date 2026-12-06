# 三周期仿射不变方向预测

## 当前状态

Frozen producer 已完成一次 partial smoke 和一次 full fixed-cohort run。`results.json` 对应本方案的回顾性、同队列 animal-held-out 方向预测；不是盲法预注册、外部复现或完整神经动力学模型。综合独立审计收据 [`audit/independent_audit_receipt.json`](audit/independent_audit_receipt.json) 状态为 `INDEPENDENT_SMOKE_AND_FULL_AUDITS_PASSED`，SHA-256 `3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da`。

## 关键文件

- [`protocol.json`](protocol.json)、[`result_schema.json`](result_schema.json)、[`RUN_CARD.zh-CN.md`](RUN_CARD.zh-CN.md)：冻结协议、输出 schema 与中文执行卡。
- 原始设计卡：[`../toyoshima_dynamics_identifiability/NEXT_CARD.zh-CN.md`](../toyoshima_dynamics_identifiability/NEXT_CARD.zh-CN.md)，SHA-256 `8a7e99eb2eb74d6193bb040226f3b7510648f45e8f9f74c72241361f7ec669ea`，未修改。
- [`source_identity_receipt.pre_review.json`](source_identity_receipt.pre_review.json)：原始预复核收据的字节不变存档，SHA-256 `22bc2b786097f6cd8de85310eef424bbe300d5dbd96b35efbd1e9071dfab8ef7`。
- [`source_identity_receipt.json`](source_identity_receipt.json)：最终代码/测试快照下由 metadata-only freeze 生成的 canonical 收据，SHA-256 `ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0`；source manifest SHA `14bfe6f349371bb053ccdba08b4e44f6d81854b8263ad4f52383ac5c24c25ff3`，window plan SHA `2232e8e800e803ef85acc36a7cba4d0720ec785320922af5664f1018a2cfb0a7`。
- [`PRE_EXTRACTION_REVIEW.zh-CN.md`](PRE_EXTRACTION_REVIEW.zh-CN.md)：来源收据与实现修订沿革。
- [`smoke_results.json`](smoke_results.json)：partial smoke 的一次性结果；[`results.json`](results.json)：full fixed-cohort 的一次性结果。
- [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)：16 strata 分层结果、support masks 与解释边界。
- [`audit/pre_extraction_receipt.json`](audit/pre_extraction_receipt.json)：独立预提取 review receipt（`GO_READY_PRE_EXTRACTION_ONLY`，本身不是 GO）。
- [`audit/independent_smoke_audit.json`](audit/independent_smoke_audit.json)：`INDEPENDENT_SMOKE_AUDIT_PASSED`，SHA-256 `f1c757a32729721a1efa76e7e6eef8e3160ab5850894411fb5a84c3f306ef494`。
- [`audit/independent_full_audit.json`](audit/independent_full_audit.json)：`INDEPENDENT_FULL_AUDIT_PASSED`，SHA-256 `39c4c3082da497801efa6ffaa3666ca317afd45af673cc93002aa5d1b6e9b746`；其 source identity receipt hash matches the canonical receipt and `no_raw_Y_values_written` is true.
- [`audit/independent_audit_receipt.json`](audit/independent_audit_receipt.json)：综合 smoke/full 独立审计收据，`INDEPENDENT_SMOKE_AND_FULL_AUDITS_PASSED`，SHA-256 `3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da`；`no_raw_Y_values_written=true`。

## 实际执行命令

以下为实际执行的 repository-root 命令；thread caps 与不写 bytecode 环境均按预案设置。freeze 只哈希已处理源文件、literal IDs 与 NPY headers/metadata geometry，未读取神经样本值；smoke/full 则是带明确 GO 的已完成一次性 scored runs。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -c 'import sys; sys.dont_write_bytecode=True; import unittest; loader=unittest.TestLoader(); suite=loader.discover("experiments/toyoshima_invariant_direction", pattern="test_experiment.py"); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())'
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/run_experiment.py --phase freeze
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/run_experiment.py --phase full --go
```

独立重建器的实际命令记录在综合收据中；注意这是 auditor 命令，与上方 frozen producer CLI 的授权 flag 不同：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/audit/independent_audit.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/audit/independent_audit.py --phase full --full-go
```

冻结 producer 的实际 full 命令是 `run_experiment.py --phase full --go`；该 CLI 仅提供 `--go`。`--full-go` 是独立 auditor 脚本的 full-phase flag，不是 producer flag。

Test command: **9 passed**. Metadata freeze output: 20 records, 40 geometry rows, `neural_sample_values_read=false`. Each phase refuses to overwrite an existing output; do not rerun these commands against the existing receipt/results files. The original receipt archive is not an alternate producer selector or compatibility path.

| Phase | Scope/result | Saved output |
|---|---|---|
| `freeze` | metadata-only, 20 record identities and 40 geometry rows | `source_identity_receipt.json` |
| `smoke` | targets 1, 15, 17, 23; all their AN units/repeats; full 20-record donor pool; `SMOKE_COMPLETED` | `smoke_results.json` (SHA-256 `80011b8a8d3062e9ad47f3b6f2545dd258585a4604770b1f6bfb850788001bc1`) |
| `full` | all 17 animals / 19 animal×AN targets in the fixed cohort; `FULL_COMPLETED` | `results.json` (SHA-256 `2fd81769f372efa6ed601f430103c5f2f00a1b71309d3bf92cdb732bb17ae220`) |

Full output 有 40 geometry rows、160 feature rows（130 `ok`、30 `missing_label`）、152 computed source folds、160 target record-score rows（130 个 supported/非空 U-sign feature case、30 个 missing-label null-status rows）、152 animal-stratum rows（124 scored、28 unsupported expected repeats）和 16 个独立 summaries。不要把 160 个含缺失状态的对照行称为 160 次实际非空 U 计算。固定分母为 AN0 `n=11`、AN1 `n=8`。partial smoke 不作为按分数提前停止或改变协议的依据。

## Interpretation boundaries

Scores describe only the frozen three-cycle sign predictor. Do not compare its Brier values to the prior history's mean-MSE or claim that old-history gains were replicated. No pooled score, p-value, confidence interval, winner selection, extra model/features, triple-count analysis, or transition fit was performed. Unknown preprocessing/filter QC and prior float32 quantization remain limitations. The separate possible time-homogeneity/closure question (`K8` versus `K4²` under an explicitly homogeneous Markov observable-state assumption) was not tested; no claim of sign-state sufficiency or full-dynamics identification is made.
