# 三周期方向时间一致性实验

## 当前状态

Producer 已按冻结方案完成 partial smoke 与 full fixed-cohort run；[`RESULTS.zh-CN.md`](RESULTS.zh-CN.md) 报告分层结果。Full producer 为 `FULL_COMPLETED`，[`results.json`](results.json) SHA-256 `49a682cf6da42e1fef5b237f0ec64194d6064e6c85bb00037cb067929fc5072d`。独立 full audit [`audit/independent_full_audit.json`](audit/independent_full_audit.json) 为 `INDEPENDENT_FULL_AUDIT_PASSED`，SHA-256 `8689079e0ad47ecc6e1a3c93f5cca4eac1ce19317c7ba0eeebea16d58476431f`；收据 [`audit/independent_full_receipt.json`](audit/independent_full_receipt.json) SHA-256 `4e1c4e75f65d060924f67787be2cb53a04d584bb7202a7ab519ed60943ee83e5`。Smoke producer `SMOKE_COMPLETED`，[`smoke_results.json`](smoke_results.json) SHA-256 `e1289c2257c8fff0511a7d04e883c86e757e1463278ac791872855344add1321`；独立 smoke audit 为 `INDEPENDENT_SMOKE_AUDIT_PASSED`，audit JSON SHA-256 `d86f16fdc68ba4ba56dd2b034f000117608084a2e67f66c0511e85c2414b62af`，收据 SHA-256 `483d090a27b0b3360ad1168595ad49764386e519b28008d01405e9d4183baff2`。

这是一项回顾性、同队列、animal-held-out 描述/预测比较，不是盲法预注册、外部复现或因果检验。完整 supported 状态为 65/80 triples、62/76 target units；8 个 AN×neuron strata 分别报告，彼此并非统计独立（动物及记录来源重叠）。没有任何 raw Y/NPY/image/movie 或新采集值读取；沿用原已审计方向 `feature_rows` 与既有 processed-Y provenance。本实验没有 fresh Y hash validation，也不识别 control-F 或完整神经动力学。

## 关键文件与来源绑定

- [`CARD.zh-CN.md`](CARD.zh-CN.md)、[`protocol.json`](protocol.json)、[`result_schema.json`](result_schema.json)：冻结科学定义、receipt/GO gate、输出 schema。
- [`run_experiment.py`](run_experiment.py)、[`test_experiment.py`](test_experiment.py)：stdlib exact-Fraction producer 与 synthetic edge tests。
- [`input_receipt.json`](input_receipt.json)：最终 code-bound、metadata-only freeze receipt，状态 `FINAL_CODE_BOUND_INPUTS_FROZEN`，SHA-256 `2dc685df3a8de56935821ebc71cceabf0ad046516313406c8ad169a562002876`。它绑定 protocol、producer、schema、card、tests 与五项输入 digest；不是读取源样本值的收据。
- 输入 cached direction result [`../toyoshima_invariant_direction/results.json`](../toyoshima_invariant_direction/results.json)，SHA-256 `2fd81769f372efa6ed601f430103c5f2f00a1b71309d3bf92cdb732bb17ae220`；旧 paired schema `45af35cce25aa4acac01134e2b37fc53ae964e13d5b5628abeb517fd0e748142`；继承 source identity receipt `ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0`；继承旧 independent audit receipt `3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da`；历史设计卡 `../toyoshima_dynamics_identifiability/NEXT_CARD.zh-CN.md` SHA-256 `8a7e99eb2eb74d6193bb040226f3b7510648f45e8f9f74c72241361f7ec669ea`。
- [`audit/smoke_go_ready_receipt.json`](audit/smoke_go_ready_receipt.json)：director smoke GO 前的 metadata-only readiness receipt；不构成 GO。Actual smoke/full 的独立复核分别存于 `audit/independent_smoke_audit.json` 与 `audit/independent_full_audit.json`；producer 与 audit receipts 分别记录 output digests 与授权命令。
- [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)：full 支持状态、source row-TV、paired Brier/target-TV、calibration anchors、endpoint ceiling 与有界假设更新。
- [`CHANGELOG.zh-CN.md`](CHANGELOG.zh-CN.md)：设计、授权执行与审计沿革。

## 实际执行命令

以下 repository-root 命令均实际执行，线程数和 bytecode 设置按协议限制。测试/解析只处理本地 synthetic cases 与代码/JSON；freeze 只哈希 pinned metadata。Scored producer 命令分别在明确 `--go` 后运行，且各 output refuses overwrite。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m unittest discover -s experiments/toyoshima_direction_consistency -p 'test_experiment.py' -v
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m unittest experiments.toyoshima_direction_consistency.audit.test_independent_audit -v
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -c 'import ast,json,pathlib; root=pathlib.Path("experiments/toyoshima_direction_consistency"); json_files=sorted(root.rglob("*.json")); py_files=sorted(root.rglob("*.py")); [json.loads(path.read_text()) for path in json_files]; [ast.parse(path.read_text(), filename=str(path)) for path in py_files]'
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_direction_consistency/run_experiment.py --phase freeze --reviewed
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_direction_consistency/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_direction_consistency/run_experiment.py --phase full --go
```

Producer synthetic suite: **11 passed**; independent-audit synthetic suite: **11 passed**. JSON parser accepted both `protocol.json` and `result_schema.json`; Python AST parser accepted all four Python files. Independent auditor commands recorded in receipts were `audit/independent_audit.py --phase smoke --go` and `audit/independent_audit.py --phase full --full-go`; the auditor implementation uses integer-LCM donor tuple weights independent of producer accumulation. These audits reproduce status/support, exact rationals and summaries, with float checks at absolute/relative `1e-10`.

## 已完成范围与解释

Smoke targets animals 1, 15, 17, 23 across all matching AN/repeats with the complete donor pool; all 80 triple rows/76 unit slots remain in the result with partial-scope labels. Full covers all 20 records, 17 animals, 19 animal×AN units, 80 rows, 76 units, and 8 separately analyzed strata. Independent audit reports 48/48 smoke and 152/152 full old-pair comparisons on identical donor AND target support, exact K12/gap1 and K02/gap5 parity, probabilities, record scores and unit losses; this is computational parity only. See the results report for the bounded interpretation. No p-values, CIs, global winner/pass, pooled scientific score, new features/models, causal/control-F claim, stationarity test, or fresh source-Y validation was performed.