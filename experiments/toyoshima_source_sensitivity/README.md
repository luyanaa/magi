# Toyoshima 来源动物敏感性

_冻结 cohort 上的来源动物删除敏感性枚举；本 README 记录已完成的实际执行与独立技术审计。_

---

本轮用冻结的 cached target triples 和 source contributions 构造每个目标 fold 的原始 $J$；对全局预声明的 17 个来源动物逐一独立删源，再在固定 `M0` 与支持交集 `M*` 上报告结果。科学边界与公式见 [CARD.zh-CN.md](CARD.zh-CN.md) 和 [protocol.json](protocol.json)；全八层结果与假说更新见 [RESULTS.zh-CN.md](RESULTS.zh-CN.md)。

## 状态

- Producer：`FULL_COMPLETED`，17 个 target animal、17 个来源情景；每情景保留 80 record、76 unit、8 个 AN×literal-neuron 固定槽。
- Independent full audit：`PASSED_TECHNICAL_AUDIT`，`differences=[]`；审计将来源 $J$、概率、评分/状态、M0/M*、endpoint、$[0m\rho$/tie、风险范围、TV、receipt/hash 与固定槽逐项核对。
- Full 输出是描述性有限 cohort 枚举，不是置信区间或总体估计；不产生全局 winner、统计检验或机制/因果结论。

## 产物、冻结身份与 SHA-256

| 产物 | 角色/状态 | SHA-256 |
| --- | --- | --- |
| [run_experiment.py](run_experiment.py) | producer | `16b0ca7a7413d3e5df34fca4ba6c3b40319430d81ce3a9eaf48b99071aeeee3e` |
| [protocol.json](protocol.json) | frozen protocol；旧 revision_2 audit 路径更正后 SHA | `0009f386238c7e6b5731b6a23fc69c4a4bf54c5c9baccb1281e76f0067f4be91` |
| [result_schema.json](result_schema.json) | result contract | `6a1fbeef0c5ff97097ae867a9a0dcd9a34d5272c2554160d7dc89e55d9afe5f5` |
| [CARD.zh-CN.md](CARD.zh-CN.md) | study boundary and analysis card | `ca47191184edadbc0fafedad021fa83aec32ddf8534dc79e82f20c60ae65c83c` |
| [test_source_sensitivity.py](test_source_sensitivity.py) | producer semantic tests | `51ec655f9373a7760779c631550f495930fb4b98a1fda206a0f59e912f1aa2eb` |
| [input_receipt.json](input_receipt.json) | create-only metadata freeze; 8 pinned inputs | `63ac173ae6da56712de51aa259bdf920dd330c9442fc14559207e629a90d8559` |
| [boundary_smoke.json](boundary_smoke.json) | in-memory synthetic API smoke | `e1619d01e830dad91ce050f8f628834d46708e155272dd31611c158e48d659bb` |
| [smoke_results.json](smoke_results.json) | actual smoke producer output | `b0a2c6fadbb5915f86a2aed9a54e805e0a99f4b6bc1d9dabf3bc0c1873b5d59d` |
| [audit/smoke_independent_receipt.json](audit/smoke_independent_receipt.json) | first smoke audit; failed only on tie-array ordering; preserved | `1f55afbf8474cbeb4c01b2e6de5cf533eab52a708ec720f76f3a9820d057e135` |
| [audit/smoke_independent_receipt_corrected.json](audit/smoke_independent_receipt_corrected.json) | corrected smoke audit; `PASSED_TECHNICAL_AUDIT`, zero differences | `a87b6eae1beaa878041e4d94996be9a269560ceeb60e2be867220bc16fe039f3` |
| [results.json](results.json) | actual full producer output | `affdd1cb0332d14327e9ff2336ff169f08d34164c5e7efb177a1fe4360ae04d9` |
| [audit/full_independent_receipt.json](audit/full_independent_receipt.json) | independent full audit; `PASSED_TECHNICAL_AUDIT`, zero differences | `5557aa443fcde6cb90a8c2026373ab8e2fb029a35ca9847bf3bf6274c03893e6` |
| [audit/audit_source_sensitivity.py](audit/audit_source_sensitivity.py) | independent audit adapter used for smoke/full | `ece7f80faa2f5e7df5aec9666b718e4c591723d384bf4630a1eec3469b16d2b5` |
| [audit/producer_bundle_pins_corrected.json](audit/producer_bundle_pins_corrected.json) | corrected independent bundle pins | `8cf6d001766802ed4c74909ea3eb703c5de5d5256a90d18b47eb43fb187d310a` |
| [audit/metadata_freeze_review_corrected.json](audit/metadata_freeze_review_corrected.json) | corrected metadata-freeze review | `61c1a324803de2db768c9c027fead54cd2f709a67ded96abf20b3f4800321d2d` |
| [audit/producer_bundle_pins.json](audit/producer_bundle_pins.json) | original pre-freeze pins; retained, not overwritten | `0fa142c7cdfda9de30e5b23f30139e2177adc514967be416d15adc2cc6c64b73` |
| [audit/metadata_freeze_review.json](audit/metadata_freeze_review.json) | blocked pre-freeze review; superseded by corrected review, retained | `d8dd7bf686971b715077e10f90692ecd6d06cc26b1fafb61b2cdd260860079b5` |

Receipt binds the producer, protocol, schema, card, test file, the eight actual input artifacts, and shared revision_2 pure-helper dependency. The corrected protocol path is `experiments/toyoshima_conditional_history/revision_2/audit/full_independent_receipt.json` (SHA-256 `73ac8b2f8f099a570e55463d45cd86d5e33b57d897a00b23449eef4243392eb9`). The initial spelling `full_independent_audit.json` did not exist; its first freeze CLI failed before creating a receipt. The protocol was corrected to the existing receipt filename, the pinned SHA remained the same, corrected pins/review were issued, and only then was the metadata receipt created. The earlier pre-freeze pins/review remain beside the corrected versions.

## 实际执行与验证

运行环境为 CPython `3.11.17`、`.venv/bin/python -B`、`PYTHONDONTWRITEBYTECODE=1`，并将 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS` 全部设为 `1`。

Producer semantic suite：13 tests 通过。独立 audit-core semantic suite：12 tests 通过；相应文件为 [audit/test_toyoshima_source_sensitivity_audit_core.py](audit/test_toyoshima_source_sensitivity_audit_core.py)。没有运行旧 revision_2 的 17-fixture suite，也没有运行项目全 suite。Producer tests 与 schema 的本地 JSON Pointer 检查覆盖所有本地引用；独立 full receipt 记录 58 个 local refs 全解析。**未声称通过标准 JSON Schema validator**。

实际 producer 命令如下；各输出均为 create-only：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_source_sensitivity/run_experiment.py --freeze-input-receipt --reviewed --director-metadata-freeze
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_source_sensitivity/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_source_sensitivity/run_experiment.py --phase full --go
```

实际 independent audit 命令（复用冻结的 input receipt；线程与 bytecode 环境同上）：

```sh
FROZEN_INPUT_RECEIPT_SHA256=63ac173ae6da56712de51aa259bdf920dd330c9442fc14559207e629a90d8559 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_source_sensitivity/audit/audit_source_sensitivity.py --phase smoke --go
FROZEN_INPUT_RECEIPT_SHA256=63ac173ae6da56712de51aa259bdf920dd330c9442fc14559207e629a90d8559 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_source_sensitivity/audit/audit_source_sensitivity.py --phase full --go
```

- Metadata freeze stdout：`FINAL_CODE_BOUND_INPUTS_FROZEN`，receipt 为 `input_receipt.json`。
- Synthetic boundary API smoke 通过 `.venv/bin/python -B -` 从 stdin 执行，没有保留 throwaway script。删除 D=3 的一个动物时移除了其 2 repeats、质量 `1/3`，剩余两个 donor 各重新归一为 `1/2`；D=1 得到 empty `J`/`no_source` 且 H/C/prior 全 undefined；held-out/not-eligible no-op 保留原始 `Δ=-91/200` 且三个 model 的 scenario-vs-baseline TV 都为 0。逐 query `rho_max_iq` 与 ties 见 [boundary_smoke.json](boundary_smoke.json)。
- Smoke 实际 stdout：`{"status": "SMOKE_COMPLETED", "phase": "smoke", "result_path": "experiments/toyoshima_source_sensitivity/smoke_results.json", "scenario_n": 17, "record_slots": 80, "unit_slots": 76}`。请求 target animals `1,15,17,23`；M0 requested intersection 12 units、requested Mstar 7 units；四个 requested target animals 在全 17 个来源情景下保留固定槽。首份 smoke audit 因把 `rho_max_source_animal_ids` tie-set 顺序当成有序数组而失败；producer result 未改变。纠正后按“唯一字符串成员、集合完全相等”比较，corrected smoke receipt 为 PASSED、零差异；原 failed receipt 保留。
- Full 实际 stdout：`{"status": "FULL_COMPLETED", "phase": "full", "result_path": "experiments/toyoshima_source_sensitivity/results.json", "scenario_n": 17, "record_slots": 80, "unit_slots": 76}`。完整 target set 17，固定槽 80/76/8；full audit 独立核对 1,292 个 target-fold scenario slots、11,628 个 query-pair slots、51 个 M0 units 与 33 个 Mstar units，最终 `PASSED_TECHNICAL_AUDIT` 且 `differences=[]`。数值解释见 [RESULTS.zh-CN.md](RESULTS.zh-CN.md)。

## Create-only 与数据边界

本轮四个成功 producer 工件 `boundary_smoke.json`、`input_receipt.json`、`smoke_results.json`、`results.json` 均已存在；audit receipts 也按 create-only 留存。**当前目录是留存档案，不得覆盖、删除或重命名任何已存在文件（包括旧失败 receipt）。**

若未来确需重算，只能使用独立副本。副本须保留 `input_receipt.json`、`boundary_smoke.json`、全部冻结输入/代码、corrected pins/review 与旧失败记录；若副本已有 input receipt，不再运行 freeze 命令。只让副本缺少以下四个待重新生成结果：`smoke_results.json`、`results.json`、`audit/smoke_independent_receipt_corrected.json`、`audit/full_independent_receipt.json`。这是副本准备说明，不授权从当前存档目录删除任何文件。

本实验只复用冻结的 cached triples/source contributions 与 baseline metadata，不读取 rawY、`.npy`、YFP/CFP 电影或行为文件；不新建特征/窗口/模型，不做正则化或统计检验。结果仅描述本 cohort 的有限来源支持敏感性。旧 `revision_2` 冻结结果与审计产物没有修改；其 README 仅新增指向本轮报告的导航：[旧 baseline README](../toyoshima_conditional_history/revision_2/README.md)。

## 文档

- [全量结果与假说更新](RESULTS.zh-CN.md)
- [变更记录](CHANGELOG.md)
- [设计卡](CARD.zh-CN.md)
