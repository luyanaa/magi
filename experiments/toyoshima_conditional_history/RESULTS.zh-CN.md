# 条件历史增量探针：完整结果

## 状态与范围

- 状态：`FULL_COMPLETED`；完整结果为 [`results.json`](results.json)，SHA-256 `106221bb1a99d3a0ada63c24af728d93697b3d84ada0855e4c7335823d35ba79`。
- Smoke 与 full 的独立复核均通过；full 审计回执 [`audit/full_independent_receipt.json`](audit/full_independent_receipt.json) SHA-256 `c0b68973bbeaa284700f7f3e4edcb2d30ed8969f4757e6d39b42878e3df6a360`，`mismatches=[]`。独立审计按缓存 triples 重建 76 个 `J` 来源折，并检查 76 个目标折、684 个 pair 行、80 个记录行、76 个单位行与 8 个分层汇总。
- 这是 Toyoshima 已缓存数据上的本地条件化预测探针，不是新采集。固定目标动物为 `1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 20, 22, 23`；保持 80 个记录槽、76 个单位槽、8 个 AN×字面神经元分层，不因结果作额外排除。
- 预测对象仅为固定晚期块 `S2`：历史预测器 `P(S2 | S1,S0)` 与当前块预测器 `P(S2 | S1)` 比较，并另存 `S2` future prior。输入类别均为 `[-1,0,+1]`。分层内等动物单位风险描述是主要指标；每个单位先按记录求三类 Brier **和**，再对预期重复取均值，单位差值为 `history − current`，因此负值有利于 history。记录权重沿用缓存来源折的 `1/(D*k)`。
- 历史条件概率仅在来源折的该 `(S0,S1)` pair 有正质量时定义。零质量为 `undefined_source_pair`；没有回退、平滑、合并或重加权。缺失目标重复与来源 pair 未定义分别保留。pair 匹配记录/动物数仅作诊断，不是门槛。
- 来源复用 `toyoshima_direction_consistency/results.json` 中缓存的 `source_folds.source_joint_cells`；来源贡献元数据用于匹配记录/动物及精确质量。没有重读 raw Y、`.npy`、电影或原始行为文件，也未增加方向特征/时间窗。冻结收据 SHA-256：`d7c7baa2f3a48edcc63a10986ff0a047d4bed7d3b3e7d2f2edb10d0d85473f9e`。输入完整哈希见 [`input_receipt.json`](input_receipt.json) 与 `results.json` 的 provenance。

## 执行与验证记录

- GO 前冻结；运行后新增 smoke/full JSON 结果与本报告/README/变更记录，未编辑冻结的 CARD、protocol、schema、runner、测试或收据。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/run_experiment.py --freeze-input-receipt --reviewed --director-metadata-freeze
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/run_experiment.py --phase full --go
```

- 冻结前：10 个聚焦合成测试通过；JSON 与 Python AST 解析通过。合成用例覆盖 XOR/Rademacher、轴向不对称、未见 pair 不回退、条件来源质量、目标 `S2` 不泄漏、重复先评分后平均、空来源/空域/ceiling 等。
- Smoke：`SMOKE_COMPLETED`，4 个明确目标动物 `1,15,17,23`，全 AN/神经元/重复，80/76/8 固定槽；24 个目标来源折均计算，216 个 pair 覆盖行。产物 `smoke_results.json` SHA-256 `1b641a3fdaa616a79ca918827175c07533334c01643867bbdef8b228239cc267`。Smoke 中 17 个 current/prior-defined 单位、12 个历史/paired 单位；5 个单位有未定义来源 pair，7 个单位有缺失预期重复。这些是覆盖结果，不是性能门槛。
- Full：`FULL_COMPLETED`，76 个目标来源折均计算，684 个 pair 覆盖行；所有 76 个单位槽、80 个记录槽及 8 个分层均保留。
- 直接 current 与 future prior 对缓存旧预测在同支持上的精确 parity：各 65 条记录概率、65 条记录 Brier、62 个完整单位 loss。独立 smoke/full 审计均通过；full parity 复核与本地报告一致，详见 audit receipt。

独立审核实际命令（smoke 与 full 均为 `INDEPENDENT_AUDIT_PASSED`，无 mismatch）：

```sh
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/audit/audit_results.py --phase smoke --result experiments/toyoshima_conditional_history/smoke_results.json --receipt experiments/toyoshima_conditional_history/audit/smoke_independent_receipt.json
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/audit/audit_results.py --phase full --result experiments/toyoshima_conditional_history/results.json --receipt experiments/toyoshima_conditional_history/audit/full_independent_receipt.json
```

## 完整支持状态

记录层：80 槽中，65 个目标 `S2` 有支持，15 个 `unsupported`；历史预测 54 条 `scored`、11 条 `forecast_undefined`（来源 pair 未定义）、15 条 `unsupported_target_query`。单位层 76 槽中 62 个 `supported`、14 个 `unsupported_expected_repeat`。主要配对状态为 51 `paired`、11 `undefined_source_pair`、14 `missing_expected_repeat`。在 14 个不完整单位槽中共缺 15 个预期重复；这些缺失不等于来源 pair 零质量。

| 分层 | 固定/请求单位数 | current-defined | history-defined | prior-defined | primary paired | 缺失预期重复数 | 未定义 pair 重复数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AN0 / ASEL | 11 | 6 | 5 | 6 | 5 | 6 | 1 |
| AN0 / ASER | 11 | 7 | 6 | 7 | 6 | 4 | 1 |
| AN0 / BAGL | 11 | 11 | 10 | 11 | 10 | 0 | 1 |
| AN0 / BAGR | 11 | 11 | 11 | 11 | 11 | 0 | 0 |
| AN1 / ASEL | 8 | 7 | 6 | 7 | 6 | 1 | 1 |
| AN1 / ASER | 8 | 6 | 3 | 6 | 3 | 2 | 3 |
| AN1 / BAGL | 8 | 7 | 5 | 7 | 5 | 1 | 2 |
| AN1 / BAGR | 8 | 7 | 5 | 7 | 5 | 1 | 2 |
| **总槽/定义数** | **76** | **62** | **51** | **62** | **51** | **15** | **11** |

### 来源 pair 覆盖诊断

76 个来源折 × 9 个可能 `(S0,S1)` pair = 684 行。历史 pair 状态：274 defined、410 `undefined_source_pair`（正好是 410 个零 pair-mass 单元格）。current 状态：456 defined、228 `undefined_source_current`。匹配来源记录数分布（每个 pair 的 cell 数）为 0:410、1:104、2:90、3:51、4:23、5:6；匹配动物数分布相同。各 pair 条件质量限制在 joint 来源记录质量上，没有在 pair 内重新等权动物；这些计数不参与筛选或最低门槛。

### 固定槽中的缺失预期重复

下列单位保留为 `unsupported_expected_repeat`；括号为缺失重复数：`1:AN0:ASEL`(1)、`4:AN0:ASER`(1)、`6:AN0:ASEL`(1)、`15:AN0:ASEL`(1)、`15:AN0:ASER`(1)、`17:AN0:ASEL`(1)、`22:AN0:ASER`(1)、`23:AN0:ASEL`(2)、`23:AN0:ASER`(1)、`11:AN1:ASER`(1)、`12:AN1:ASEL`(1)、`12:AN1:BAGL`(1)、`12:AN1:BAGR`(1)、`17:AN1:ASER`(1)。

## 主要风险描述与 TV

每行都是同一分层中、history 与 current 均在所有预期重复上可定义的 paired 单位；分层间不合并。`ΔBS` 为 history minus current；signs 顺序为负/零/正。TV 先按记录计算再在相同 primary mask 上作单位平均。

| 分层 | n | ΔBS mean | median | range | signs | TV mean | median | range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AN0 / ASEL | 5 | -2/15 | -2/9 | -2/9..0 | 3/2/0 | 1/5 | 1/3 | 0..1/3 |
| AN0 / ASER | 6 | 1/18 | -2/9 | -1/2..16/9 | 4/1/1 | 7/18 | 5/12 | 0..2/3 |
| AN0 / BAGL | 10 | 449/2250 | 11/50 | -7/18..10/9 | 2/1/7 | 2/15 | 7/60 | 0..1/3 |
| AN0 / BAGR | 11 | -49153/1341648 | -8/121 | -32/49..66/49 | 6/1/4 | 4427/20328 | 2/11 | 0..4/7 |
| AN1 / ASEL | 6 | 0 | 0 | 0..0 | 0/6/0 | 0 | 0 | 0..0 |
| AN1 / ASER | 3 | 5/27 | 5/18 | 0..5/18 | 0/1/2 | 1/9 | 1/6 | 0..1/6 |
| AN1 / BAGL | 5 | 3/10 | -1/8 | -1/8..15/8 | 3/1/1 | 3/10 | 1/4 | 0..3/4 |
| AN1 / BAGR | 5 | 1/15 | 0 | -7/18..10/9 | 2/2/1 | 2/15 | 1/6 | 0..1/3 |

## 三种预测器：各自完整域与共同 paired 域

以下各格均为 `mean / median [min..max]` 的精确分数。Current 与 future prior 各自按自身完整域汇总；history 按自身完整域汇总；这些不同 mask 的分数不可直接作性能比较。

### 各自完整域

| 分层 | Current（n；mean / median [range]） | History（n；mean / median [range]） | Future prior（n；mean / median [range]） |
|---|---|---|---|
| AN0 / ASEL | 6；4/9 / 2/9 [0..2] | 5；0 / 0 [0..0] | 6；2/5 / 2/25 [2/25..2] |
| AN0 / ASER | 7；17/21 / 1/2 [2/9..2] | 6；2/3 / 0 [0..2] | 7；5/9 / 2/9 [2/9..25/18] |
| AN0 / BAGL | 11；74/99 / 8/9 [1/2..8/9] | 10；2099/2250 / 18/25 [1/2..2] | 11；3/5 / 1/2 [1/2..18/25] |
| AN0 / BAGR | 11；635561/1173942 / 5/18 [8/121..2] | 11；4353/8624 / 8/49 [0..2] | 11；567/1100 / 49/200 [49/200..9/8] |
| AN1 / ASEL | 7；0 / 0 [0..0] | 6；0 / 0 [0..0] | 7；0 / 0 [0..0] |
| AN1 / ASER | 6；4/9 / 2/9 [0..2] | 3；1 / 1/2 [1/2..2] | 6；2/5 / 2/25 [2/25..2] |
| AN1 / BAGL | 7；5/14 / 1/8 [0..2] | 5；4/5 / 0 [0..2] | 7；1/3 / 1/18 [1/18..2] |
| AN1 / BAGR | 7；32/63 / 8/9 [0..8/9] | 5；3/5 / 1/2 [0..2] | 7；5/9 / 2/9 [2/9..25/18] |

### 共同 primary paired 域

三种预测器都在该分层的 primary paired 单位上重新单独汇总；这使同一行内可比较。其余 secondary contrasts 仍遵循各自预先定义的 mask。

| 分层 | n | Current mean / median [range] | History mean / median [range] | Prior mean / median [range] |
|---|---:|---|---|---|
| AN0 / ASEL | 5 | 2/15 / 2/9 [0..2/9] | 0 / 0 [0..0] | 2/25 / 2/25 [2/25..2/25] |
| AN0 / ASER | 6 | 11/18 / 13/36 [2/9..2] | 2/3 / 0 [0..2] | 5/12 / 2/9 [2/9..25/18] |
| AN0 / BAGL | 10 | 11/15 / 8/9 [1/2..8/9] | 2099/2250 / 18/25 [1/2..2] | 147/250 / 1/2 [1/2..18/25] |
| AN0 / BAGR | 11 | 635561/1173942 / 5/18 [8/121..2] | 4353/8624 / 8/49 [0..2] | 567/1100 / 49/200 [49/200..9/8] |
| AN1 / ASEL | 6 | 0 / 0 [0..0] | 0 / 0 [0..0] | 0 / 0 [0..0] |
| AN1 / ASER | 3 | 22/27 / 2/9 [2/9..2] | 1 / 1/2 [1/2..2] | 18/25 / 2/25 [2/25..2] |
| AN1 / BAGL | 5 | 1/2 / 1/8 [1/8..2] | 4/5 / 0 [0..2] | 4/9 / 1/18 [1/18..2] |
| AN1 / BAGR | 5 | 8/15 / 8/9 [0..8/9] | 3/5 / 1/2 [0..2] | 31/45 / 2/9 [2/9..25/18] |

Secondary loss-difference anchors（正值表示左侧分数较高）：`current − prior` 使用 baseline-complete mask；`history − prior` 使用 primary paired mask。每格均为 mean / median [range]：

| 分层 | current − prior（baseline-complete） | history − prior（primary paired） |
|---|---|---|
| AN0 / ASEL | 2/45 / 16/225 [-2/25..32/225] | -2/25 / -2/25 [-2/25..-2/25] |
| AN0 / ASER | 16/63 / 5/18 [0..11/18] | 1/4 / -2/9 [-2/9..16/9] |
| AN0 / BAGL | 73/495 / 38/225 [0..7/18] | 388/1125 / 11/50 [0..32/25] |
| AN0 / BAGR | 1522363/58697100 / -4329/24200 [-185/392..7/8] | -2307/215600 / -801/9800 [-9/8..7/8] |
| AN1 / ASEL | 0 / 0 [0..0] | 0 / 0 [0..0] |
| AN1 / ASER | 2/45 / 16/225 [-2/25..32/225] | 7/25 / 21/50 [0..21/50] |
| AN1 / BAGL | 1/42 / 5/72 [-1/18..5/72] | 16/45 / -1/18 [-1/18..35/18] |
| AN1 / BAGR | -1/21 / -2/9 [-1/2..2/3] | -4/45 / -2/9 [-8/9..16/9] |

## 被覆盖域排除的已定义 baseline 单位

以下 11 个单位的 current baseline 已定义，但至少一个预期历史 pair 未定义，因此不进入 primary paired mask。表中仅列 baseline Brier；**不推补其 history loss**。

| 单位 | Current baseline Brier |
|---|---:|
| `1:AN0:ASER` | 2 |
| `15:AN0:BAGL` | 8/9 |
| `20:AN0:ASEL` | 2 |
| `9:AN1:ASER` | 2/9 |
| `11:AN1:BAGL` | 0 |
| `11:AN1:BAGR` | 0 |
| `13:AN1:ASER` | 0 |
| `13:AN1:BAGL` | 0 |
| `15:AN1:ASEL` | 0 |
| `15:AN1:ASER` | 0 |
| `15:AN1:BAGR` | 8/9 |

## Endpoint 类别及 prior ceiling

类别计数次序为 `S2=[-1,0,+1]` **记录数**；`n` 是该 endpoint domain 的完整单位数。Baseline-complete 与 history-pair-complete 分开计算。Unknown/missing IDs 明确列出；它们不能当作非恒定，也不能用 `all([])` 式规则得出 ceiling。

| 分层 | Baseline：n；类别；zero-prior-loss ceiling | Pair-complete：n；类别；zero-prior-loss ceiling |
|---|---|---|
| AN0 / ASEL | 6；[1,0,5]；否 | 5；[0,0,5]；否 |
| AN0 / ASER | 7；[2,0,5]；否 | 6；[1,0,5]；否 |
| AN0 / BAGL | 11；[6,0,6]；否 | 10；[6,0,5]；否 |
| AN0 / BAGR | 11；[4,0,8]；否 | 11；[4,0,8]；否 |
| AN1 / ASEL | 7；[0,0,7]；**是** | 6；[0,0,6]；**是** |
| AN1 / ASER | 6；[5,0,1]；否 | 3；[2,0,1]；否 |
| AN1 / BAGL | 7；[6,0,1]；否 | 5；[4,0,1]；否 |
| AN1 / BAGR | 7；[5,0,2]；否 | 5；[3,0,2]；否 |

唯一观测到的 zero-prior-loss ceiling 是 AN1/ASEL（两个域的全部已观察 S2 都为 `+1`）；这是该观察域内 nondiscriminating 的 ceiling 描述，不是对未观察固定槽的结论。

各 endpoint 域中的 unknown/missing 单位（行内编号补全为 `animal:AN:neuron`）：

| 分层 | Baseline-complete unknown/missing | Pair-complete unknown/missing |
|---|---|---|
| AN0 / ASEL | 1, 6, 15, 17, 23 | 1, 6, 15, 17, 20, 23 |
| AN0 / ASER | 4, 15, 22, 23 | 1, 4, 15, 22, 23 |
| AN0 / BAGL | 无 | 15 |
| AN0 / BAGR | 无 | 无 |
| AN1 / ASEL | 12 | 12, 15 |
| AN1 / ASER | 11, 17 | 9, 11, 13, 15, 17 |
| AN1 / BAGL | 12 | 11, 12, 13 |
| AN1 / BAGR | 12 | 11, 12, 15 |

## 解释边界与假设更新

结果只更新这个**固定晚期 `S2` 条件增量探针**：primary mean `ΔBS` 在 AN0/ASEL 与 AN0/BAGR 为负、AN1/ASEL 为零，其余五层为正。median、range、unit sign counts 见表；不合并八层均值，也不从中位数求均值。现有结果没有跨层一致的 history 增益，不因分数作变更。

AN0/ASEL 的 5 个 paired 单位中，观测到的 `S2` **全部为 `+1`**；唯一观测到 `S2=-1` 的单位 `20:AN0:ASEL` 因 unseen pair 被排除，baseline Brier 为 2。该层的负均值不能覆盖稀有类别，也不能证明结果随状态变化的 dynamics。

AN0/ASER 与 AN1/BAGL 的 median 都为负且多数 paired 单位改善，但 mean 为正：分别由单个较大恶化（ΔBS `16/9` 与 `15/8`）驱动。不能只凭改善单位占多数而背书。AN0/BAGR 的 11 个 baseline-defined 单位全部保留在 paired mask；均值仅轻微为负（`-49153/1341648`），符号为 6/1/4；history-minus-prior mean `-2307/215600` 也很小。因此它仅保留为本地条件候选，不是 identified memory 或 control。

下一个 LOCAL 问题是区分“条件输入没有可用增量信息”与“有限来源样本使条件估计脆弱”。可以用现有 triples 和 contribution metadata 提出 source-animal sensitivity probe；该问题/探针尚未执行，也不能单独证明任一解释。这里不自动扩展更高阶模型，不作平滑或 fallback，也不提出新数据要求。

这不是对二阶齐次 Markov 动力学的识别或验证：输入到 `S2` 的 pair 可以携带静态动物属性、背景或测量上下文；没有时间顺序/因果 `F` 结论。更细条件划分在训练集上弱降 Brier 是构造特性，TV>0 本身也不是科学证据。仅在同一真实生成 law 的 Bayes 条件分布假设下，才有

`R_current − R_history = E ||p_history − p_current||²`；有限来源估计可使 held-out history 风险变差，来源与目标 law 的差异也是竞争解释。该本地数据已暴露；local freeze 不是 blind preregistration 或 external replication。缺失固定槽仍未知。无 p 值、置信区间、bootstrap、permutation、新模型变体或跨分层 winner。
