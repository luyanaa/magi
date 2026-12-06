# Toyoshima temporal-order round — Cards 1–3

本目录包含 Card 1（chronology-erased association predictor）、Card 2
（reverse-time source learning → forward held-animal scoring）与 Card 3
（current-only vs unordered two-past mean vs ordered mean/difference）的实现与
真实执行产物。三卡均已 full 运行，**三张卡的 formal technical review 均已完成
（numeric MATCH）**：`review/card1_review.json`、`review/card2_review.json`、
`review/card3_review.json`。没有 global scientific PASS；review 完成不构成因果/
控制律/独立复制结论。

## 范围

- 输入只读：已接受的 `card3_state_cache.json`、`card3_results.json`、冻结
  `source_plan.json` 及其 prior-protocol nested pins。不读取 raw signal，不重提
  feature，不重拟合旧 Card 3。
- Card 1：每条 eligible source trace 的全部有序异状态 pair `(i,k), i≠k` 作为
  训练行，拟合 `E(Z_i)=b_E+A_E Z_i`；λ 由 source-only inner LOAO 在真实
  forward h1 验证行上选择。
- Card 2：每个 forward source h1 transition 构造 reverse 行
  `X=Z_{j+1}, Y=Z_j`，拟合 `R(X)=b_R+A_R X`；λ 仍由 validation animal 的
  真实 forward h1 风险选择；在 held-out forward `Z_j→Z_{j+1}` 上评分。
- Card 3：同一批 100 个完整 triple `(S_{j-1},S_j,S_{j+1}), j≥1` 上，C 输入
  `z_j`，M 输入 `(z_j+z_{j-1})/√2`，O 输入六维 `[M,(z_j−z_{j-1})/√2]`；
  三模型各自 own-λ 6-grid CV/refit，输出 `z_{j+1}`；同 mask 报 persistence
  `z_j` 与 source-only weighted triple target mean。
- Card 1/2 只在 held-out animal 的真实 forward h1 rows（全队列 165 条）上评分；
  `T1`、persistence、source-target-mean 参考直接复用已接受 Card 3 的同 mask
  数值，不重拟合。Card 3 只在 100 个 triple target rows 上评分，C/M/O 与
  persistence/source mean 全部同 mask；不复用旧 165-row T1 或旧 h2 T2 作为 C。

## 固定输入与 SHA-256

| 文件 | SHA-256 |
|---|---|
| `protocol.json`（冻结协议） | `5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2` |
| `DESIGN.zh-CN.md` | `912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5` |
| prior protocol | `dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb` |
| accepted card3 results | `089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380` |
| frozen state cache | `45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a` |
| source plan（经 prior protocol nested pin 核验） | `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe` |

`run.py` 在每次运行前核验本协议/DESIGN SHA，并通过 prior protocol 核验全部
5 个 nested pins（含 source_plan）。

## 运行（已执行命令，归档只读）

下列命令是**已经实际执行并有归档产物**的历史命令，不是待运行说明。已有
`card1_*` / `card2_*` / `card3_*` 结果与 receipt 是归档；`run.py` 默认
create-only，绝不覆盖已有归档；只有显式 `--overwrite` 才会重写，且本轮不再
重跑已有 full。`superseded/card3_coordinate_mismatch/` 中的旧 C3 产物同属
只读历史 snapshot，未接受、不重写。

```bash
# Card 1（已执行）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card1 --phase smoke
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card1 --phase full

# Card 2（已执行）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card2 --phase smoke
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card2 --phase full

# Card 3（已执行）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card3 --phase smoke
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card3 --phase full

# 合成测试（已执行）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest experiments.toyoshima_temporal_order_round.test_card1 -v
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest experiments.toyoshima_temporal_order_round.test_card2 -v
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest experiments.toyoshima_temporal_order_round.test_card3 -v
```

smoke 固定 targets `[1,15,17,23]`，每个 fold 使用完整 same-stratum source
donor 池，只用于接线/序列化检查，不是科学结果。full 覆盖全部 76 unit slots。

## 产物

| 文件 | 内容 |
|---|---|
| `card1_results.json` / `card1_receipt.json` | full 逐 fold、逐 target pair、逐 animal/stratum 数值，CV 全 λ 明细，source ids/weights/moments，outer A/b/λ；命令/exit/runtime/pins/输出 SHA |
| `card2_results.json` / `card2_receipt.json` | 同上，R 的 reverse source rows、forward-validation λ、outer A/b/λ 与逐 target 预测 |
| `card3_results.json` / `card3_receipt.json` | 100 triple rows 上的 C/M/O 各自 CV、outer A/b/λ、逐 target 预测、persistence/source-mean 与 Δ_OC/Δ_OM |
| `card1_smoke_*` / `card2_smoke_*` / `card3_smoke_*` | 4 animal 接线检查，非科学结果 |
| `test_card1.py` | production rows/weights 的全排列目标等价、pair 权重/oracle µσ、animal 排除、forward record-equal 验证风险 |
| `test_card2.py` | 合成收缩过程上 forward-validation 与 reverse-validation λ 风险不同的方向测试 |
| `test_card3.py` | 6-input analytic ridge（λ=0.5、nonsymmetric、closed-form shrink）、triple 权重/union、M 交换不变/O 正交几何 |
| `preflight.json` / `preflight.py` | 本轮输入/接口 preflight；Card 1/2/3 运行未改写 |

## 覆盖

- 76 unit slots：63 `scored`、13 `unsupported_no_present_record`；17 animals、
  8 AN×neuron strata。
- 80 record×neuron slots：65 present、15 missing_label。
- Card 1/2 target h1 rows = 165。
  - Card 1 的 65 条 trace 导出 ordered-pair rows = 618；
  - Card 2 的 reverse source rows = 165（每 fold 合计 1239，等于旧 Card 3
    source h1 rows）。
- Card 3 target triples = 100；source triples 每 fold 合计 757（等于旧 Card 3
  h2 source rows）。
- 13 个 unsupported unit 原样保留，不补零、不删行。

## 观测事实（实际运行）

Card 1：

- 63/63 scored folds 完成 inner CV、outer fit 与 h1 评分；0 tuning/fit 失败。
- outer moments 与 accepted Card 3 对应 unit 最大绝对差 = 0.0；reused
  T1/persistence/source-mean unit 值最大绝对差 = 0.0。
- `b_E` 最大绝对值 `1.0234365658730526e-15`（实现不变量）。
- animal-equal mean MSE3：E `1.3955491581410677`、T1 `1.2861384741908657`、
  persistence `1.740327665199048`、source mean `1.544075365044525`。
- E−T1 `+0.1094106839502023`（5/17 负）；E−persistence
  `−0.34477850705798024`（9/17 负）；E−source mean
  `−0.1485262069034568`（14/17 负）。
- λ：`1e-4` 8、`1e-3` 0、`1e-2` 3、`1e-1` 18、`1` 10、`10` 24。

Card 2：

- 63/63 scored folds 完成 reverse inner CV、outer fit 与 forward h1 评分；
  0 tuning/fit 失败。
- outer moments 与 accepted Card 3 对应 unit 最大绝对差 = 0.0；reused
  T1/persistence/source-mean unit 值最大绝对差 = 0.0。
- animal-equal mean MSE3：R `1.3273512324444408`、T1 `1.2861384741908657`、
  persistence `1.740327665199048`、source mean `1.544075365044525`。
- R−T1 `+0.04121275825357513`（8/17 负）；R−persistence
  `−0.41297643275460727`（median `+0.014347993771793133`，8/17 负）；
  R−source mean `−0.21672413260008394`（11/17 负）。
- λ：`1e-4` 7、`1e-3` 0、`1e-2` 5、`1e-1` 8、`1` 22、`10` 21。

Card 3：

- 63/63 scored folds 完成 C/M/O 各自 inner CV、outer fit 与同一 100 triple
  target 评分；0 tuning/fit 失败。
- outer moments 与 accepted Card 3 对应 unit 最大绝对差 = 0.0；triple source
  mean 与 accepted h2 source mean 最大绝对差 = 0.0。
- animal-equal mean MSE3：C `1.33210939048055`、M `1.338720370347419`、
  O `1.456393099225985`、persistence `1.5089184659801`、source mean
  `1.6375457478940738`。
- Δ_OC `+0.12428370874543487`（6/17 负）；Δ_OM `+0.11767272887856572`
  （8/17 负）。两者 group mean 均为正 → 未观察到 ordered-history 的组均值
  增量；O 在组均值上高于 C 与 M。
- λ：C `1e-4` 1、`1e-3` 0、`1e-2` 1、`1e-1` 26、`1` 21、`10` 14；
  M 3/0/2/19/26/13；O 0/0/8/18/25/12。
- 坐标修复：初始 C3 的 M/D 在 raw 上构造后再减 μ，导致 stored `input_z` 中心
  错误（M 应为 √2μ、D 应为 0），且 validation/target 曾为判断 eligibility 计算自身 moments（不是用其作归一化）。
  修复后仅用 source/inner-training moments 归一化：所有 source/inner-val/target
  都先以对应 training moments 标准化每个 raw past state，再构造 M/D；
  validation/target catalog 不计算自身 moments。
  旧四份 numeric JSON/receipts 保存在
  `superseded/card3_coordinate_mismatch/`，`correction_note.json` 记录 old/new
  SHA、失败前断言与 old/new 最大差值；旧 artifact 未接受，corrected canonical
  文件为新运行 create-only 产物。

详细解释与三卡闭环见 `RESULTS.zh-CN.md`。

## 复核入口

- Card 1 独立 technical review 已完成且 numeric MATCH：
  `review/card1_review.json`。independent reference / compare 入口为
  `review/reference_card1.py`、`review/reference_card1.json`、
  `review/compare_card1.py`；这些均属复核方。
- Card 2 独立 technical review 已完成且 numeric MATCH：
  `review/card2_review.json`（29,207 numeric comparisons，max diff
  `1.49e-13`）。reference/compare 入口为 `review/reference_card2.py/json`、
  `review/compare_card2.py`。
- Card 3 独立 technical review 已完成且 corrected canonical numeric MATCH：
  `review/card3_review.json`（189 outer fits、8316 CV cells、100 triples × 3
  models、24 smoke folds、76 unit slots / 80 record slots、13 unsupported / 15
  missing_label、all 17 animals；32,042 numeric comparisons，max abs diff
  `9.094947017729282e-12`（O 小 λ CV cell），errors 0）。reference/compare 入口为
  `review/reference_card3.py/json`、`review/compare_card3.py`；坐标纠错诊断见
  `review/card3_correction_diagnosis.json` 与 `superseded/card3_coordinate_mismatch/`。
- producer 只读 `review/`，不写、不改；本目录的 `card1_*` / `card2_*` /
  `card3_*` 归档保持只读。三张卡的 review 完成不构成 global scientific PASS 或
  consolidated PASS；不执行第 4 卡。
