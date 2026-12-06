# Cards 1–3 — 执行结果

状态：Card 1 full 及其 formal review 1 为 **MATCH**
（`review/card1_review.json`）；Card 2 full 及其 formal review 2 为 **MATCH**
（`review/card2_review.json`）；Card 3 corrected canonical full 及其 formal
review 3 为 **ACCEPTED / numeric MATCH**（`review/card3_review.json`）。
independent reference/compare 入口为 `review/reference_card1.py`、
`review/compare_card1.py`、`review/reference_card2.py`、`review/compare_card2.py`、
`review/reference_card3.py`、`review/compare_card3.py`（及对应 JSON）。
以下数值是逐卡执行事实与有边界的解释；**没有 global scientific PASS**，也不是
三卡 consolidated PASS。

## 1. 执行与输入

- 命令（exit 0）：
  `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card1 --phase full`
- 协议 SHA-256：`5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2`
- DESIGN SHA-256：`912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5`
- 旧 artifacts 均只读：prior protocol `dadc2f22…`、accepted card3 `089dada…`、
  state cache `45f2472…`；prior protocol 的 5 个 nested pins（含 source_plan
  `9500b98e…`）全部核验通过。
- `card1_results.json` SHA-256：
  `a375dfa0849951fe43248924c3697009a09d3ff6890424b9fb0f3b2307c653da`。
- smoke（4 animals，full donor 池）只作接线检查，不是科学结果。

## 2. 模型与权重（按冻结协议）

对每条 eligible source trace 的 `L_r` 个 ready states，枚举全部有序异状态
pairs `(i,k), i≠k`，拟合

`E(Z_i) = b_E + A_E Z_i`，

目标 `Σ_pair w_pair ||Z_k − (b_E + A_E Z_i)||² + λ||A_E||_F²`，`b_E` 不罚。
每记录总权重 `1/(D_s R_a)`，记录内每 pair `1/[L_r(L_r−1)]`，故
`w_pair = 1/(D_s R_a L_r(L_r−1))`。`D_s` 为同 AN/neuron 有 eligible available
present record 的 donor physical animals 数；`R_a` 为该 donor 的 eligible
available present record-neuron traces 数；missing expected repeats 不进
`R_a`、不补零。animal 23/AN0/ASER 使用 record 23，record 24 不计入 `R_23`。

λ 由每个 outer fold 内的 source-animal inner LOAO 选择：inner 只在 inner-train
donors 上重建 rows/权重/`μσ`，validation animal 在真实 forward h1 rows 上评分；
validation animals 等权，取最小 CV loss，精确并列取较大 λ。outer 用选中的 λ
在全部 outer donors 上重新拟合。全队列导出 pair rows = 618（不是独立 N）；
per-fold source pair rows 合计 4704。

## 3. 覆盖与不变量

| 项目 | 结果 |
|---|---|
| unit slots | 76：63 `scored` + 13 `unsupported_no_present_record` |
| animals / strata | 17 / 8 |
| record×neuron slots | 80：65 present + 15 `missing_label` |
| target forward h1 rows | 165 |
| inner CV / outer fit 失败 | 0 / 0 |
| outer moments vs accepted Card 3 | 最大绝对差 `0.0` |
| reused T1/persistence/source-mean unit 值 vs 旧产物 | 最大绝对差 `0.0` |
| `max |b_E|` | `1.0234365658730526e-15`（实现不变量） |

`b_E≈0` 只反映 all-pairs 输入/输出 marginals 对称，是无科学阈值的 throwaway
invariant；不作为模型选择或 PASS 依据。

## 4. 主要数值（animal-equal mean，17 animals）

| 量 | animal-equal mean | median | 负/零/正 animal |
|---|---:|---:|---:|
| E | 1.3955491581410677 | 0.8790180161064229 | 0/0/17 |
| T1（reused） | 1.2861384741908657 | 0.8176151372421927 | 0/0/17 |
| persistence（reused） | 1.740327665199048 | 0.8998017610803071 | 0/0/17 |
| source target mean（reused） | 1.544075365044525 | 0.89790519796769 | 0/0/17 |
| E−T1 | **+0.1094106839502023** | +0.06410333134138735 | 5/0/12 |
| E−persistence | **−0.34477850705798024** | −0.018794036896561173 | 9/0/8 |
| E−source mean | **−0.1485262069034568** | −0.11755549962728268 | 14/0/3 |

λ 分布：`1e-4` 8、`1e-3` 0、`1e-2` 3、`1e-1` 18、`1` 10、`10` 24；
63 个 fold 中 32 个落在边界（`1e-4` 或 `10`）。

逐 animal 的 E−T1 / E−persistence / E−source mean：

| animal | units scored | E | E−T1 | E−persist. | E−source |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.526336 | −0.093336 | +0.154839 | −0.244633 |
| 2 | 4 | 0.286079 | −0.128687 | −0.084106 | −0.214489 |
| 4 | 3 | 0.268913 | +0.011445 | −0.037448 | −0.043373 |
| 5 | 4 | 0.242889 | +0.003290 | +0.104493 | −0.157005 |
| 6 | 3 | 0.896552 | +0.078937 | −0.018794 | −0.001353 |
| 7 | 4 | 2.094307 | +0.290110 | +1.676824 | −1.380840 |
| 9 | 4 | 0.984591 | +0.065212 | +0.098530 | −0.117581 |
| 10 | 4 | 0.724168 | +0.336661 | +0.307972 | +0.042497 |
| 11 | 3 | 0.469429 | −0.069061 | −0.354817 | −0.117555 |
| 12 | 1 | 0.298330 | +0.075713 | −1.119695 | −0.064049 |
| 13 | 4 | 1.970523 | +0.025074 | +0.554226 | −1.779659 |
| 14 | 4 | 3.028325 | +1.327359 | +1.815766 | −0.300262 |
| 15 | 6 | 3.333266 | +0.317186 | +0.457057 | +0.072335 |
| 17 | 6 | 0.879018 | −0.278573 | −1.297841 | −0.071646 |
| 20 | 4 | 0.651674 | +0.064103 | −0.248127 | −0.046722 |
| 22 | 3 | 5.790227 | −0.277733 | −7.706775 | +2.127114 |
| 23 | 3 | 1.279706 | +0.112280 | −0.163339 | −0.227725 |

E−T1 的 8 个 strata 均值：AN0 ASEL −0.4021（1/6 正）、AN0 ASER +0.0844
（4/8 正）、AN0 BAGL −0.0933（6/11 正）、AN0 BAGR +0.1073（9/11 正）、
AN1 ASEL +1.1460（6/7 正）、AN1 ASER +0.7077（5/6 正）、AN1 BAGL −0.2118
（4/7 正）、AN1 BAGR −0.0444（4/7 正）。

## 5. 解释与竞争解释

**E 与 T1。** 在同一批 165 条真实 forward h1 target rows、同一 component
scale、同一 hierarchy 上，E 的 animal-equal mean loss 比已接受的 chronological
T1 高 `+0.10941`；17 个 animal 中 5 个方向相反（1、2、11、17、22 的 E 更低）。
这**相容于** forward chronology/pairing 在此固定任务与模型家族上提供额外
预测价值；但**不证明**存在因果状态更新、控制律或 Markov dynamics。可能的
竞争解释包括：共同 record process、跨时间 state-mean drift/nonstationarity、
采集或测量漂移、同一 donors 内的异质性会以不同方式影响不同 pair 估计的风险、
有限样本估计，以及 λ 边界处选择的不确定性。E 的 fit pairing 对记录内时间索引
对称，但其 λ 仍由真实 forward h1 validation 选择，因此整个学习流程并非
chronology-free；不能把 E≈/高于 T1 解读为“chronology 整体不需要”。

**E 与 persistence / source mean。** E 的 animal-equal mean 低于 persistence
（−0.34478）和 source target mean（−0.14853），但这两个对照的尾部不对称：
E−persistence 的 median 仅 −0.01879，9/17 animal 为负、8/17 为正，均值受个别
大 loss animal（如 animal 22 的 persistence 极大）影响；E−source mean 虽
14/17 为负，但 animal 22、10、15 为正。故只能陈述该 cohort 的 animal-equal
组均值事实，不能声称 E 对每个 animal/stratum 一致优于基线，也不能把均值优势
解释为识别了稳定个体 trait 或真实 temporal update。

**异质性与边界。** strata 方向不一致（AN0 ASEL 明显偏 E，AN1 ASEL/ASER 明显
偏 T1），animal 14 的 E−T1 达 +1.327，animal 17 为 −0.279；中位数/多数
animal/单层不作为 veto。λ 计数为 `1e-4` 8、`1e-3` 0、`1e-2` 3、`1e-1` 18、
`1` 10、`10` 24，其中 32/63 落在网格边界；这是选择计数事实，网格外的惩罚
强度未探索。按冻结规则不扩网格、不按 outer 结果改 λ。所有 pair/transition
rows 只用于 record 内风险平均，动物才是总体汇总单位；618 与 165 都不是独立 N。

## 6. 证据边界

- 不报告 held-out all-pairs secondary score（按协议不计算）。
- 无 p 值、置信区间、bootstrap、等效性检验或 permutation significance test。
- 不声称独立生物复制、因果控制律、online forecasting、静态个体 trait 识别，
  或“无 dynamics”。
- 13 个 `unsupported_no_present_record` unit 与 15 个 missing_label record slot
  原样保留；unknown 不当零，不按 outcome 删行。
- 旧 Card 3 artifacts、本协议与 DESIGN 均未改写；`card1_results.json` 与
  receipt 记录实际运行信息。

## 7. 技术复核状态

- Card 1 合成测试：4/4 OK（production rows/weights 的全排列目标等价、pair
  权重/oracle µσ、target animal 排除、forward validation record-equal 风险）。
- Card 1 smoke：24 unit slots、18 scored、49 target h1 pairs；仅接线/序列化。
- Card 1 full：76/63/13、17 animals、165 target rows、63/63 scored folds；
  receipt 记录 exit 0、runtime、协议/输入 pins 与输出 SHA。
- **Formal technical review 1 已完成：numeric MATCH**（`review/card1_review.json`；
  63 E fits、2772 CV cells、165 predictions；µσ 最大差 `1.11e-16`、prediction
  最大差 `1.02e-14`；smoke/full 一致）。复核结论不是 science gate / PASS。
- Card 1 numeric artifacts（`card1_results.json` `a375dfa0…`、receipt
  `cc070731…`）保持只读、未因 review 或 Card 2 改写。本文件不预写 review 2
  结论，也不把 Card 1/2 当作三卡汇总。

## 8. Card 2 — reverse-time source learning, forward held-animal scoring

### 8.1 执行与输入

Card 2 在完全相同的冻结协议/DESIGN 与旧 artifacts 下运行；输入 pins 与 Card 1
相同（prior protocol nested pins 5/5，含 source_plan）。命令（exit 0）：

`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card2 --phase full`

产物 `card2_results.json` SHA-256
`86ec44b041f96976e2799857a3075b4b335f25e2e61d5df4c68a1d358187845f`；receipt
记录命令、exit 0、runtime、pins 与输出 SHA。smoke 固定 animals
`[1,15,17,23]`，每个 fold 使用完整 donor 池，仅接线检查。

### 8.2 模型与权重

对每条 source trace 的每个 forward h1 transition `(Z_j,Z_{j+1})`，构造 reverse
训练行 `X=Z_{j+1}, Y=Z_j`，拟合 `R(X)=b_R+A_R X`。每记录总权重
`1/(D_s R_a)`，记录内每条 transition `1/(L_r−1)`；`D_s/R_a` 与 Card 1 的
available-record 规则相同，missing expected repeats 不计入。outer `μσ` 取全部
distinct source states，与 accepted Card 3 对应 unit 一致；inner 每 split 只在
inner-training donors/records/blocks 上重建。

λ 用 source-animal inner LOAO：inner 训练 reverse rows，但 validation animal
在**真实 forward h1** `Z_j→Z_{j+1}` 风险上评分；validation animals 等权，取
最小 CV loss，精确并列取较大 λ。outer 用选中 λ 在全部 reverse rows 上重新
拟合。评分时把 R 作用于 held-out 的 forward `Z_j`，与真实 `Z_{j+1}` 比较；
target 标签不反转、不求 inverse、不做 square、不计算 h2。

### 8.3 覆盖与不变量

| 项目 | 结果 |
|---|---|
| unit slots | 76：63 `scored` + 13 `unsupported_no_present_record` |
| animals / strata | 17 / 8 |
| record×neuron slots | 80：65 present + 15 `missing_label` |
| target forward h1 rows | 165 |
| reverse source rows（全 65 traces） | 165 |
| per-fold reverse source rows | 合计 1239（= 旧 Card 3 的 source h1 rows） |
| inner CV / outer fit 失败 | 0 / 0 |
| outer moments vs accepted Card 3 | 最大绝对差 `0.0` |
| reused T1/persistence/source-mean unit 值 | 最大绝对差 `0.0` |
| `max |b_R|` | `0.4983462999429082`（reverse 坐标下不要求近零） |

### 8.4 主要数值（animal-equal mean，17 animals）

| 量 | animal-equal mean | median | 负/零/正 animal |
|---|---:|---:|---:|
| R | 1.3273512324444408 | 0.9296942298308833 | 0/0/17 |
| T1（reused） | 1.2861384741908657 | 0.8176151372421927 | 0/0/17 |
| persistence（reused） | 1.740327665199048 | 0.8998017610803071 | 0/0/17 |
| source target mean（reused） | 1.544075365044525 | 0.89790519796769 | 0/0/17 |
| R−T1 | **+0.04121275825357513** | +0.039294617031607165 | 8/0/9 |
| R−persistence | **−0.41297643275460727** | +0.014347993771793133 | 8/0/9 |
| R−source mean | **−0.21672413260008394** | −0.1313700701367606 | 11/0/6 |

λ 计数：`1e-4` 7、`1e-3` 0、`1e-2` 5、`1e-1` 8、`1` 22、`10` 21；
28/63 落在网格边界，网格外未探索。

逐 animal 的 R−T1 / R−persistence / R−source mean：

| animal | units scored | R | R−T1 | R−persist. | R−source |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.561690 | −0.057982 | +0.190193 | −0.209280 |
| 2 | 4 | 0.300142 | −0.114624 | −0.070043 | −0.200426 |
| 4 | 3 | 0.350747 | +0.093279 | +0.044386 | +0.038461 |
| 5 | 4 | 0.278894 | +0.039295 | +0.140497 | −0.121000 |
| 6 | 3 | 0.929694 | +0.112079 | +0.014348 | +0.031789 |
| 7 | 4 | 2.417740 | +0.613542 | +2.000256 | −1.057407 |
| 9 | 4 | 1.161696 | +0.242317 | +0.275635 | +0.059523 |
| 10 | 4 | 0.699188 | +0.311681 | +0.282992 | +0.017517 |
| 11 | 3 | 0.626137 | +0.087648 | −0.198108 | +0.039153 |
| 12 | 1 | 0.174459 | −0.048159 | −1.243567 | −0.187920 |
| 13 | 4 | 1.942766 | −0.002683 | +0.526470 | −1.807416 |
| 14 | 4 | 1.944542 | +0.243576 | +0.731983 | −1.384045 |
| 15 | 6 | 2.795717 | −0.220364 | −0.080493 | −0.465214 |
| 17 | 6 | 0.943904 | −0.213687 | −1.232955 | −0.006759 |
| 20 | 4 | 0.567026 | −0.020545 | −0.332776 | −0.131370 |
| 22 | 3 | 5.533365 | −0.534596 | −7.963638 | +1.870251 |
| 23 | 3 | 1.337264 | +0.169838 | −0.105781 | −0.170167 |

R−T1 的 8 个 strata 均值：AN0 ASEL −0.1271（3/6 正）、AN0 ASER +0.2634
（4/8 正）、AN0 BAGL −0.1586（7/11 正）、AN0 BAGR +0.0265（7/11 正）、
AN1 ASEL +0.4126（6/7 正）、AN1 ASER +0.0819（3/6 正）、AN1 BAGL −0.1253
（5/7 正）、AN1 BAGR −0.0422（3/7 正）。

### 8.5 解释与竞争解释

**R 与 T1。** R 的 animal-equal mean 比 accepted forward T1 高 `+0.04121`；
17 个 animal 中 8 个方向相反（R 更低）。这**相容于** forward source learning
在此固定任务/家族上有小幅 group-mean 预测优势；但差异很小、方向分布近似
对半，不能升级为“时间方向被识别”或因果时间箭头。竞争解释包括：reverse
estimator 在可逆或近似可逆过程中的可转运性、共同 record process、
nonstationarity/state-mean drift、测量漂移、同一 donors 内异质性对不同配对
估计的风险影响，以及有限 donor/λ 选择不确定性。真实可逆过程（如 reversible
OU）正反条件映射可相同，因此 R 不差于 T1 **不能**写成“无 dynamics”。

**R 与 persistence / source mean。** R 的 group mean 低于 persistence
（−0.41298）与 source mean（−0.21672），但 R−persistence 的 median 为正
（+0.01435）、8/17 为负、9/17 为正，均值受 animal 22 的大负值驱动；
R−source mean 11/17 为负、6/17 为正。只能陈述该 cohort 的 animal-equal 组
均值与 paired 方向计数，不能声称 R 对每个 animal/stratum 一致更优。

**异质性与边界。** strata 方向不一致（AN1 ASEL 明显偏 T1，AN0 BAGL 偏 R），
animal 7 的 R−T1 为 +0.614、animal 22 为 −0.535；中位数/多数 animal/单层不
作为 veto。28/63 的 λ 落在网格边界是选择计数事实，网格外未探索；不按 outer
结果改 λ。165 reverse source rows 与 165 target rows 都只是导出 rows，不是
独立 N；动物才是总体汇总单位。

### 8.6 证据边界

- 不计算 h2、不反转 held-out target 标签、不求 inverse、不加 all-pairs secondary
  score；不重拟合 T1/persistence/source-mean。
- 无 p 值、置信区间、bootstrap、等效性检验或 permutation significance test。
- 不声称因果时间箭头、控制律、独立生物复制或“无 dynamics”。
- 13 个 unsupported unit、15 个 missing_label record slot 原样保留；unknown 不
  当零，不按 outcome 删行。
- Card 2 的独立 formal technical review 2 已完成且 **numeric MATCH**
  （`review/card2_review.json`：29,207 comparisons、max diff `1.49e-13`；
  2772 CV cells / 63 R fits / 165 predictions / 24 smoke full-pool folds / 76
  slots / 13 unknown 全部一致）。该 review 不是 science gate。

## 9. Card 3 — current-only vs unordered mean vs ordered mean/difference

### 9.1 执行与输入

Card 3 在同一冻结协议/DESIGN 与旧 artifacts 下实现并 full 运行；输入 pins 与
Card 1/2 相同。命令（exit 0）：

`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B experiments/toyoshima_temporal_order_round/run.py card3 --phase full`

产物 `card3_results.json` SHA-256
`bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605`；receipt
记录命令、exit 0、runtime、pins 与输出 SHA。smoke 固定 animals
`[1,15,17,23]`、source 完整，观测 29 target triples，仅接线检查。

### 9.2 模型与权重

对每条 source trace 的完整 triple `(S_{j-1},S_j,S_{j+1}), j≥1`：

- C：输入 `z_j`；
- M：输入 `(z_j+z_{j-1})/√2`；
- O：输入六维 `[M,(z_j−z_{j-1})/√2]`；
- 所有模型输出同一 source-standardized `z_{j+1}`。
- 明确坐标：先对每个 raw past state 用适用的 training moments 标准化
  `z=(S−μ)/σ`，再由 `z_curr,z_prev` 构造 M/D；validation/target 的 triple
  catalog 只从 raw index/availability/weights 建行，不使用自身 moments。

每记录总权重 `1/(D_s R_a)`，每条 eligible triple `1/(L_r−2)`；D/R 与 Card 1/2
的 available-record 规则相同。normalizer 取 triples 三个位置的 distinct union
（本队列等于每 trace 全部 states），ddof=0；inner 每 split 在 inner-training
donors/records/blocks 上重算。C/M/O 各自 own-λ 6-grid source-animal LOAO，
validation 在同样的 triple targets 上评分；outer 各自 refit。

O 使用本地 generic 6-input × 3-output ridge：`Σ w||y−(b+Ax)||²+λ||A||_F²`，
b 不罚、六个 slope 全罚、无额外 feature L2；C/M 用同一 solver 的 3-input 分支。

同 100 target rows 另报 persistence `z_j` 与 source-only weighted triple target
mean。C 不是旧 165-row T1；persistence 不是旧 h2 persistence；三者都不复用旧
h2 T2。旧 h2 source mean 只用作 label/weight invariant：本卡 source mean 与旧
h2 source mean 最大绝对差 `0.0`。

### 9.3 覆盖与不变量

| 项目 | 结果 |
|---|---|
| unit slots | 76：63 `scored` + 13 `unsupported_no_present_record` |
| animals / strata | 17 / 8 |
| record×neuron slots | 80：65 present + 15 `missing_label` |
| target triples | 100（36×1 + 26×2 + 3×4） |
| source triples（每 fold 合计） | 757（= 旧 Card 3 h2 source rows） |
| inner CV / outer fit 失败 | C/M/O 均 0 |
| outer moments vs accepted Card 3 | 最大绝对差 `0.0` |
| source mean vs accepted h2 source mean | 最大绝对差 `0.0` |
| max abs intercept | C `0.5781`、M `0.6654`、O `0.6576`（坐标相关，不作 gate） |

### 9.4 主要数值（animal-equal mean，17 animals）

| 量 | animal-equal mean | median | 负/零/正 animal |
|---|---:|---:|---:|
| C | 1.33210939048055 | 0.8773907587143556 | 0/0/17 |
| M | 1.338720370347419 | 0.7711136454772874 | 0/0/17 |
| O | 1.456393099225985 | 0.9895685864405723 | 0/0/17 |
| persistence | 1.5089184659801 | 0.7495976185973168 | 0/0/17 |
| source mean | 1.6375457478940738 | 0.7887625218712033 | 0/0/17 |
| Δ_OC = O−C | **+0.12428370874543487** | +0.035457139149194655 | 6/0/11 |
| Δ_OM = O−M | **+0.11767272887856572** | +0.017677589354579165 | 8/0/9 |

λ 计数：C `1e-4` 1、`1e-3` 0、`1e-2` 1、`1e-1` 26、`1` 21、`10` 14；
M 3/0/2/19/26/13；O 0/0/8/18/25/12。网格外未探索。

逐 animal 的 C/M/O 与 Δ：

| animal | units | C | M | O | Δ_OC | Δ_OM |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.547122 | 0.599238 | 0.472621 | −0.074501 | −0.126616 |
| 2 | 4 | 0.284164 | 0.246943 | 0.233705 | −0.050458 | −0.013237 |
| 4 | 3 | 0.248988 | 0.320730 | 0.280674 | +0.031686 | −0.040055 |
| 5 | 4 | 0.443714 | 0.452107 | 0.469785 | +0.026071 | +0.017678 |
| 6 | 3 | 1.066348 | 1.098158 | 1.145544 | +0.079196 | +0.047385 |
| 7 | 4 | 1.725061 | 1.554074 | 1.440348 | −0.284713 | −0.113726 |
| 9 | 4 | 0.791154 | 0.771114 | 1.089873 | +0.298719 | +0.318759 |
| 10 | 4 | 0.521485 | 0.399722 | 0.556942 | +0.035457 | +0.157220 |
| 11 | 3 | 0.700790 | 0.631954 | 0.622551 | −0.078239 | −0.009403 |
| 12 | 1 | 0.186926 | 0.401171 | 0.989569 | +0.802642 | +0.588397 |
| 13 | 4 | 4.092939 | 4.698475 | 4.724631 | +0.631692 | +0.026156 |
| 14 | 4 | 2.635150 | 3.486677 | 2.908117 | +0.272966 | −0.578560 |
| 15 | 6 | 2.380330 | 1.470591 | 2.628533 | +0.248202 | +1.157942 |
| 17 | 6 | 0.877391 | 0.685503 | 1.157854 | +0.280463 | +0.472351 |
| 20 | 4 | 0.910167 | 0.846167 | 0.746890 | −0.163277 | −0.099277 |
| 22 | 3 | 4.242280 | 4.146138 | 4.690672 | +0.448392 | +0.544534 |
| 23 | 3 | 0.991849 | 0.949485 | 0.600373 | −0.391476 | −0.349112 |

Δ_OC 的 strata 方向亦异质：AN0 ASEL +0.182（2/6 正）、AN0 BAGL −0.220（4/11
正）、AN1 ASEL −0.605（2/7 正）、AN1 ASER +1.019（6/6 正）等；不作单层 veto。

### 9.5 解释分支

两个预定 animal-equal 组均值都为正（Δ_OC +0.1243、Δ_OM +0.1177），因此
`interpretation_branch = no_descriptive_ordered_history_increment`：

- 在该固定操作化下，没有观察到 O 相对 C 或 M 的组均值预测增量；O 的 group
  mean 高于两者。
- 6/17（Δ_OC）与 8/17（Δ_OM）animal 方向相反；中位数 Δ_OC +0.0355、
  Δ_OM +0.0177，也不支持“O 一致更好”。按协议不设 median/多数/all-strata
  门槛，也不事后改 mask/λ。
- M 的 group mean 比 C 高 `+0.00661`，但 M 的 median 更低（0.7711 vs 0.8774）；
  这种均值/中位数不一致不构成 two-past symmetric averaging 的 group-mean
  gain，也不构成 order-specific 证据。
- 不能升级为“无 memory/Markov/已排除 history”；有限 donor、own-λ、非平稳 /
  state-mean drift、共同 record process、测量噪声仍是竞争解释。可逆/对称过程
 的 M/O 表现也受其 own-λ 影响。

### 9.6 证据边界

- 100 target triples 与 757 source triples 是导出 rows，不是独立 N。
- 不计算 h2、不使用 full-record/future-record mean、不做 target calibration；
  C/M/O 全部在 triple mask 上 refit/CV，旧 T1/T2 不作为 C。
- 无 p 值、置信区间、bootstrap、等效性检验或 permutation significance test。
- 13 个 unsupported unit、15 个 missing_label record slot 原样保留；unknown 不
  当零，不按 outcome 删行。
- Card 3 的 formal technical review 3 已完成：corrected canonical numeric
  MATCH（189 outer fits、8316 CV cells、100 triples × 3 models、24 smoke folds、
  32,042 comparisons；max abs diff `9.094947017729282e-12`，errors 0）。
  review 完成不构成 causal/mechanism/PASS。

### 9.7 坐标纠错记录

初始 C3 实现先在 raw 上形成 M/D，再用 `normalize_input` 对 M 和 D 各自减 μ；
正确应为先把每个 raw past state 标准化，再形成 M/D。因此旧 stored `input_z`
的 M 中心是 μ（应 √2μ）、D 中心是 μ（应 0）；同时 validation/target row
catalog 曾调用 source moment builder，constant finite validation 会因自身零
scale 被判 unsupported。本轮修复前后 mask、λ 选择相同，预测/损失仅有浮点舍入差异；但坐标语义及常量 held-out 可评分性仍须修正。旧 C3 numeric 产物未接受。

- 旧四份 numeric JSON/receipts byte-exact 保留在
  `superseded/card3_coordinate_mismatch/`；`correction_note.json` 记录 old/new
  SHA、失败前 command/assert 与 old/new 最大差值。
- 失败前证据：DeclarativeCoordinates 的 M/O 对 TRUE declared features 误差
  `0.12664546691919154` / `0.1266454669191911`（C 阳性对照
  `3.3306690738754696e-16`）；ConstantValidationSupport 的 C/M/O 均
  `tuning_unsupported`，animal 5 六个 λ 全 None。
- 修复后 10/10 synthetic tests OK；corrected full create-only 产物：
  `card3_results.json` `bd55b2d7…6605`、`card3_receipt.json`
  `e9d5bf87…bc7e`。
- old→corrected 最大绝对差：unit values C 0 / M `6.22e-15` / O `9.77e-15`；
  target predictions C 0 / M `1.04e-14` / O `8.88e-15`；delta_OM
  `1.24e-14`；λ counts 与 coverage 完全一致。stored `input_z` 的 M/O 最大差
  `2.9934` / `7.2267`，outer intercept b 最大差 `3.0773` / `5.5556`：这正是
  无罚截距吸收坐标平移，故预测/损失不变、坐标语义已改正。O 仍高于 C/M，
  ordered-history 结论未改变。

## 研究决策（本轮收尾）

- 工作模型：暂保留**简单的 current-state affine predictor**（z_j → z_{j+1}，
  unpenalized intercept + Frobenius slope penalty）作为操作化 baseline。
- 停止：不继续堆叠旧 history/feature/λ 菜单，不执行第 4 卡，不新增搜索。
- 开放问题：剩余不确定性是“跨 record 的背景/测量差异 + 非平稳 state 进程”
  是否已足以解释本轮观察到的预测；下一阶段的候选问题是跨时段迁移与
  “背景 vs 残差”的区分性分析，使用已有已 pin 信号即可。
- 边界：本轮**不运行**该分析，也不承诺已识别控制律或因果状态更新。

## 10. 三卡闭环：假说 → 结果 → 更新（同 cohort，探索性）

本节只总结同一 processed-observation cohort 上的三卡执行事实与解释更新；不是
independent replication、causal/control-law/Markov 结论，也没有 whole-round
PASS 门槛或第 4 卡。

1. **假说 1（Card 1）**：冻结 question 是——在 fit 配对中抹除记录时间索引顺序
   （all-pairs association objective），是否不损失真实 forward h1 的预测精度？
   预定对照是 E−T1（E 的 own-λ 仍按 forward h1 validation 选择）。
   **结果**：E−T1 的 animal-equal mean 为 `+0.10941`（E 更差，5/17 animal 反向）；
   但 E 仍优于 persistence `−0.34478` 与 source target mean `−0.14853`。
   **更新**：不声称“chronology 已可抹除”或 E 无预测力——E 仍有预测力，却损失了
   相对于 forward T1 的 group-mean 精度；该损失相容于 forward chronology/pairing
   在此固定 family/own-λ 下有额外预测价值，但不能证明 dynamics，也不能排除
   共同 record process/drift/noise 的解释；不扩展 all-pairs family。
2. **假说 2（Card 2）**：如果 forward 预测不依赖 source 学习方向，则 reverse
   source estimator 在 forward held-animal 评分上应接近 forward T1。
   **结果**：R 比 T1 高 `+0.04121`，即观察到 forward 组均值的小幅优势；17 个
   animal 中 8 个方向相反；R 的 group mean 低于 persistence/source mean，但
   median/尾部异质。**更新**：reverse estimator 可部分转运到 forward 任务，
   forward 组均值仍有小幅优势；该小幅优势与“因果时间方向尚未识别”并不冲突，且可逆过程的 caveat 保留。
   8/17 或 median 不能消掉该 group mean。
3. **假说 3（Card 3）**：如果两个过去态的有序信息超出当前态或对称平均，则 O
   应同时低于 C 与 M。**结果**：Δ_OC `+0.12428`、Δ_OM `+0.11767`，两者
   group mean 均为正；6/17 与 8/17 animal 方向相反；M 与 C 的 group mean 接近
   （M +0.00661，median 更低）。**更新**：在该 triple mask/操作化下，未观察到
   ordered-history 的组均值增量（O 高于 C 与 M 两者），M 也未在组均值上改善 C；
   M 与 C 的接近不能写成等效，也不能写成“均值支持 denoising”“无 memory/
   Markov”；只更新此 family/mask 的描述结论。
4. **与上一轮的关系**：上一轮不同任务（ψ_F target）的 scalar H 有限
   group-mean increment 保持原结论，不被本轮 Card 1–3 改写或推翻；本轮三卡
   只处理 temporal-order/state-history 的独立操作化。
5. **研究决策**：暂保留简单的 current-state affine predictor 作为工作模型
   （即本轮 C 一支的 operational baseline）；不继续堆叠旧 history/feature/λ
   菜单 fit，也不加第 4 卡。开放问题是：跨 record 的背景/测量差异与非平稳
   state 进程是否足以解释现有预测——可在既有已 pin 信号上做跨时段迁移与
   “背景 vs 残差”区分性分析，但本轮**不运行**新卡，也不承诺已识别控制律。
   本轮状态：三卡 + 三次 review 完成；无 missing prerequisite；无第 4 卡。
6. **共同限制**：17 physical animals 等权是唯一总体汇总；rows/triples/pairs
   不是 N；无 p/CI/equivalence/permutation；不按 outcome 改 mask/λ/animal；
   三卡结果均限于已处理 cohort。旧 Card 3 artifacts、本协议与 DESIGN 保持
   只读；三卡 formal technical review 1/2/3 均已完成且 numeric MATCH，但不构成
   global scientific PASS、因果结论或独立复制。
