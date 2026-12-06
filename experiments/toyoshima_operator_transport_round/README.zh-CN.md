# Toyoshima operator-transport round — two-card technical closure

本目录包含两个独立冻结实验程序：Card 1 早期算子转运卡与 Card 2 背景 BLUP
/ order-free calibration vs recency correction 卡。**Card 1 已通过 formal technical review 1；Card 2 已完成真实
smoke/full、formal technical review 2 与 Parent 最终源码/claim/数值复核。** 两卡计算实验、
technical review 与文档已完成；科学解释仍探索性，无 global scientific PASS/
统一科学验收，也不是因果/控制律结论。

## 状态与顺序

| 项 | 状态 |
|---|---|
| DESIGN / protocol | frozen（DESIGN `8e643f…c294`；protocol `ff1416…7f53`） |
| metadata preflight | PASS，51 checks，未改 |
| Card 1 smoke / full | exit 0；technical review 1 PASS（technical only） |
| Card 2 smoke / full | exit 0；technical review 2 PASS（technical only） |
| Card 2 target mask | 100 adjacent `j≥1` rows；不是 old 165 h1 / direct h2 |
| 完成范围 | 两卡计算实验、技术复核与文档已完成；无 global scientific PASS/统一科学验收 |

## 两个独立入口

以下为首次执行的 full 命令；smoke 可将 `full` 改为 `smoke`。当前冻结产物已存在，create-only 默认拒绝覆写；复现请在独立副本运行，不直接覆盖已接受产物。

```bash
# Card 1（独立入口；冻结产物只读）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B \
  experiments/toyoshima_operator_transport_round/run.py card1 --phase full

# Card 2（独立入口；不做 alias/dynamic parser）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B \
  experiments/toyoshima_operator_transport_round/run_card2.py card2 --phase full
```

两个 CLI 都沿用 frozen pins、create-only output、exit/status/runtime/
receipt/code-pin 约定；`run_card2.py` 在第一个真实 fit 前检查 Card 1
review gate（PASS + preflight hash + actual C1 result/receipt hashes）。

## Card 1 问题与结果（technical PASS）

只用每条 source trace 首个转移 `S0→S1` 拟合 3×3 affine `T_E`，冻结后用于
held-out animal 的末端相对转移 `S_(L−2)→S_(L−1)`；`T_L` 是同 early 坐标
的 source-final 诊断参考；`P/M_E/M_L` 为常数/持久化基线。早期 moments、
inner CV、λ 与系数仅使用 source `S0,S1`。

Full：76 slots，63 scored / 13 unsupported，17 animals，8 strata，80 record
slots（65 present / 15 missing），65 early + 65 final target rows。
Animal-equal mean：`TE_early` 1.573735、`TE_final` 1.560705、`TL_final`
1.359681；`Δ_late=TE_final−TL_final` +0.201025（10/17 负、median
−0.022639）；`Γ` +0.770136（6/17 负）；`TE_final−P_final` +0.101228；
`TE_final−M_E` −0.219039；`TE_final−M_L` −0.204120。

T_E 在末段相对 M_E 和时间匹配 M_L 均有动物等权平均预测收益，说明在这两个常数均值基线之外仍有可用预测信息；但其末段风险高于 persistence 和 T_L，未保留相对持久性的早期优势，也不支持把它作为无需时段校准的充分转运算子。这些都是该队列的描述性点估计，不识别机制、因果或时间平稳性。

## Card 2 问题与方法（exploratory）

固定 accepted temporal C3 的相邻一步 triple mask：100 rows
（`j={1:65,2:29,3:3,4:3}`）、63 scored units、17 animals、65 traces、80
record slots、13 unsupported。C 的 source-only μσ/λ/C predictions/P/
source-mean 逐项复用，不重拟合；C binding 的 target 坐标/损失/unit 值最大
差均为 0。

`G` 是 source-only exchangeable random-intercept BLUP：

- record weights `w_r=1/(D_sR_a)`；record states 均匀；
  `W` 为 within-record ddof1 的 weighted 二阶矩；
  `V` 为 record-mean covariance；`q=Σw_r/L_r`；
  `B_raw=V−qW` 后一次 PSD clip（负特征值合法，不 drop fold）。
- `C_n=B+W/n` 对称化；`W/C_n` 的 roundoff 容差
  `64 eps max(1,||A||₂)`；`C_n^+` 只保留 `>3 eps λmax` 的正特征值；
  `K=B @ C_n^+` 严格按此顺序，不交换/不对称化。
- prefix 只用 `S0..Sj`；target 不拟合参数/normalizer。

`S`/`R` 是 matched 3-input→3-output residual corrections：`S` 用 prefix
mean difference，`R` 用 latest-state difference；二者各 own 6-grid λ、
各自 inner source-animal LOAO，3×3 slope penalty、unpenalized intercept。
Source residual 用 nested source-animal cross-fit nuisance：每次排除整个
physical animal，重建其 `μ_cf/σ_cf/B/W` 与 `G_cf`；先还原
`G_raw=μ_cf+σ_cf G_cf`，再以 common `σ_c` 除差值（不再减 `μ_c`），
`g_c=(G_raw−μ_c)/σ_c`。inner validation nuisance 只用 inner-training
animals；outer target nuisance 只用 outer-source animals。

## Card 2 实际结果（exploratory；technical review closed）

Full：100 target rows、76 slots（63 scored / 13 unsupported）、17 animals、
8 strata；63/63 S 和 R 的 inner CV 选 λ、outer fit ok；126 fits /
5544 CV cells；source repeated triple rows 757。C binding 0 差异。

| field | mean | median |
|---|---:|---:|
| `C` | 1.332109 | 0.877391 |
| `G` | 1.023604 | 0.641516 |
| `S` | 1.301196 | 0.838075 |
| `R` | 1.098216 | 0.784636 |
| `P` | 1.508918 | 0.749598 |
| `source_mean` | 1.637546 | 0.788763 |

| contrast | mean | median | negative |
|---|---:|---:|---:|
| `G−C` | −0.308505 | −0.160617 | 12/17 |
| `S−G` | +0.277591 | +0.126464 | 7/17 |
| `R−G` | +0.074612 | +0.060615 | 7/17 |
| `R−S`（main recency） | −0.202980 | +0.019807 | 6/17 |

G 的组均值低于 C、S、R；S/R 的 animal-equal mean 均未低于 G。
`R−S` 的动物等权组均值为负（−0.202980），R 在这个预定比较上优于 S；
median、多数方向及 animal 12 的尾部差异只描述异质性，不否定该均值结果，
也不作为科学 veto。与此同时 `R−G` 为正（+0.074612）、`S−G` 也为正
（+0.277591），所以两项自由校正均未改善 G；R 比 S 好不能写成在 G 之上的
recency 增益。`G−C` 为负（−0.308505），当前可优先保留 G 作为该任务工作
模型。G 包含 prefix 当前及历史输入，比 C 的信息/正则结构也不同，因此不是
纯 history 因果效应，更不能量化“X% 真实背景”。G 训练使用 source 全时段，
尚未测试 early-only G 的末段迁移，不能说 G 已解决 Card 1 的时间迁移。
W 只是静态模型的 within-record variation/noise component，不是已识别物理
噪声。

Smoke：[1,15,17,23]，24 units / 18 scored / 6 unknown / 29 prefix rows；
C/G/S/R/P/mean 同 mask，用于接线/序列化，不作科学结果。

## 文件

| 文件 | 内容 |
|---|---|
| `transport_core.py`, `card1.py`, `run.py` | Card 1 独立程序；已冻结、只读 |
| `background.py` | G 的 weighted moments、PSD clip、对称 pinv、`K=B@C_n^+` |
| `card2.py` | C binding、nested cross-fit、S/R、target scoring/汇总 |
| `run_card2.py` | Card 2 独立 CLI；review gate、create-only receipt/code pins |
| `test_transport_core.py`, `test_card1.py` | Card 1 synthetic regressions |
| `test_background.py`, `test_card2.py` | production gain full/singular, noncommuting K hand oracle, weighted-moment oracle, crossfit/own-future exclusion, target G/S/R hand replay |
| `card1_*`, `card2_*` results/receipts | 实际 smoke/full 产物；create-only |
| `preflight.json`, `preflight.py` | metadata preflight，未改 |
| `superseded/card1_nonfinite_cv_contract/` | Card 1 pre-review guard 的旧证据与 provenance |
| `superseded/card2_inner_audit_contract/` | C2 inner-audit 前的旧四 JSON+源码与 provenance |

Card 2 inner-CV audit 为每个 validation split 保存 training/common/crossfit/
validation 的可 replay 元数据（只存一次，不按 λ 重复）；这是纯 metadata
补齐，mask/λ/predictions/losses/means 对修正前最大差均为 0。全 suite 23
tests 通过；修正前 C2 产物 byte-exact 存档于
`superseded/card2_inner_audit_contract/`。C2 技术复核 2 已关闭；独立
reference 与比较器初版作者 Good，机械执行/字段映射 ToyoshimaOperatorExecution
(Fast)，最终源码/科学 claim 审阅 Parent。无 global scientific PASS。

Card 1 的 pre-review CV guard 未改变数值结果（两 canonical result 文件
byte-identical；仅 receipts code pin 更新）。Card 2 不复用 C1 的 run.py，
也不修改 C1 文件；旧 scalar-H positive/C3 O negative 结果保持原报告。
