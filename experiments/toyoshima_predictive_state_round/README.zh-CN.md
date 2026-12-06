# Toyoshima predictive-state round

三张已批准后续卡的执行目录。来源设计快照：
`experiments/toyoshima_research_retrospective/NEXT_EXPERIMENTS.zh-CN.md`。

## 当前状态

| 卡 | 状态 |
|---|---|
| 卡 1 — 同 ψ_F 任务的 source-only ridge 估计器诊断 | 已执行，review 1/3 完成 |
| 卡 2 — richer-C within-block shape × 同一 H | 已执行，review 2/3 完成 |
| 卡 3 — 非重叠 local-invariant state 的跨动物 affine 桥接 | 已执行，review 3/3 完成 |

状态：**completed**。三张卡均已执行并完成独立技术复核（1/3、2/3、3/3），未再增加新菜单或候选。独立复核：[card1](review/card1.json)、[card2](review/card2.json)、[card3](review/card3.json)。独立 reference：[reference_card1.py](review/reference_card1.py)、[reference_card2.py](review/reference_card2.py)、[reference_card3.py](review/reference_card3.py)、[compare_card3.py](review/compare_card3.py)；card 3 输出 [card3_reference.json](review/card3_reference.json)。
每张卡结果后由 `ToyoshimaSequentialReview` 做一次独立技术核对；三次技术核对
不构成统一科学验收。旧未惩罚 OLS primary 与所有旧结果只读、不被本目录覆盖。

本目录为单写者新实验族；旧实验目录、`review/` 子目录均不由本工作流修改。
实现复用 `toyoshima_state_sufficiency/state_core.py` 的 Fraction 层级权重函数；
BH/BQ 等新模型的加权汇总用本地小型 dict-weighted helper，未 monkeypatch 旧模块。

## 文件

- `protocol.json` — 三卡冻结执行协议；authorization/status 字段是初始 snapshot，后续执行状态见 receipts 与 RESULTS。
- `core.py` — 共享 feature/fold/ridge/CV/加权汇总/C-shape 特征。
- `run.py` — 唯一 CLI：`card1`、`card2`、`card3` 可执行。
- `card1_results.json` — 卡 1 完整 fold/unit/animal/stratum 输出与可复算信息。
- `card1_receipt.json` — 命令、exit status、runtime、pins、覆盖、λ 分布、结果哈希。
- `card1_smoke_results.json`、`card1_smoke_receipt.json` — 4 只动物的接线证明，非科学结果。
- `card2_results.json` — 卡 2 四 cell 输出、复用检查、逐 fold 系数/predictions。
- `card2_receipt.json` — 卡 2 命令、pins、feature/fit/reuse 覆盖与结果哈希。
- `card2_feature_cache.json` — 209 个 supported C 的 z_cos/z_sin 与 cached-RMS 核对。
- `card2_smoke_results.json`、`card2_smoke_receipt.json` — 真实 feature+fit 接线证明，非科学结果。
- `card3_results.json` — 卡 3 state/pair/fold/unit/animal 输出、b/A、CV λ、predictions。
- `card3_receipt.json` — 卡 3 命令、pins、state/fit 覆盖与结果哈希。
- `card3_state_cache.json` — 230 个非重叠 3-cycle state 的 ψ/z_cos/z_sin 与 cached-RMS 核对。
- `card3_smoke_results.json`、`card3_smoke_receipt.json` — 真实 state+normalizer+CV+两步预测接线证明，非科学结果。
- `audit/replay_card1_qr.py`、`audit/card1_replay_check.json` — 卡 1 独立 QR 复算。
- `test_predictive_state_core.py` — 14 个针对性边界测试。
- `RESULTS.zh-CN.md` — 卡 1、卡 2、卡 3 中文结果与整轮闭环。

## 复现与独立核对

历史生产命令、exit status、pins 与输出哈希见各 `cardN_receipt.json`。已接受
的 card1/2/3 artifacts 是只读证据；不要对它们运行 `--overwrite` 重写（尤其
card1 的 median 勘误依赖原 artifact 字节）。本目录不再提供会覆盖生产结果的
一键命令。

已有独立核对命令：

```bash
.venv/bin/python -m unittest experiments.toyoshima_predictive_state_round.test_predictive_state_core

# Card 1/2 独立 reference：只读并打印核对结果，不写 producer artifacts
.venv/bin/python -B experiments/toyoshima_predictive_state_round/review/reference_card1.py --phase full
.venv/bin/python -B experiments/toyoshima_predictive_state_round/review/reference_card2.py --phase full

# Card 3 reference 会刷新 review/card3_reference.json；compare 会刷新 review/card3.json。
# 二者只写 review/ 派生输出，不修改 card1/2/3 producer JSON、receipts 或 protocol。
.venv/bin/python -B experiments/toyoshima_predictive_state_round/review/reference_card3.py
.venv/bin/python -B experiments/toyoshima_predictive_state_round/review/compare_card3.py

# Card 1 QR replay 会刷新 audit/card1_replay_check.json（派生证据，不改 producer）
.venv/bin/python experiments/toyoshima_predictive_state_round/audit/replay_card1_qr.py
```

已完成：14 个单元测试、3 次 CLI smoke + 3 次 CLI full、3 次独立技术核对。
卡 1 只读冻结缓存；卡 2/3 按协议在 40/40 pins 核对后读取 primary20 的 float32
processed arrays。

## 卡 1 要点

- 76 outer folds 全部执行；62/62 旧 scored units 得到新 ridge 配对结果；14 个
  `unsupported_target_unit` 原样保留；0 个 tuning-unsupported fold。
- λ 分布：`1e-4: 11`、`1e-2: 8`、`1e-1: 8`、`1: 3`、`10: 46`；57/76 在网格边界。
- 新 ridge `ΔH = L_BH − L_B1` 动物等权均值 `−2.17e−4`、中位 `−4.40e−5`、
  10/17 为负；`BH−B0` 均值也为负。按事先冻结判读，这是小幅组平均 H 增量，
  但 λ 边界密集（57/76，46 个在 10）使稳定性与独立泛化证据有限；不能称
  memory/causal dynamics，也不能称无 H 净增益。λ 边界是不确定性说明，不是
  新的统一验收门槛或 median veto。
- ridge 改善 B1/BH/BQ 绝对损失，与估计器选择影响风险相容；BH 的动物等权
  平均 loss 仍高于非嵌套的 BQ。旧 OLS primary 保持 `+0.0034329927` 不变。

## 卡 2 要点

- 40/40 pins、209/209 supported C features；cached exact RMS 最大差 `2.22e−16`。
- B1/BH predictions、unit losses、λ 逐项复用卡 1；仅新拟合 C_plus/C_plus_H
  152/152 `ok`；四 cell 共同可比 `62/62` units，14 unsupported 保留。
- `C_plus − B1` 均值 `+3.17e−4`（richer C 平均更差），`C_plus_H − C_plus`
  均值 `+6.69e−5`（同一 H 在 rich C 上平均更差），`interaction` 均值
  `+2.83e−4`；卡 1 的 `scalar_H` 均值 `−2.17e−4` 逐位复现。
- 结论：这组两个固定 C-shape 特征未改善同一 ψ_F loss，也未使 H 增量更负；
  “scalar C 压缩解释 H”的候选被削弱，不支持升级为 C-state 完整或 H 无信息。

## 卡 3 要点

- 65 present traces / 230 states（3–6 states/trace）；h1 target pairs 165、h2 100；
  76 unit slots 中 63 个 scored（含 animal 23 AN0 ASER record 23），13 个无 present
  record 保留 unsupported。
- 40/40 pins；source-only μ/σ、donor→record→transition/block 权重和偏差
  `≤4.44e−16`；cached-RMS 最大差 `2.22e−16`；T1/T2 outer fits 63/63 ok。
- h1：T1 的 animal-equal mean 1.286，低于 persistence 1.740 与 source mean
  1.544；`T1−source mean −0.258`（15/17 负），`T1−persistence −0.454`
  （9/17 负、median 小负）。这是有限跨动物一步递推预测效用；动物异质不推翻
  mean，也不升级为稳健 population/causal control。
- h2：T1² 的 mean 1.471，低于 persistence 2.015 与 source mean 1.638；
  `rollout−persistence −0.544`、`rollout−source mean −0.166`（8/17、10/17 负）。
  这是有限两步递推预测效用；8/17 与 median 方向差异是异质性/尾部不对称，
  不是反证。direct T2 未同时超过两个 h2 baseline。
- T1² 比 direct T2 mean 低 `0.303`，但这不等于证明真实 composition 失败，也未
  验证 `T2≈T1²` 的算子恒等式；有限估计、regularization 与两 horizon 样本量
  （target 165 vs 100、source 1239 vs 757）均可贡献差异。结论：递推在该任务
  有用，精确组合规律/Markov/控制律未确立。review 3/3 完成。

## 闭环与下一轮主线

- 保留卡 1 的小幅组平均 H 收益；停止旧 ψ_F 上两个 harmonic C-shape 特征的扩展。
- 下一轮主线放在卡 3 的低阶 observable predictor；优先区分真实时间更新与稳定
  个体/记录特征加噪声去噪。该问题不要求 raw movie 或新队列才能开始，但本轮不
  启动第 4 卡或新菜单，最终状态 completed。

详见 `RESULTS.zh-CN.md`。
