# C18 慢锚观测器结果：Fold 2 配对评估

_回顾性探索结果；数据与预处理均已曝光，不构成未见数据确认。权威结果索引：[`c18_anchor_observer_results.json`](c18_fold2_results/c18_anchor_observer_results.json)，v2，协议 SHA-256 `e6f8c38bbd6c63a8332d1695a1b0c9630d8835ce56263f870a0d7da8146ba809`；Toyoshima 分层摘要见 [`c18_anchor_observer_toyoshima_external.json`](c18_fold2_results/c18_anchor_observer_toyoshima_external.json)。_

---

## 📋 产物与评分口径

索引及 6 个分组文件均为 `complete`，共 **140/140 条记录／配置任务**。这不是 140 条唯一记录或独立动物：`Raw clean14_none` 是复用子集；各队列单独汇报，Stage III 以记录为单位，Toyoshima 以动物等权汇总。

所有差值定义为 `AnchorDrift − reference`；正值表示漂移观测器的 `trace_S_E` 较高。分解按 `trace_S_E = trace_D_mean + trace_centered` 报告。NoAdapt 重放支持核对一致：五个 Stage III 分组的各指标差均为 0；Toyoshima 15 个任务中所有窗口／指标的最大绝对差为 `1.03×10⁻⁸`。这属于数值精度范围，不作为实质胜差。

## 🧪 实现与因果门控验证

Fold 2 的外层适配起点均匹配 `max(final.fit_end, 2H)`（140/140）；Kaplan `worm0` 起点为 `1995`，初始 `b` 范数为 `0.0005186`。在 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` 环境下，`./.venv/bin/python experiments/toyoshima_rollout_h6_round/h6_c18_anchor_observer_card.py --group all` 完成 140/140。

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ./.venv/bin/pytest -q experiments/toyoshima_rollout_h6_round/tests/test_h6_c18_anchor_observer.py`：`3 passed in 2.26s`。测试覆盖合成活跃中点 serving 的 `α`、`β` 及 gated prediction 对后缀扰动和扩展预测起点的不变性；这不是对真实数据施加扰动的验证。未重跑 C17 或旧测试。

## 🎯 麻醉层主结果

Toyoshima 麻醉层按 8 只动物等权汇总。Fold 2 `W_46` 的主比较为：

| 对比 | Δ `trace_S_E` | Δ `trace_D_mean` | Δ `trace_centered` | 胜／零／负 |
| --- | ---: | ---: | ---: | ---: |
| `AnchorDrift − C17 Linear_PlainBias` | **+0.04230**（中位数 `+0.01434`） | +0.06650 | −0.02420 | 1／1／6 |
| `AnchorDrift − NoAdapt` | −0.00244 | −0.00140 | −0.00104 | 1／6／1 |
| `AnchorDrift − AnchorOffset` | −0.00226 | −0.00130 | −0.00096 | 1／6／1 |
| `AnchorDrift − C17 OrdTTT`（存档重建） | +0.22714 | +0.30810 | −0.08096 | 2／0／6 |

相对 `LinPlainBias`，中心化误差下降，但均值误差上升得更多，总误差因而增加；个体也不一致：动物 11 的 `W_46` 差为 `−0.06450`，动物 14 为 `+0.14759`，因此不能概括为每只动物均无收益。相对 NoAdapt 的均值差很小；其原始符号计数不构成稳定效果。与旧 `OrdTTT` 相比，漂移观测器 `W_46` 总误差更高；`W_68` 差为 `+0.10405`，仅 3/8 动物方向上获益。

更远的 `W_68` 是主比较的反例而非改善：`AnchorDrift − C17 Linear_PlainBias` 的 `trace_S_E` 为 **+0.05222**（`trace_D_mean` `+0.08059`、`trace_centered` `−0.02837`；胜／零／负 `1／1／6`）。该窗口未显示漂移观测器带来更好的总分。

## 📊 Stage III 与清醒层边界

下表为 Fold 2 各 Stage III 配置的记录等权差值。五组 `W_46` 平均差均为正；差值胜／零／负按存档符号计数，仅作描述，不视作等效性或实质性阈值。

| 分组 | 单位数 | `W_46` Δ `trace_S_E`（胜／零／负） | `W_68` Δ `trace_S_E` | `W_46` Δ vs NoAdapt |
| --- | ---: | ---: | ---: | ---: |
| [Kaplan2020](c18_fold2_results/c18_anchor_observer_kaplan2020.json) | 19 | +0.00725（3／7／9） | +0.00665 | +0.00196 |
| [Nichols2017](c18_fold2_results/c18_anchor_observer_nichols2017.json) | 44 | +0.01909（12／17／15） | +0.02311 | −0.00064 |
| [Raw `clean14_none`](c18_fold2_results/c18_anchor_observer_randi_clean14_none.json) | 14 | +0.04269（5／5／4） | +0.05762 | −0.00219 |
| [Raw `valid_pulse`](c18_fold2_results/c18_anchor_observer_randi_top26_valid_pulse.json) | 26 | +0.02125（9／10／7） | +0.02883 | −0.00151 |
| [Venkatachalam2024](c18_fold2_results/c18_anchor_observer_venkatachalam2024.json) | 22 | +0.02481（4／7／11） | +0.02962 | −0.00030 |

跨组相对 NoAdapt 的均值差接近零（Kaplan 为 `+0.00196`，其余约 `−0.00219` 至 `−0.00030`），不支持把相对 PlainBias 的差异归因于观测器普遍改善。Raw 两组是不同筛选／驱动配置且记录可复用，不池化。Toyoshima 清醒层 `W_46` 的 `AnchorDrift − C17 Linear_PlainBias` 为 `−0.00629`，动物等权胜／零／负 `2／1／3`；方向不一致，仅作为可转用性约束，不外推到清醒层总体效果。

## ⚙️ 适配活动与解释限制

按记录／配置**任务**计数（不是动物样本量），全体 140 项中：`AnchorDrift` 有 60 项选中非零 `η`、59 项至少一次打开 `β` 门；`AnchorOffset` 分别为 56 项和 55 项。麻醉主组两臂均只有 2/8 项选中非零 `η`、且 `β` 曾激活；其余任务没有实际门控更新。因此总体分数不是持续在线适配的普遍收益。

C18 创新只测量 held-fast Huber 慢锚的**模型增量误差**，并非真实生理慢漂移；与 C17 `LinPlainBias` 的差异也不是只改变注入位置的单因素消融。Fold 2 与队列数据均已曝光，结果不作未见数据确认；不跨队列池化、不删个体尾例、不作等效性或生理因果结论。下一步优先考虑目标对齐的低秩残差读出，不继续扫描 `ρ`。
