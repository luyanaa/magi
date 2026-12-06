# C17 冻结设计：线性双分支对称对照

_协议冻结说明：C15–C16 与 Toyoshima 外部旧结果均已查看，C17 是基于已暴露队列的回顾性探索，不是未见数据确认。本文件不含 C17 结果。_

---

## 🎯 研究目标与边界

C17 优先检验：在同一 `C15` 的 PCA 坐标、Huber 慢快分解、外驱、数据切分、目标支持和因果门控下，**仿射 VAR(2) 转移**及简单因果校准／偏置臂能否解释或逼近旧 `PlainEWMA` 预测表现；并检验稳健 Huber 分解相对原始坐标线性转移的配对差异。

实验单位与解释边界预先固定：

- `Stage III` 按 `record_id` 配对和汇总，不把 111 条来源记录称为 111 只独立动物。
- Toyoshima External 按清醒／麻醉分层；清醒 7 条记录归并到 6 个动物单位，麻醉 8 条记录归并到 8 个动物单位。两层合计 12 个唯一动物 ID（ID `15`、`17` 跨层出现）；不把层间观测当成互相独立，也不合并成一个总效果。
- RawRandi `clean14` 与 `top26` 是复用记录的不同筛选／驱动队列，分别报告，不池化、不当作新增独立记录。
- 旧基线已经看过；所有 C17 结论均为探索性。不得把历史分数的再配对称为独立复现。

```mermaid
flowchart LR
    accTitle: C17 paired comparison flow
    accDescr: C17 reuses each record's frozen preprocessing, driver, split, and common forecast support to compare affine Raw and Huber transitions and calibration or bias arms against saved controls within each cohort.

    source_records["C15 and Toy records"] --> shared_inputs["Shared x, s, o, driver"]
    shared_inputs --> linear_pair["VAR2 Raw and Huber"]
    shared_inputs --> gate_arms["LinFixed, Plain0, Bias"]
    linear_pair --> common_score["Common W46 and W68 support"]
    gate_arms --> common_score
    common_score --> paired_report["Paired cohort-specific report"]
```

## ⚙️ 冻结对照与公平实现

所有新臂共用对应记录和折的 `C15` PCA `x` 与因果 Huber `s,o`、原驱动 `u_nom`、宏步尺度、切分及 `W_46`／`W_68` 测试支持。非周期队列不加周期谐波；RawRandi `valid_pulse` 使用其已知未来刺激日程，`clean14` 保留 `opto=none`，两者不混为同一驱动条件。不得重新筛记录、按模型改变支持或使用测试目标调参。

| 新臂 | 冻结定义 | 主要解释用途 |
| --- | --- | --- |
| `VAR2_Raw` | 在原始 `x` 上拟合 C15 同配方的 `K=1` 仿射 VAR(2) 转移；按既有候选网格，在 `inner.val` 原 `x` 坐标 `W_46` 上选正则 `η`；关闭 RBF、SelfZ 与随机噪声采样 | 原始坐标线性参照 |
| `VAR2_Huber` | 使用同一 `C15` 因果 Huber `s,o` 分解，拟合相同 `K=1` 仿射转移，并按 Huber 原 `x` 重构后在原 `x` 坐标 `W_46` 选择 `η`；关闭 RBF、SelfZ 与随机噪声采样 | 与 `VAR2_Raw` 配对，检验 Huber 分解／重构的增量 |
| `LinFixed` | 线性分支配固定 prior `α`；仅用该折对应 calibration 的 `W_46` 确定并冻结，不在测试期更新 | 与 `LinPlain0` 配对，检验在线门控是否必要 |
| `LinPlain0` | 与 C13 普通因果 `6H` PlainEWMA 门相同；`κ_prior ∈ {4,16}` 仅按 `inner.val` `W_46` 选择，`γ_surp=0`、`ζ=0` | 对照旧 Plain0 与旧 PlainTTT |
| `LinPlainBias` | 调用 C14 bias-only 流缓存与 C11b 因果更新器；常数键 `[1]` 只作用于 `s_3`，使用同一成熟一步反馈、`Ω`、裁剪、更新位置和遗忘衰减；`η_s ∈ {0,0.05,0.15}`、`κ_β ∈ {0.25,1,4}` 仅按 `inner.val` 选择，`η_s=0` 保留为候选；`β` 使用因果 `6H` prefix 尺度，floor=`0.05` | 与 `LinPlain0`、旧 Bias、旧 TTT 配对，检验常数偏置是否足够 |

`VAR2_Raw`／`VAR2_Huber` 的 `η` 只按 `inner.val` 的原坐标 `W_46` 选，不以较弱的一步 NLL 代替最终目标。门控和偏置只使用已成熟的因果反馈；不泄漏未成熟目标。相同队列内各臂严格共享原有评估预算与 `H` 尺度。

旧对照按队列使用已保存的同记录、同折分数：

| 对照 | Stage III 保存臂 | Toyoshima External 保存臂 |
| --- | --- | --- |
| Plain0 | `C15_PlainEWMA_NoAdapt` | C13 `C13B_PlainEWMA_NoTTT` |
| Bias | `C15_PlainEWMA_Bias` | C14 `C14_PlainEWMA_Bias_TrackB` |
| TTT | `C15_PlainEWMA_TTT` | C13 `C13B_PlainEWMA_TTT`；C14 `C14_PlainEWMA_FastWeightTTT` |

对照时 `LinPlain0` 主配旧 Plain0 和旧 PlainTTT；`LinPlainBias` 主配 `LinPlain0`、旧 Bias 和旧 TTT；另报告 `LinPlain0 − LinFixed`。旧骨干与新线性臂还同时可能在 RBF、SelfZ 等组件上不同，因此跨骨干差异只能解释为**整套实现的配对差异**，不能归因于单独的 RBF、SelfZ 或 TTT。仅新臂之间的受控对比可用于对应局部机制解释。

## 📊 队列、切分与评分口径

五个 Stage III 文件分别作为独立结果组；Toyoshima External 的清醒、麻醉层另行报告。组间不池化、不跨组挑选“最优”结论。

| 结果组 | 已保存文件 | 记录数／处理 |
| --- | --- | --- |
| RawRandi `top26_valid_pulse` | [`c15_batch1_raw_randi_top26_valid_pulse.json`](c15_batch1_raw_randi_top26_valid_pulse.json) | 26 条，按记录配对 |
| RawRandi `clean14_none` | [`c15_batch1_raw_randi_clean14_none.json`](c15_batch1_raw_randi_clean14_none.json) | 14 条复用记录，单独分组，不与 top26 池化 |
| HF Kaplan2020 | [`c15_batch1_hf_kaplan2020.json`](c15_batch1_hf_kaplan2020.json) | 19 条，按记录配对 |
| HF Nichols2017 | [`c16_batch2_hf_nichols2017.json`](c16_batch2_hf_nichols2017.json) | 44 条，按记录配对 |
| HF Venkatachalam2024 | [`c16_batch2_hf_venkatachalam2024.json`](c16_batch2_hf_venkatachalam2024.json) | 22 条，按记录配对 |
| Toyoshima External Awake / Anesthesia | [`c13_external_factorial_results.json`](c13_external_factorial_results.json)、[`c14_external_bias_vs_ttt_results.json`](c14_external_bias_vs_ttt_results.json) | 清醒 7 条／6 动物；麻醉 8 条／8 动物；按层分开，清醒同动物多记录先在同折内归并到动物单位 |

Stage III 的 111 条唯一来源记录为 `top26 + Kaplan2020 + Nichols2017 + Venkatachalam2024`；`clean14` 是复用分析集，不增加唯一记录数。C15／C16 JSON 的稳定联结键是 `record_id`，任务键为 `{record_id}_fold_{1|2}`：RawRandi 的 ID 是数字字符串（如 `0`），HF ID 带来源名（如 `Kaplan2020__worm0`）。保存结果里没有荧光数组或 `raw_record` 字段；运行时原记录须由该 `record_id` 对应输入取得，不得按数组位置对齐。Toyoshima 的 `record_id` 为数字字符串，另以 `animal_id` 归并同一动物记录。

Stage III 使用已冻结 C15 切分：

| 折 | `inner` fit / cal / val | final fit / cal / test |
| --- | --- | --- |
| Fold 1 | `[0,6)` / `[6,8)` / `[8,10)` | `[0,8)` / `[8,10)` / `[10,12)` |
| Fold 2 | `[0,8)` / `[8,10)` / `[10,12)` | `[0,10)` / `[10,12)` / `[12,n_blocks)` |

Fold 1 与 Fold 2 的**最终测试块不重叠**，但 Fold 1 的 `[10,12)` 会成为 Fold 2 的 `inner.val` 和 final calibration；故 Fold 2 可以因果地使用这段较早数据，但两折不得当作独立重复或先合并成主估计。Toyoshima External 沿用旧外部折：Fold 1 测试 `[10,n_cycles)`、Fold 2 测试 `[12,n_cycles)`，两折测试区间重叠；只分别报 Fold 2 主分析与 Fold 1 补充，不平均折间分数。

主分析固定为**各组 Fold 2 的 `W_46`**；`W_68` 为压力窗口；Fold 1 两个窗口单列。Stage III 的 Fold 1 始终是短测试段 `[10,12)`，Fold 2 长度随记录而异（`[12,n_blocks)`）。C15 的 `W_46_mean`／`W_68_mean` 是折间等权平均，不能代替 Fold 2 主分析；也不按 origin 数把短折和长折池化。每折内部遵循原 `cycle_equal_summary`，而非以每个 origin 等权的跨周期池化。

配对误差使用每条记录／动物、折、窗口中 `trace_S_E` 的新臂减旧臂差值，负值表示新臂较低；同时描述 `trace_D_mean`、`trace_centered`、正／零／负配对数、均值／中位数与尾例。每臂须在同一记录／折使用共同测试 origin、cycle ID、`H_step` 和目标 `x`，不因个别臂缺失而重定义交集支持。旧 JSON 的指标接口为：

```text
Stage III:
  tasks[record_id_fold].arms[arm].W_46|W_68
  tasks[record_id_fold].strong_references[ref].W_46|W_68
Toy C13:
  cohort_*.tasks[record_id_fold].track_b_arms[arm].W_46|W_68
Toy C14:
  cohort_*.tasks[record_id_fold].arms[arm].W_46|W_68
Each window:
  cycle_equal_summary.{trace_S_E, trace_D_mean, trace_centered}
  per_cycle[cycle_id].{origin_count, trace_S_E, trace_D_mean, trace_centered}
```

Stage III 任务还保存 `test_cycles`、`test_origin_count`、`record_id`、`fold`、`channels_kept` 和选择记录。C13 Toyoshima 任务保存 `test_cycles`／`n_test_origins`；C14 没有对应顶层字段，因此通过相同 task key、`record_id`／`fold`／`H_step` 以及 `W_46`／`W_68` 每周期 `origin_count` 对照 C13 支持。已核实 C13B PlainEWMA NoTTT／TTT 与 C14 PlainEWMA BiasTB 使用同一目标和成熟 origin 支持；这只是读取既有接口的对齐审计，不是 C17 结果。

## 🔍 可证伪解释与判读规则

- 若 `VAR2_Huber − VAR2_Raw` 的 `W_46` 配对差在某组大多为负，结果支持该组中 Huber 分解／原坐标重构相对 raw 仿射转移有帮助；若为零或多为正，则不支持这一解释。不得外推到其他组或动力学机制。
- 若 `LinPlain0` 相对 `LinFixed` 的差值主要为负，支持因果 PlainEWMA 门相对校准后冻结 prior 有增量；若没有方向一致的增量，则不支持该组内的门控必要性。
- 若 `LinPlainBias − LinPlain0` 降低总 `trace_S_E`，支持偏置臂在相同预算下有净收益；若仅 `trace_D_mean` 降低而 `trace_centered` 上升、总误差不降，则按工作点／中心化误差权衡报告，不称作对生理慢漂移的识别。
- 若 `LinPlain0`／`LinPlainBias` 与保存的 Plain0／Bias／TTT 在某些组接近或更低，可说明新线性实现对已见队列的描述性表现；若变差，则不支持线性臂足以替代旧整套骨干。旧臂与新臂的跨骨干差不做单组件归因。

所有对比只报告各预定组、预定折窗的配对描述统计与尾例；**不作等效性检验、不设结果后阈值、不要求所有动物或记录获胜，也不因结果追加新卡或改主比较**。历史旧分数只按同一 `record_id`、折和窗口联结，不能与其它折、动物或队列混池。

## 🔒 复现边界与文件范围

- 输入、折、H 及外驱遵循 [`h6_c15_long_cohort_batch1_card.py`](h6_c15_long_cohort_batch1_card.py)、[`h6_c16_long_cohort_batch2_card.py`](h6_c16_long_cohort_batch2_card.py) 的既有队列协议；旧门控与偏置定义分别参照 [`h6_c13_gate_ttt_factorial_card.py`](h6_c13_gate_ttt_factorial_card.py)、[`h6_c14_bias_vs_ttt_card.py`](h6_c14_bias_vs_ttt_card.py)。
- 既有阶段样本量、暴露与上游处理边界以用户修订后的 [`STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md`](STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md) 为准；本文不改写该报告正文。
- 本次只冻结设计；不重跑已报告结果、不复核旧测试、不改脚本／测试／旧 JSON，也不预先链接尚未生成的 C17 结果文件。
