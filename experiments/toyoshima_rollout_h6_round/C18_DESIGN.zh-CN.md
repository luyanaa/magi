# C18 冻结设计：慢锚漂移观测器

_协议冻结说明：本设计建立在已曝光的钙信号处理与探索性复评之上，属于回顾性探索，不是未见数据确认；本文不含 C18 结果。_

---

## 🎯 目标与解释边界

C18 在既有线性预测与 Huber 慢快分解上增加显式慢锚创新观测器，比较常量锚偏移（`AnchorOffset`）与带衰减的漂移响应（`AnchorDrift`）。主比较预先固定为 Toyoshima 麻醉层 Fold 2、`W_46` 的 `AnchorDrift − C17 LinPlainBias`。这项对比检验的是**两套更新策略的配对表现**，不是只改变偏置注入位置的隔离实验，也不把统计预测误差解释为物理慢态或生理因果机制。

全部数据、信号处理、折与驱动均已曝光。因此各结果均为探索性；Stage III 与 Toyoshima 清醒层只用于反例和可转用性边界，不改变麻醉主比较。

```mermaid
flowchart LR
    accTitle: C18 Paired Evaluation Flow
    accDescr: Frozen records and preprocessing feed two causal anchor observers and archived C17 controls; all arms use matched Fold 2 support before cohort-specific paired reporting.

    records[冻结记录与处理] --> inputs[共享 H、驱动与坐标]
    inputs --> selection[内层 W46 选择]
    selection --> observers[Offset 与 Drift 观测器]
    inputs --> controls[C17 存档对照]
    observers --> scoring[共同支持配对评分]
    controls --> scoring
    scoring --> report[分队列报告]
```

## 📋 队列与共同协议

仅使用 Fold 2。五个 Stage III 配置和 Toyoshima External 共计 **140 条记录／配置任务**；Raw `clean14_none` 是独立报告的复用子集，不增加独立记录数。

| 结果组 | 任务数 | 报告边界 |
| --- | ---: | --- |
| Kaplan2020 | 19 | Stage III 独立组 |
| RawRandi `valid_pulse` | 26 | 与 `clean14_none` 分开 |
| RawRandi `clean14_none` | 14 | Raw 子集，单独报告、不池化 |
| Nichols2017 | 44 | Stage III 独立组 |
| Venkatachalam2024 | 22 | Stage III 独立组 |
| Toyoshima External | 15 | 清醒与麻醉分层报告 |

Toyoshima 清醒层为 6 只动物、7 条记录；麻醉层为 8 只动物、8 条记录。动物 ID `15`、`17` 跨层重复；两层不合并，不将重复动物当成独立动物。Stage III 各配置及清醒层只提供可转用性约束，不与麻醉主分析池化。

各臂共用既有 `H`、外驱、`x3` whiten-scale 坐标、`fit → cal/val/test` 切分、Huber `s/o` 分解及相同测试支持。复用 C17 保存的仿射 `A/B/G/b` 与相应 `η`，并冻结既有 `6H` 门控的 `γ=0`、`std`、`kp` 配置；不重设已观察的 `o_u`，不改变 Raw／快 VAR2 或坐标。相同 C13 先验收缩与 `γ0/ζ0` 配置保持冻结。分支反馈可能改变实际实现的 `α`，故只在下列冻结适配范围内允许变化。

## ⚙️ 观测器与适配冻结

在成熟的 `H` 步锚点 `τ`，慢锚创新定义为：

`r_o(τ) = o[τ] − (o[τ−H] + H · α_Huber · clip(s[τ−H]))`

`r_o` 衡量的是既有预测对慢锚更新的误差，不是真实物理慢态的直接测量。两种观测器共用该创新、输入时点、状态递推与初始化；观测器近似冻结为 `η/H`、`k=[1]` 的 `b_u` 递推，遗忘系数为每一个宏步 `H`（即 `H` 帧）乘 `0.92`，创新按 C17 的 `3σ_fit` 裁剪，状态谱范数上限为 `0.08`。`b_u` 零初始化，并从与 C17 相同的预测起点开始。

| 新臂 | 未来锚修正响应 | 约束 |
| --- | --- | --- |
| `AnchorOffset` | `g_k = 1`，`k ≥ 1`；`Δ_0 = 0` | 常量偏移响应 |
| `AnchorDrift` | `g_k = Σ_{j=0}^{k−1} 0.90^j`，`k ≥ 1`；`Δ_0 = 0` | 带衰减累积的漂移响应 |

`g_k` 只塑造未来 `o` 路径上的观测器修正；两臂不重设已经观测到的 `o_u`，不改变 Raw／快 VAR2 分支或坐标。`AnchorOffset` 与 `AnchorDrift` 共用创新与递推规则，二者差别限定为未来响应形状。C17 `LinPlainBias` 则把 `r_s` 注入 `s`；因此 C18 与 C17 的主比较是更新策略比较，不能据此声称已隔离“偏置在慢锚还是慢分量”的单一因果效应。

在线参数仅按 `inner.val` 的 `W_46` 选择：每个 observer 分别在 `η ∈ {0, 0.05, 0.15}` 与 `κ_β ∈ {0.25, 1, 4}` 的合法组合中内选，保留 `η=0` 候选，不扫描 `ρ`。沿用 C13 零信任 `β` 门控（仅当 `v+6H ≤ u` 更新）及因果 prefix scale（floor=`0.05`）。C17 的 `η_raw/η_Huber`、先验与 `κ_α` 其余配置不变；不得使用测试目标调参。

## 📊 对照与报告顺序

先以 C17 外层 `NoAdapt` 在相同任务和支持上核对配对实际得分，再开展预定比较。旧常数偏置与原 TTT 只使用已存档分数，不重跑。

1. **主比较：** Toyoshima 麻醉、Fold 2、`W_46` 的 `AnchorDrift − C17 LinPlainBias`。
2. **观测器对照：** 同支持下报告 `AnchorOffset`，并描述配对均值、中位数、正尾例与胜负数。
3. **误差分解：** 同时报 `trace_S_E`、`trace_D_mean` 与 `trace_centered`，辨明总误差变化是否伴随工作点／中心化误差权衡。
4. **压力窗口与历史参照：** 报告 `W_68`；另报告相对 `NoAdapt` 的差值及相对旧 `OrdTTT` 的差距。
5. **边界检查：** 分别报告五个 Stage III 配置及 Toyoshima 清醒层，不池化、不把它们升级为主终点。

配对按同一记录／配置任务、折和窗口的共同测试支持计算；保留个体尾例与异常，不因结果删记录。只作预定组别的配对描述，不要求所有动物或记录获胜，不作等效性检验，也不据此宣称生理机制或真实慢漂移已被识别。

## 🔒 文件与复现边界

本文件记录结果揭盲前冻结的设计协议，保留原始假设与边界；结果不回写为事后设计。正式数值与结果解释见独立的 C18 结果报告。
