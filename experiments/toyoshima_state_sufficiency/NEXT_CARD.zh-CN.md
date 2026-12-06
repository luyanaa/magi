# 下一轮候选卡：current+H、无 P 的固定对照

*状态：未执行（UNEXECUTED）。本卡面向后续设计审阅，不是盲法预注册，不是当前 producer/protocol 的修订，也不授权新 feature 提取、模型拟合或 score 运行。*

---

## 由当前结果提出的问题

当前 full study 比较 B1（current sign+`ψ_C`）、B2（再加 `ψ_P`）与 B3（再加 `ψ_H`），没有单独的 `current+H`、无 P 对照。因此当前 `Δ_H=L_B3−L_B2` 只表示在 P 已入模时增加 H 的有限 OLS held-out loss 差，无法区分 H 的独立贡献与对 P 相关不稳定性的补偿。

已有 unit losses 显示每个 AN×neuron stratum 都有 `mean(L_B3−L_B1)=mean(Δ_P)+mean(Δ_H)>0`；AN0/AN1 ASER 的 H 添加均降低 loss 相对 B2，却不足以抵消 P 加入后相对 B1 的 loss 增加。AN0 BAGR 有 8/11 个 unit 的 `Δ_H<0`，但 primary equal-unit mean `Δ_H` 为正。这些只是当前已执行比较的代数与异质性描述，不是 H 无信息或“无 memory”证据；新卡专门补上当前缺少的对照。

## 固定的 2×2 P/H ablation

因子为是否包含 early proxy `ψ_P` 与是否包含 local history `ψ_H`。四个 factorial cell 共享 current sign one-hot 与 `ψ_C`：

| 模型 | P | H | 固定 predictor columns | 维数 |
|---|---|---|---|---:|
| B1 | 无 | 无 | `onehot(s_C)`, `ψ_C` | K+1 |
| B2 | 有 | 无 | `onehot(s_C)`, `ψ_C`, `ψ_P` | K+2 |
| BH | 无 | 有 | `onehot(s_C)`, `ψ_C`, `ψ_H` | K+2 |
| B3 | 有 | 有 | `onehot(s_C)`, `ψ_C`, `ψ_P`, `ψ_H` | K+3 |

K 是该 source fold 中实际观察到的 current-sign 类别数（`−1,0,+1` 的存在子集），仅从 eligible source episodes 建列，不加 intercept。**BH 是待新实现/审阅的对照，不是当前已经运行的模型。**B0（仅 `onehot(s_C)`，维数 K）作为原始 baseline 一并保留，但不把 B1 自动称为“最好”，也不把 B0 算成 2×2 的一格。这里的 factorial 指比较包含/不含 P/H 的有限列集；不拟合额外 P×H 乘积列。

对每个相同 target unit 的模型 losses 定义四个直接对照：

- `δ_H|P=0 = L_BH−L_B1`：无 P 时增加 H；
- `δ_H|P=1 = L_B3−L_B2`：有 P 时增加 H（与当前 `Δ_H` 同 estimand）；
- `δ_P|H=0 = L_B2−L_B1`：无 H 时增加 P；
- `δ_P|H=1 = L_B3−L_BH`：有 H 时增加 P。

可描述 difference-in-differences `δ_H|P=1−δ_H|P=0`（等价于 `δ_P|H=1−δ_P|H=0`）；它是 unit loss 的代数对比，不是新拟合的 interaction feature，也不单独成为科学验收量。负值表示新增列对应的 finite-OLS held-out MSE 较低，正值表示较高。

## 操作性竞争预测与不相容边界

所有比较必须报告在各 AN×literal-neuron stratum 内的 primary **equal-unit mean**，并保留 unit 级对照；median、range、负/零/正数只作 secondary 描述。候选模式如下，不形成全局赢家或统一科学判定：

| 竞争解释 | 对应的 operational pattern（同一 common domain 上） | 可作的有限解释 |
|---|---|---|
| H 在无 P 时也降低有限预测器 MSE | `mean(δ_H|P=0)<0`；同时分别报告 `mean(δ_H|P=1)`，看是否与之同向 | 与无 P 时该指定 finite-OLS held-out MSE 降低相容；不称为 conditional information，也不说明 latent state 或因果机制 |
| H 补偿 P 引入的 loss 增加 | 在同一、已定义的 common complete-estimable domain 上，`mean(δ_P|H=0)>0`、`mean(δ_H|P=0)≥0` 且 `mean(δ_H|P=1)<0` | 与此 cohort 中的 P-dependent loss-compensation pattern 相容；不能识别或断言补偿机制 |
| P/H 效果依上下文/分层变化 | 两个 H 对照、两个 P 对照方向或大小不同；difference-in-differences 仅作差异描述 | 报告分层异质性，不把 strata 合并成一个全局估计 |
| 两个已定义的 H-addition 对照均未降低 MSE | 同一 common domain 上，`mean(δ_H|P=0)≥0` 且 `mean(δ_H|P=1)≥0` | 只与相应有限-OLS directional predictions 不相容；不反驳 underlying conditional information，不证明无时间依赖/无 memory |
| 没有共同可估域或对照未定义 | common mask 缺失、source sign 类别缺失、block support/positive-scale 失败、source rank deficiency、target unit 未满足 expected records/anchors 等 | 所有 matched contrasts 均为 indeterminate/unsupported；不构成任一 directional pattern |

对任一已定义对照，分层 primary mean `≥0` 仅与该 finite-OLS held-out prediction 方向不相容，不是信息反证。无共同域、source sign 类别缺失、block support/positive-scale 失败、source rank deficiency、target unit 未满足 expected records/anchors 或各模型不可估时，按具体状态记为 indeterminate/unsupported，不把缺失比较转译成零效应。`ψ_F` exact-constant/near-constant 仅作描述，不改变 common mask、MSE 或上述边界；不要引入 near-constant cutoff。

## 数据、支持与数值契约（须与当前冻结实现一致）

- **输入与已暴露队列：**只用当前 configured processed float32 `Y[channel,frame]` 与 exact literal calcium-ID 行；不读 movies/raw pixels、不换信号、不增加预处理/填补。队列已暴露，不是盲法预注册。仍限定同 20 records、17 animals、19 animal×AN、source plan 中全部 65 anchors、80 record-neuron slots、260 episode-neuron slots、76 animal×AN×neuron slots 与 8 strata；不得从当前有限结果外推新 cohort。
- **固定几何：**仍按冻结 source plan 的 full-precision `f0/h` 运算和实际整数 frame bounds；P=`[0,3)`，guard=`[3,4)` 不使用，anchor `j=0…N−13` 的 H=`[4+j,7+j)`、C=`[7+j,10+j)`、F=`[10+j,13+j)`。单 anchor 内 blocks 不重叠；跨 anchor 共享帧只按既定嵌套 record/animal 权重处理，不能当成独立复制。禁止圆整时钟重建或边界 epsilon 调整。
- **状态映射：**P/H/C/F 各自按原 CARD 的 exact stored-float32 Fraction cycle means、frame centers、`Ũ_B` 及本 block affine-residual `s²_B` 计算 `ψ_B=Ũ_B/√s²_B`；无 prefix/跨块分母。缺 literal label、non-finite/incomplete support 或 `s²=0` 明确 unsupported，无 ε/imputation。`s_C=sign(Ũ_C)` 是 saturated one-hot 类别；target sign 不在 source category set 时模型全部 undefined。
- **label/时间限制：**F 的 `ψ_F` 只定义 continuous response；F normalizer 不进入 predictor/scaler，不是未来值 lookahead。`ψ_B` 是本地去趋势曲率/RMS 标量，不是完整 phase、幅度或 neural state。在实数变换模型 `Y'_t=a+b t+cY_t`、`c>0` 下该 map 代数不变；实际 float32 rounding/quantization 可能破坏精确不变性，量化仍是竞争解释，不能断言实际 pipeline 的全局 future dependence 被完全消除。未知非不变 filter/fill/QC temporal support、edge handling 与未实测物理 clock/input 仍限制结论，因此仅作 retrospective processed-observation 预测，不称 online/causal/physical stimulus forecast。
- **外层留出：**每个 target 为整只 physical animal 的 animal×AN×literal-neuron unit；该动物所有 AN 的 primary records 均从其 donor/context source rows 排除。Donors 限同 AN/neuron；source animal 必须拥有全部 expected matching-AN records 与 anchors 的完整 P/H/C/F 支持，缺一个即整只 donor 排除并保留原因。
- **Source weighting：**每 fold 同一组 source episodes 同时用于 B0/B1/B2/BH/B3。保持精确 `w[a,r,j]=1/(D·R_a·J_r)`，`D` 为 eligible donor animals，`R_a` 为该 animal expected matching-AN records，`J_r=N_r−12`。按 animal→record→anchor 先 exact Fraction 后转 float64；类别质量/donor 数只诊断，不设阈值。
- **Target weighting与 common domain：**保持每 unit episode exact weight `1/(R_u·J_r)`，anchor→record 嵌套平均，stratum 内 animal×AN×neuron unit 等权。Factorial 四模型使用一个共同 complete-estimable target mask；要求 unit 的全部 expected target records/anchors 均有完整 P/H/C/F、current sign 在 source 出现、B1/B2/BH/B3 都可满秩估计。B0 在同一 mask 上作为原 baseline 报告。mask 不因 score 选择或模型单独删减；complete-estimable 是计算状态，不等于科学支持。Target whole-unit ranges 仅在全部 expected target data 完整时报告，但这不是 model-estimability gate，也不得隐藏 partial blocks/status。
- **拟合：**同样的 source-only saturated sign categories、source-only 正 weighted-L2 列缩放（不中心化、不加 intercept、不改 span）、float64 weighted OLS。`τ=eps64·max(n,p)·σ_max(A)`，只有全部声明列满秩才求解；不改阈值、不用 ridge/minimum-norm/fallback。目标不用于 scaler/拟合；超 source range 仅标 extrapolation，不静默删除。
- **评分与报告：**同一 continuous `ψ_F` squared error；episode→record anchors 等权→unit records 等权→stratum 内 units 等权。输出固定 semantic IDs 的 block/episode/fold/record/unit/stratum rows、source/target ranges/leverage、exact weights、support/rank/status、每 stratum 的 `n/expected` 与所有四个主对照；空域统计为 null，不以 0 或 `all([])=true` 代替。无 p、CI、bootstrap、cross-stratum pooled score、global winner 或自动 scientific acceptance threshold。

## 结构与解释边界

Current cohort、数据源与历史方向/shape 结果均已暴露，所以此卡不是盲法预注册。有限 OLS held-out MSE 的改善只说明指定 processed-observation predictor 在该 complete-estimable domain 上的误差变化；非改善可能来自有限样本估计误差、线性族错设、source→target 分布变化，也不能证明底层条件信息不存在。此方案不识别因果增益、物理刺激控制、time-homogeneous Markov closure、semigroup、唯一 latent coordinate 或 memory mechanism。执行此卡前仍需独立 design/implementation review、Parent 对 frozen artifact 的单独 GO、metadata/code pin 与相应运行许可；本卡本身不允许任何新 Y 值提取或 score 计算。
