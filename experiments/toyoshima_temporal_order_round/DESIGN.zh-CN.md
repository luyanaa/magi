# Frozen-state temporal-order follow-up：三张新实验卡

**状态：拟合前冻结记录。** Card 1 已由 Parent 授权，实际拟合须等待 Parent 向 Producer 发出执行指令；Card 2/3 依序锁定到前一张完成并通过 formal technical review。本文与协议中的 status/authorization 是冻结时 snapshot；后续真实执行状态、receipt 和 ledger 另记，冻结字节不随运行更新。本轮设计阶段未进行新 fit/CV/λ 选择/特征提取。

## 0. 范围、来源与不可改写项

本轮是上一轮闭环中尚未执行问题的新操作化：**在冻结的非重叠 observable-state 与评分域上，区分有时间方向的状态更新，与稳定动物/记录特征、跨状态相关和噪声平均所能产生的预测。** 它不是 `toyoshima_predictive_state_round` 三张旧卡的重跑：旧卡分别是同一 `ψ_F` 任务的 ridge 估计器诊断、richer-C × H 对照、以及非重叠 state 的一步/两步 affine 预测。旧协议、输出、技术复核和科学正/负结果均只读；本轮不替换其结论。

新的三个互补问题按序执行：

1. **chronology-erased association predictor**：将每条记录内所有有序异状态配对放入一个完全对称的训练目标，询问其能否预测真实的下一状态；它是“丢弃索引顺序的关联预测器”，不是严格静态模型或“无动力学”生成模型。
2. **reverse-time source learning**：只把真实相邻转移反向作为 source 训练行，再用真实正向 held-animal 转移评分，检验预测是否依赖 source 学习方向。可逆真实动力学也可能正反向同样可预测。
3. **history averaging vs ordering**：在同一 100 个历史三元组上，比较只用当前态、用两个过去态的对称和、及用正交均值/差分的有序双输入；只预测 `S_{j+1}`，不做 h2、不计算目标记录均值。

三卡均是同一队列上的回顾性 processed-observation 预测诊断，不是独立生物复制、因果输入—响应控制律、新生物样本或 online forecasting。固定顺序为 `Card 1 → formal review 1 → Card 2 → formal review 2 → Card 3 → formal review 3`，恰好三次 formal technical review；无科学胜负 gate，三卡完成后再统一报告。没有统一科学 PASS 门槛。

## 1. 冻结输入、状态、折与覆盖

### 1.1 唯一状态与输入

只读取已接受的 `experiments/toyoshima_predictive_state_round/card3_state_cache.json`（SHA-256 `45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a`）和被复用的 Card 3 结果（SHA-256 `089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380`）。该缓存有 230 个 ready states，来自 65 条 present record×literal-neuron trace；每条状态仍是既有

`S_j = (ψ_{C,j}, z_cos,j, z_sin,j)`，

按 cycle 4 起的非重叠完整块 `[4+3j, 7+3j)` 构造。**三卡均复用缓存值与已有状态索引；不重新读取或拟合 raw signal、不重提 feature、不压缩中间缺失索引，也不更换窗口、频率或几何。** 所有组件的 source-standardized 坐标为 `Z=(S−μ)/σ`。
状态的 local raw-affine invariance 是每个 block 内对 raw signal 仿射变换的性质；它不保证状态序列的条件均值不随 j 漂移，也不消除共同记录进程、nonstationarity 或 time-varying state mean。卡 1/2 的任何顺序优势均须保留这些竞争解释。


### 1.2 source-only `μ,σ`

沿用旧 Card 3 的 distinct-state-block moment 定义。对每个 outer/inner source fold 与当前 AN×literal-neuron stratum，先依本卡固定 row mask 确定 eligible records：一个 eligible record 必须是 available present record-neuron trace，且按原始 state index 至少形成一个完整的本卡 pair/triple row；不跨缺失 index 桥接。`D_s` = 至少有一条 eligible record 的 donor physical animals 数；`R_a` = donor `a` 在该 stratum 中 eligible available present record-neuron traces 数，**不含 expected-but-missing label repeats**。`D_s/R_a` 只由当前 source fold donor/eligible rows 决定，inner split 重新计算。每 donor 等权、donor 内每个 eligible record 等权、record 内 distinct eligible state blocks 等权；加权 population moments 用 `ddof=0`，scale 为标准差。一个 state 即使进入多个 pair/triple 也只进 moment 一次。outer moments 只由 outer donors 算；每个 inner-CV split 只由 inner-training donors 重算。held-out animal 的统计量不进入，亦不使用目标均值校准、epsilon、插补或删掉零尺度分量；任一 component scale 无效即保留 unsupported/unknown，不换归一化方式。

这批数据的 65 条 present traces 均有至少 3 个 ready states，并且每条都进入 h1 与 triple 支持；故三卡在当前队列的 eligible state-block domain 相同，都是 eligible available present source records 中所有 distinct states，与旧 Card 3 的 distinct-block 域一致。对任意 fold，missing expected repeats 不进 `R_a`；若 donor 没有任何 eligible available present record，则不进 `D_s`。内层 moments 必须按 inner-training donors/records/blocks 重算，不能直接搬用 outer 数值。

### 1.3 Cohort、outer folds 和缺失

- 20 records、每条 6000 帧；17 physical animals、19 animal×AN units、8 个 AN×literal-neuron strata。
- 保留 80 record×literal-neuron slots：65 present、15 `missing_label`；保留 76 animal×AN×neuron slots：预期 63 个有 present record、13 个 `unsupported_no_present_record`；全部 17 个 animal slots 不删。
- 每个 outer target 是一个 physical animal；该动物的所有记录/所有 AN 都必须从对应 same-AN × same-literal-neuron source donors 中排除。donor/source membership 继续遵守已冻结 source plan；frame、state、pair、triple、record 均不作独立生物样本。
- 原 available-record 域原样保留，包括 animal 23 / AN0 / ASER 的 record 23 可用而 expected record 24 为 `missing_label`；record 24 不补零、不作为 pair/triple、不因此删除 record 23 或 unit。
- 各卡若某 record/unit/fold 出现不可估，输出该固定 slot 与准确 reason。不得为获得配对分数而按 outcome 删 animal、record、stratum、窗口或 feature；只对已定义值形成 paired contrast，并同时报告其固定 slot coverage 与 unknown/unsupported。不可将 unknown 当零；不能把缩小后的 mask 伪称完整队列结果。
- **实现 smoke 固定 target（非科学结果）**：仅对 metadata 指定的 physical animal IDs `[1, 15, 17, 23]` 走 smoke target folds，覆盖两个 AN、一个动物多个 AN、以及 animal 23 partial repeats。每个 smoke fold 的 donor 仍是该 AN×neuron stratum 中除目标动物外的完整 eligible source pool，不限为这四只 smoke animals。Smoke 只核查实现接线/序列化，不是科学结果，不进入 full 汇总或模型选择。

### 1.4 相同评分与汇总

所有主要模型损失均为三个同一 source-standardized state components 的等权平均平方误差：

`MSE3 = (1/3) * Σ_{k=1..3}(Z_target,k − Z_pred,k)^2`。

在 target trace 内对本卡的 target rows 等权平均；记录在同 unit 内等权，unit 在 AN 内等权，AN 在 animal 内等权，最后以 **17 physical-animal 等权均值为主要汇总**。逐 animal、unit 和 8 strata 数值及 coverage 用于展示异质性；中位数/多数动物/单层不作 veto，也不要求所有动物或 stratum 同胜。报告实际 `scored/17`、固定 unit/record/missing 状态与各 paired contrast 的共同可比数量。

不作 p 值、置信区间、bootstrap、等效性检验或正式 permutation significance test；不把 rows/transitions 当 N；没有结果驱动的科学验收阈值。

## 2. 固定的 ridge 与 λ 估计对象

三卡使用相同固定 λ 网格 `{1e-4, 1e-3, 1e-2, 1e-1, 1, 10}`，相同 physical-animal source-only inner LOAO 原则，精确并列时选较大 λ；不扩网格、不按模型外 held-out 结果调参、不改输出尺度。

**预先选定 own-λ（每个冻结的 predictor family 各自 source-only 选择）的 estimand。** 在每个 outer fold 内，对该模型按上述固定 grid 做 inner leave-one-source-animal-out；每个 inner split 只从 inner-training donor 重建训练 rows、source weights 和 `μσ`；在 validation animal 上按该卡完全相同的 forward target rows / hierarchy 评分；validation animals 等权，CV loss 最小者的 λ 用于 outer refit。此政策估计每个预先列定模型家族在固定 source-only 调参规则下的 held-animal 风险，**不是 common-λ 固定惩罚下的单参数/特征因果消融**。所有模型使用同一 grid、CV 分组、loss、support 规则；不看新卡的 outer outcome 才决定 common-vs-own。

若某模型任一 λ 无法在完整预定 inner validation animals 上得到定义的 loss，则该模型 outer fold 为 `tuning_unsupported`；不从有定义的动物/λ 中挑最好者、不回退到别的模型的 λ、不用 outcome 选择备用项。Outer fit 失败亦保留为 unknown/unsupported。

Card 1/2 的 forward `T1` 参考直接复用已接受 Card 3 中同 h1 mask 的模型/λ/predictions/loss，不重拟合、不改变旧输出。Card 3 的 current-only 必须在 `j≥1` triple rows 上重新 CV/refit；禁止把旧全 h1 的 `T1` 预测直接拿来与 triple-only 模型比较。

## 3. 卡 1 — chronology-erased association predictor

### 3.1 问题、模型与确切 pair objective

问题：只在模型 fit 的 row-pair objective 中消除记录时间索引后（E 的 source rows 使用完整对称 all-pairs），而 own-λ 仍由 source validation 的 forward h1 风险选择，E 能否预测真实 forward h1 targets，并与已接受的 chronological `T1` 相比？这测试的是**pairing/objective chronology erasure**，不是整个 learning procedure 从未使用时间顺序。

对 trace `r` 中 `L_r` 个完整缓存状态，导出所有有序异状态 pairs `(i,k), i≠k`；每个 pair 的训练输入/输出为 `(Z_i,Z_k)`，拟合

`E(Z_i)=b_E+A_E Z_i`，

目标 `Σ_pair w_pair ||Z_k−(b_E+A_E Z_i)||² + λ||A_E||²_F`，`b_E` 不罚。此模型名称固定为 **chronology-erased association predictor**，避免称作纯静态模型或无动力学 control。

权重必须精确：在每个当前 stratum/fold，`D_s` 是至少有一条本卡 eligible available present record 的 donor animal 数，`R_a` 是 donor 的 eligible available present record-neuron trace 数；两者均不按 expected-but-missing repeats 计数。每条 source record 总权重 `1/(D_s R_a)`，record 内 pair 权重为 `1/[L_r(L_r−1)]`。故

`w_pair = 1/(D_s R_a L_r(L_r−1))`。

若 source 记录缺 label/状态，则没有该记录 pair rows；该 expected-but-missing record 不进 `R_a`，不补零、不摊薄同一 donor 其他 available present record 的权重。例：animal 23 / AN0 / ASER 的 record 23 仍是一个 eligible present record；missing record 24 不进 `R_23`，因此 record 23 保有其 `1/(D_s R_23)` 的记录总权重。对每记录 pair loss 的均值，该目标**恰好等于**对该记录做均匀随机排列时，相邻 `L_r−1` 个有向邻接损失之平均的期望；这是完整 pair enumeration 的期望目标，不是随机打乱估计或 strict null/permutation test。E 的 fit pairing 对每条记录的时间索引对称化，但其 own-λ 仍按 validation animal 的 forward h1 loss 选择；**整个学习流程并非 chronology-free**。input/output 加权 state marginals 相同，旧 source distinct-block `μσ` 下未罚截距 `b_E` 预期数值近零，只作 throwaway/invariant 核对，无科学阈值/PASS。E≈T1 不能证明 chronology 整体不需要；本卡只比较 pair-fit objective 的 chronology erasure 与 forward validation 选择，且 E 仍混合原序列 lag、共同 record 进程、测量特征与潜在 dynamics。

### 3.2 数据计数、评分与对照

已冻结缓存的预期导出 pair 行数为

- `L=3`: `36×3×2=216`；
- `L=4`: `26×4×3=312`；
- `L=6`: `3×6×5=90`；
- 合计 `618` 行。

这 618 是跨 65 条 trace 的导出 pair 数量，**不是独立 N 或统计样本量**；同一状态重复进入许多 pair，且记录嵌套于 animal。

**主要配对 contrast**：outer held-out animal 的真实有序 h1 rows `Z_j→Z_{j+1}` 上，比较 E 与已接受的 forward `T1`；两者在同一 165 个 h1 target transitions、unit/record/animal mask、component scale 与 folds 上评分。卡 1/2 固定复用旧 Card 3 的 forward `T1`、persistence、source-target-mean references/predictions/losses，不重拟合这些参考；报告 E 与这些固定 references 的同 mask 对照。E 的 all-pairs rows 只定义训练 objective 与 invariant 检查；**不计算/报告可选的 held-out all-pairs secondary score**。所有 76 slots/status 保留。

### 3.3 可证伪解释分支与边界

- 若 E 在同一 forward h1 target mask 上的动物等权均值 loss 不高于 T1，这只说明“all-pairs chronology-erased fit objective + forward-validation-selected own λ”在该正向 held-out task 可预测；不能说整个 learning procedure 从未用 chronology，也不能证明彻底不需要 chronology。E 的 objective 仍混合原序列的多种 lag、共同 record 进程、状态相关、测量特征与潜在 dynamics；不证明静态个体 trait 已被识别。
- 若 T1 的动物等权均值 loss 更低，结果与 forward chronology 在此固定任务/模型家族有额外预测价值相容；它仍可能反映共同 record process、nonstationary state-mean drift、采集/测量漂移、输入混杂或有限估计误差。状态对每个局部 raw affine 变换的不变性不等于消除了跨时间 state mean drift；不证明控制律、因果状态更新或稳态 Markov dynamics。
- 所有 618 pair 的重叠、均值很小的 `b_E`、动物/stratum 异质性都按上述边界报告；不从任一结果推断“没有 dynamics”。

## 4. 卡 2 — reverse-time source learning → forward held-animal scoring

### 4.1 问题、模型与方向

问题：一个只在 source animal 的相邻真实转移上学到反向 mapping 的 affine predictor，能否预测 held-out animal 的真实 forward 下一态？这比卡 1 的所有 lag 混合更直接检验**学习方向特异性**，但反向 map 不是严格 no-dynamics control。

对每条 source trace 的每个 forward h1 pair `(Z_j,Z_{j+1})`，构造 reverse source row `X=Z_{j+1}, Y=Z_j`，拟合 `R(Z_{j+1})=b_R+A_R Z_{j+1}` 预测 `Z_j`。保留全部 h1 rows 的原权重 `1/(D_s R_a J_r)`，`J_r=L_r−1`；每 source record 总权重 `1/(D_s R_a)`，record 内转移等权。不反转 target 时间标签、不交换 animal、不改变 normalization。

### 4.2 评分与结果解释

λ 的 inner CV 对 reverse source rows 拟合，但在 validation animal 上按**forward** `Z_j→Z_{j+1}` targets 选择；outer 也只在实际 held-out forward h1 rows 上评分。主 paired comparison 是 R 与重用的 forward `T1`；另外固定复用旧 Card 3 的 persistence 与 source-target-mean references/predictions/losses。所有 models 在同一 165-row target mask、component scale、hierarchy 和 outer animals 上评分；不重拟合这些 references，也不加 full-pair secondary score。h1 完整缓存共 165 个 forward transitions；该计数不是独立 N。

- 若 forward `T1` 的动物等权均值 loss 低于 R，与该数据的预测结果具有 orientation-specific advantage 相容；也可能由共同 record process、nonstationary state-mean drift、采集/测量漂移或有限 source 估计产生。局部 raw affine invariance 不消除跨时间 state mean drift；不能升级为因果时间箭头或生物控制律。
- 若 R 同样或更好，结论仅是该反向 source estimator 能转运到 forward scoring，或没有观察到此 family 的 forward-specific advantage。真实可逆过程（例如 reversible OU）的正反条件动力学可相同，因此绝不能写作“无动力学”或“没有真实时间更新”。非平稳、动物/记录差异、噪声和有限 donor 估计同样可影响方向差。

## 5. 卡 3 — 当前态 vs 两个过去态的对称平均与有序差分

### 5.1 固定 triple mask 与 targets

只取 `j≥1` 且完整存在的三元组 `(S_{j-1}, S_j, S_{j+1})`。对全部三个 family，**预测目标一律是 `Z_{j+1}`**，target row 是 triple 中的 next state；current-only 输入是 `Z_j`。不做 h2，因为这会缩小 L3 traces 支持；不算 full-record/future record mean，不用 held-out target 数据 calibration，也不把 current-only 外套回旧全 h1 `T1`。

预期 triple 计数由冻结 trace 长度直接给出：`36×(3−2)+26×(4−2)+3×(6−2)=36+52+12=100` 个 rows；仍覆盖全部 65 present traces、63 有 present records 的 unit、17 animals、8 strata。100 是导出 target/source row count，不是独立 N。same-mask h1 current-only map 也必须在这 100 rows 上做自己的 source-animal CV 与 refit。

每条 source record total weight `1/(D_s R_a)`，record 内每 triple `1/T_r`，`T_r=L_r−2`，即 `w_triple=1/(D_s R_a T_r)`；`D_s/R_a` 遵守 §1.2 的 eligible available present 定义，不计 missing repeats。Target 同样先 record 内 triple 等权，再按 §1.4 hierarchy 汇总。**必须**在同一 100 个 triple target rows 上报告 persistence `Ẑ_{j+1}=Z_j` 与 source-only triple-target-mean baseline；后者只从 source triple targets 按相同权重求得，绝不从 held-out/future record 求均值，不引入新超参或输入。C/M/O 也全部在这相同 mask 上评分；旧 165-row h1 `T1` 不是 triple-mask 的 C，也不得作为 C/reference 替代。

### 5.2 冻结的输入坐标与三个 models

令 `z_j` 表示 source-standardized `Z_j`。

- **Current-only C**：输入 `z_j`，affine map 预测 `z_{j+1}`。
- **Unordered two-past mean M**：输入 `m_j=(z_j+z_{j-1})/√2`，affine map 预测 `z_{j+1}`。它是对 past-state 交换对称的规范化和（与算术平均仅差常数），不能区分哪一个更晚；分母 `√2` 按预定正交几何，不改成 `1/2`。
- **Ordered mean/difference O**：输入 `[m_j,d_j]`，其中 `d_j=(z_j−z_{j-1})/√2`，affine map 预测 `z_{j+1}`。六维变换
  
  `[z_j;z_{j-1}] ↦ [(z_j+z_{j-1})/√2;(z_j−z_{j-1})/√2]`
  
  是正交变换；不再逐列缩放/中心化，因此只罚六维 slope 的 Frobenius norm，与原始有序双 state 输入上的 L2 penalty 几何完全相同。M 是 O 中差分系数为 0 的对称子模型。所有 maps 的 intercept 不罚；三维 output 为同一 source-standardized next state。
实现边界：已接受的通用 affine ridge helper 的输入维度是 3；O 的 `[m,d]` 是 6 维，producer 需要在新目录提供同一目标/罚项的局部 6-input × 3-output ridge solver（intercept 不罚、六个 slope 全罚）。不得把 6 维压成 3 维、改用别的 estimator/正则几何，或修改旧 core。

所有三个 predictor family 都按 §2 own-λ source-only 规则独立选 λ；不依据 outer result 选择 common 或 own。故结果是三种预定 family 的 own-CV risk contrast，不是固定 λ 下差分系数显著性/因果检验。

### 5.3 解释分支与边界

- 预定 paired contrasts 为动物等权 `Δ_OC = L_O−L_C` 和 `Δ_OM = L_O−L_M`；两者都在同一 triple target mask 上计算，负值表示 O loss 更低。只有当 **两项组均值都小于 0** 时，才描述为“此操作化下，有序历史 predictor 在 mean 上同时优于 current-only 与 unordered averaging”的预测增量；仍不是因果或机制 PASS。
- 若 `Δ_OM<0` 但 `Δ_OC≥0`，O 相对 unordered M 的优势只说明区分哪个 past block 是 current 有用；它没有超越 current-only，不能称额外 history gain。
- 若 `Δ_OC<0` 但 `Δ_OM≥0`，双历史输入优于 current-only 的收益可由两块对称汇总/去噪解释；不支持差分带来的 order-specific increment。
- M 的 animal-equal mean loss 低于 C：与两次 past observations 的对称汇总/去噪或旧态信息增加预测相容；因为 M 不知道两个输入的顺序，不构成时间方向证据。O 与 C/M 的对比仍按前述双 contrast 分支判读。
- 额外 state context 未同时优于 current 和 unordered averaging，或 contrasts 方向异质：表示未满足此固定操作化下有序历史预测增量的描述条件；有限样本、正则化和 family own-λ tuning 仍是可能解释；不把该结果升级为“无记忆/已充分 Markov”。
- 各 contrast 均为 animal-equal mean 与其 paired coverage 的描述；不设多数动物、median、每层或每动物全胜门槛，不做事后子群或窗口搜寻。

## 6. 三卡共同失败处理、停止规则与最终报告

| 观察到的情况 | 允许更新 | 不允许升级为 |
|---|---|---|
| E 与 T1 接近，或 E 更好 | chronology-erased association family 可提供 forward prediction；顺序是否必要仍未识别 | 纯静态 latent trait、无 dynamics、Markov/causality |
| T1 优于 E 或 R | 此固定 forward family 在同 cohort 的 held-animal mean risk 较低；共同 record process、nonstationarity/drift 仍竞争 | 生物时间箭头、控制律、已排除静态/测量/漂移 |
| Reverse R 转到 forward h1 | 反向训练 estimator 可转运；方向特异优势有限；可逆 dynamics 仍可能 | “无动力学” |
| M 优于 C | 两个 past state 的对称汇总可能改善该任务 | ordered update 或 intrinsic memory |
| `Δ_OM<0` 但 `Δ_OC≥0` | 顺序/当前身份相对对称 M 有用，但 O 未超 current-only | 额外 history gain |
| `Δ_OC<0` 但 `Δ_OM≥0` | 两态输入的收益可由 unordered averaging/denoising 解释 | order-specific increment |
| `Δ_OC<0` 且 `Δ_OM<0` | 该操作化下 O 的组均值预测 loss 同时低于 current 与 unordered mean | 因果 dynamics、机制 PASS、各动物/层全胜 |
| 所有对照无增量、均值方向异质或模型 unsupported | 如实报告该固定 family/支持域的风险、coverage 和不确定性 | 通过改 mask、改 λ、择 animal/stratum/窗口来“救回”结果 |

固定 slot 不支持、inner CV 缺失、fit/normalizer numerical failure 均逐原因输出；不压缩序列索引、不将 unsupported 当零、不补 missing labels、不换模型兜底。不得重跑旧三卡充数，不用新结果改旧方向/旧 positive-negative；不加 basis、lag、window、频率、非线性菜单或 outcome-dependent cutoffs。三卡的 rows 只用来组成各记录的风险平均；动物才是总体汇总单位。所有统计与科学判断均限定于这个已处理 cohort。

## 7. 可复核的本地证据边界

设计输入/旧结果绑定：

- `experiments/toyoshima_predictive_state_round/protocol.json` — SHA-256 `dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb`；
- `experiments/toyoshima_predictive_state_round/card3_results.json` — SHA-256 `089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380`；
- `experiments/toyoshima_predictive_state_round/card3_state_cache.json` — SHA-256 `45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a`；
- `experiments/toyoshima_temporal_order_round/preflight.json` 记录 40/40 source pins 与 label binding、230/230 ready states、65/65 present trace、固定 fold/coverage 与复用 API 检查；preflight 声明没有新 fit/CV/outcome sensitivity，blocker 为空。

本设计没有外部文献依赖；不从 repo 中未核查的来源补写科学引用。