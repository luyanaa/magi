# 三周期方向的时间一致性比较

## 阶段与问题

**状态：** 方案与实现待独立设计/代码审查及负责人 GO；本文件不代表盲法预注册、独立复现或科研接受。本队列与方向结果已暴露。本阶段只冻结分析定义并准备可复核实现；GO 前不得计算本方案的三重联合、转移核、预测或分数。

问题：对既有三周期方向符号，在相同留动物、同 AN 与 literal neuron 的 source animals 下，早/晚四周期转移、八周期直接转移及其按定义组合，在可观测三类别状态上有何估计差异，其目标预测分数如何相较于适当同目标预测？这是回顾性、同队列的描述/预测一致性比较；不是因果检验、充分性证明、物理动力学辨识或外部验证。

输入仅为已审计且不可变的方向实验 `results.json` 中 `feature_rows`，及其配对结果 schema、最终 source identity receipt 与独立审计 receipt 的固定字节摘要。沿用其既有 processed-Y 来源与审计结论；本阶段不重验来源 Y，不读 `.npy`、影像、movie 或新采集数据，也不重新运行历史方向分析。新分析使用原 feature rows 的 exact U/sign，不使用旧预测拟合或旧结果的 score 作为新估计。

## 冻结状态与配对

将 `g` 仅作为内部配对来源：

- `S0`：`g=5` 的过去块 `[N-11,N-8)`；
- `S1`：`g=1` 的过去块 `[N-7,N-4)`；
- `S2`：两者共享的未来块 `[N-3,N)`。

两次状态起点推进各为 4 个名义周期，故 S0→S2 总计推进 8 个名义周期。

三状态是既有协议定义的方向符号，类别顺序始终 `[-1,0,+1]`；共享的 `F` exact U/sign 与支持边界在两个 gap 间必须一致。必须检查输入完整性、共享 F、exact U 与 sign 一致性。新实验分别分析 8 个 strata：`AN × literal neuron`（ASEL、ASER、BAGL、BAGR）；这些 strata 不具统计独立性，动物与记录来源在各层间重叠。不按 gap 再分层，不跨 AN/neuron 汇总为科学单位。队列与既有分析相同：20 条记录、17 只动物、19 个 animal×AN 单位；`g=1/5` 仅用于内部对齐状态时钟，不丢弃 AN/neuron 分层、不池化算子。固定动物分母 AN0=11、AN1=8；保留 76 个 animal×AN×neuron 单位槽和 80 个 record×neuron 三状态行。预期 65 supported、15 missing triple rows、62 complete eligible target units、14 unsupported units只是输入来源所示的预期状态，不是筛选或成功门槛；所有运行应报告实际状态。

一个 triple 只有 S0、S1、S2 三块均受支持才可进入 target score 或 donor joint。目标动物的所有记录（跨 AN）都从其 source pool 排除。Donor 仅来自匹配 AN、neuron；每个 donor animal 的该 AN 全部预期 repeats 必须完整支持三个状态，否则整只 donor 排除。对 D 个合格 donor、donor j 的 k 个预期 repeats，每记录权重为 `1/(D*k)`，整只动物总权重相等。目标分数先逐记录计算，再对完整预期 repeats 等权平均；不可把 repeats 当独立 target unit。

## 联合质量、核与复合规则

对每个目标 animal×AN×neuron fold，从同一 donor 权重估计精确三维联合质量 `J(i,j,k)=P(S0=i,S1=j,S2=k)` 和边际 `q0,q1,q2`。以行随机矩阵定义 `K01=P(S1|S0)`、`K12=P(S2|S1)`、`K02=P(S2|S0)`。零条件质量的行保持未定义，不填值、不平滑、不并类；全三类 kernel 不得称为完整识别。精确 `Fraction` 字符串为权威值，另存有限数值 cross-check。

复合按时间先后行向量规则 `AB(i,k)=Σ_j A(i,j)B(j,k)`。若 A→B 某中间路径质量精确为零，该路径贡献零，即使 B(j) 未定义；若任何正质量路径进入 B 的未定义行，整行结果必须为 `undefined_path` 并列明原因，不丢弃该路径、不对剩余路径重归一化。复合核为 `K01K12`；齐次方核必须是锚定在较晚窗口的 `K12²`，不得换成 pooled/early kernel 或结果择优算子。

对复合核查询时，起始类别对应的第一步行未定义（`undefined_input_row`）记为 `undefined_source_category`；只有第一步行定义且正路径质量到达未定义后继行时才记为 `undefined_path`。

所有三个矩阵诊断均 REQUIRED：

1. 时间齐次性候选 `K01` vs `K12`；目标查询状态 `h=S1`。
2. Chapman–Kolmogorov 必要一致性 `K01K12` vs `K02`；目标查询状态 `c=S0`。
3. 齐次方核 `K12²` vs `K02`；目标查询状态 `s=S0`。

为每项保存所有类别行的 source rowwise TV（仅两行都定义时为数值，否则保留 undefined 状态/原因），并在每个 target record 保存实际 h/c/s 查询行 TV。TV=`1/2 Σ|p−q|`，exact rational 权威。先在每个 target record 按其真实查询状态计算 TV，再对同一完整 expected-repeat unit 求均值；禁止先平均预测概率向量再计算 TV（会掩盖记录间差异）。每个 contrast 的 unit TV 中位数/范围只在该 contrast 的完整 paired-forecast mask 上汇总。full source row-TV 是核诊断，不是单位成绩。TV=0 只说明估计行相等，不是科学接受。不得把三个类别行均有数据当作“已识别完整 kernel”。

同一 donor 权重下，`q0 K01 K12 = q2 = q0 K02` 是估计构造带来的边际恒等式，即使齐次 Markov/closure 假设不成立也会成立；需保留 exact 检查并明确标为自动代数恒等式，而非一致性证据或单独结果。

## 预测与评分

逐 target record 生成：

- `early_direct=K01(S0)→S1`，与 `middle_prior=q1→S1` 同目标；
- `late_direct=K12(S1)→S2`，与 `future_prior=q2→S2` 同目标；
- `early_on_late=K01(S1)→S2`；
- `long_direct=K02(S0)→S2`，与 `future_prior` 同目标；
- `stage_composed=(K01K12)(S0)→S2`；
- `late_squared=(K12²)(S0)→S2`。

`stage_composed` 和 `late_squared` 的 target forecast 只能使用 target S0 与 source matrices；禁止读取 target S1。实际 target S1 只可用于 `early_on_late`、`late_direct` 及 S1 的 early calibration/score。记录级三类 Brier 为类别平方误差之和，不除以 3；精确值与 float cross-check 并存。

预先固定六个同目标配对差（负值代表左项 Brier 较低）：

- primary: `time_transport = BS(early_on_late)−BS(late_direct)`（相同 S1 信息/S2 target）；`stage_composition = BS(stage_composed)−BS(long_direct)`（S0/S2）；`late_square = BS(late_squared)−BS(long_direct)`（S0/S2）。
- secondary calibration anchors only: `early_anchor = BS(early_direct)−BS(middle_prior)`（S1）；`late_anchor = BS(late_direct)−BS(future_prior)`（S2）；`long_anchor = BS(long_direct)−BS(future_prior)`（S2）。不跨 target 比较 Brier。

每个预测分数分别保留；某个 unit contrast 仅当所有预期 repeats 都支持且该 contrast 两预测均在每个 repeat 定义时可计算。各 contrast 有自己的 paired mask。不得因一项 baseline 缺失删除其它可定义的分数。固定分母及每状态计数必须报告；逐 unit 在配对 mask 内计算 repeat 平均、再汇报 delta 中位数/范围/sign counts 以及该 mask 上两项 absolute score 的中位数/范围。Smoke 保留完整固定槽，以 `not_requested_smoke` 标注未请求单位；目标为动物 1、15、17、23 的所有 AN/repeats，donor pool 始终完整。Full 为全部 76 slots、80 rows、8 strata。

## 解释边界与禁止事项

时间齐次 `K01=K12` 与 CK/Markov 可观测闭合不是同一主张；`K02=K01K12` 是在相应可观测 Markov 假设下的必要条件，不是充分条件。small TV 不是接受证据；任何有限估计差异（无论大小）也不是自动拒绝。仅当**显式列出的完整受支持 target-unit domain**（每个单位的所有预期 repeats 均有完整 S0/S1/S2）非空、其所有预期记录的实际 S2 恒定、且该 domain 内每个 unit 的 future-prior loss 均已定义并精确为零时，才标记 `observed_late_ceiling`。不要求该 domain 覆盖全部固定 11/8 单位；domain 外缺失/不支持的固定槽必须计数并列 ID 为 unknown（例如 7/8 可描述为 7 个单位上的 observed ceiling、另 1 个仍 unknown），不得静默丢弃 domain 内 prior undefined 的单位。分别报告每 fold 的 source-future 支持类别数/单类别状态、所有 requested target 的 S2 类别数与覆盖、diagnostic domain IDs 及其 S2 类别数/覆盖、future-prior loss defined n/all-zero 状态。source q2 单类别可使核/方核比较代数上平凡，即使 held-out rare target class 的 Brier=2；这是与 observed zero-loss ceiling 不同的 source-composition degeneracy，不是 target ceiling。不得输出 global scientific pass flag。竞争解释包括有限估计与类别支持、动物/重复混合、背景差异、未知既有 QC/filter/fill 以及状态压缩；Y 的历史处理未重验。

与旧 gap1/gap5 核、预测或分数比较只允许在 donor 与 target 支持集合完全相同时进行；三态完整性可能改变两侧 mask。审计若不能建立完全相同的 donor AND target support，必须报告不可比，不能强求相等或解释差异。

边界例（数学说明，不是新数据/实验）：令独立均匀二元 `S0,S1` 且 `S2=S0 XOR S1`。此时估计式中的 `K01=K12`、`K02=K01K12=K12²` 都可成立，但给定 `S1` 后 `S2` 仍依赖 `S0`。所以有限状态核相等/分数相同不能单独证明可观测 Markov 性或状态充分。

禁止 p 值、bootstrap、置信区间、置换、跨 strata pooled science score、全局赢家、统计阈值自动接受、global scientific pass flag、其它 feature/model variants、新信号读取或外部复现措辞。不得把边际恒等式、TV=0、forecast win、矩阵有限差异、source-singleton 或 zero-loss ceiling 单独解释为机制、充分性、闭合或反证。

## 门禁与实现

最终 code-bound input receipt 只能在独立设计/代码审查修订全部完成后生成（须显式 `--reviewed`），且须先于任何三态联合或分数统计。每个 smoke/full phase 均须逐字节验证冻结 input digests 同时匹配协议与 final receipt，并确认当前 CLI、schema、CARD、tests hashes 与 final receipt 一致；不得选择旧 receipt 或覆盖输出。所有 scored phase 需要明确 `--go`；执行与人工审批分开。阶段一不计算新统计。