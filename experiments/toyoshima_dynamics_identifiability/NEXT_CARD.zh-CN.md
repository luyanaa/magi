# 下一张卡：三周期仿射不变方向对比

## 状态与目标

**设计卡，未执行。** 本卡仅规划一次基于既有 processed Y 的锁定分析，不读取新信号值、不计算任何 contrast/sign/预测或分数；不得在本卡执行拟合或运行新的神经模型。当前 20 条记录、17 只动物、19 个 animal×AN 单位此前已暴露，故这是对同一队列的批判性再分析，不是盲法验证或独立复现。只可用 `toyoshima_observable_state/source_manifest.json` 指定的现存 `calcium/{id}.npy` 与逐行 literal `calcium_ids/{id}.txt`，不读 movies/raw YFP/CFP、不新采集、不复用旧 E5 Y 或 canonical-channel 标记。

**单一问题：** 在每个已存在 literal neuron、AN、间隔层内，过去三周期对比的方向是否能在留动物外预测最后三周期对比的方向，并在同一目标上优于仅由 source animals 估得、完全不看目标过去方向的未来符号先验？这是 processed-signal 方向的预测运输比较；不是干预效应、因果控制增益、充分状态或唯一动力学算子检验。

## 冻结的周期与方向定义

对每条记录，用冻结元数据定义
\[
N=\left\lfloor\frac{6000-f_0}{2h}\right\rfloor,\quad b(k)=\lfloor f_0+2kh\rfloor,
\]
其中 \(f_0\)、半周期帧数 \(h\) 取自 `window_plan.json` 的全精度字段，周期 \(k\) 的零起始半开帧支持为 \([b(k),b(k+1))\)。分别对名义间隔 \(g\in\{1,5\}\) 定义
\[
P=[N-6-g,N-3-g),\quad G=[N-3-g,N-3),\quad F=[N-3,N).
\]
`P` 是三个过去完整周期，`G` 是恰为 \(g\) 个未使用周期的间隔，`F` 是截至最后完整周期的三个目标周期。主队列实际 \(N\ge13\)，故最早起点 \(N-6-g\ge2\)（\(g=5\) 时下界为 2）；不得再加任意 warm-up=4 门槛。不同窗口不得重叠，`G` 不用于任何对比。

每个三周期块的完整周期帧界为 \([l_i,u_i)\)，周期均值的帧中心使用**同一支持集**的精确均值索引
\[
c_i=(l_i+u_i-1)/2.
\]
本卡要求每个周期的每一帧 stored-Y 值均为 finite；任何一周期有缺失/非有限值则该记录在该 literal-neuron×AN×gap 单元不支持，不以名义周期中心代替有限值中心、不补值、不滤波。故这里的 \(c_i\) 与真正计算均值的支持完全一致。

预先固定前向二阶除差方向（系数是元数据有理数）：
\[
B=(c_3-c_2,\ c_1-c_3,\ c_2-c_1),\qquad
U=\sum_{i=1}^3 B_i\bar Y_i=\sum_{i=1}^3\frac{B_i}{n_i}\sum_{t=l_i}^{u_i-1}Y_t,\quad n_i=u_i-l_i.
\]
令 \(d_{12}=c_2-c_1>0,\ d_{23}=c_3-c_2>0\)，则 \(U=d_{12}d_{23}\left[(\bar Y_3-\bar Y_2)/d_{23}-(\bar Y_2-\bar Y_1)/d_{12}\right]\)。所以 `+1` 明确表示“后段斜率 − 前段斜率 > 0”，`−1` 表示其 < 0，`0` 仅表示 stored 向量上的精确代数平局；不把该符号混称为未定义方向的“上/下”。\(\sum B_i=\sum B_ic_i=0\)，故实数信号上的 \(U\) 精确消除任意常数与线性时间项；对正全局标准差也保留符号。未知上游 filter/fill/QC/非线性处理与 float32 存储量化不被撤销，近零的预量化对比可能因量化改变；精确 \(U=0\) 不等价于生物学“平坦”。

**支持与符号数值规则：** 每个过去、目标的三个完整周期都必须各自全 finite，且均值只用这三个周期的全帧。符号直接由未归一化的 \(U\) 决定，不使用正范数或数据相关容差：将 stored float32 \(Y_t\) 转为精确的 binary rational（Python 中 `Fraction.from_float(float(Y_t))` 无损），以元数据的有理 \(B_i\) 和整数 \(n_i\) 对 \(U\) 做有理数精确求和；\(U>0\) 记 \(+1\)、\(U<0\) 记 \(-1\)、且仅当精确 \(U=0\) 记 0。此精确零是存储向量的代数性质，不是阈值或“真实生物信号平坦”的结论。标签严格匹配四个 literal 名称 `ASEL, ASER, BAGL, BAGR`；缺标签保留为 `missing_label`，不别名映射。

## 留动物比较与固定分母

单独分析 16 个 strata：`AN × literal neuron × g`（AN0/AN1、四个标签、两个间隔）；任何汇总都不跨 strata 合并。对每个目标 animal×AN 单位，把该动物所有 primary20 记录（包括其跨 AN 记录）从该 fold 的 source pool 全部排除。AN0/AN1 的目标分母始终分别列出 11/8 个既定 animal×AN 单位；每个 strata 都保留每个目标单位的一行，缺标签、finite-support 失败、空 source pool、未定义类别均以各自状态列示，绝不静默删单位。若目标单位有重复记录，只有其全部预期记录均有 literal 标签且 P、F 六个周期都满足支持规则时才产生该单位的成对结果。

同一 fold 的 donors 仅来自同 AN 且具有完全相同 literal neuron 与 gap 的其它 animal×AN 单位。source animal 的全部预期重复记录必须都支持 P、F 才纳入；不完整重复整只 source animal 排除。若有 \(D\) 个合格 source animals、source animal \(j\) 有 \(k_j\) 条记录，则每条记录权重固定为 \(1/(Dk_j)\)，每只动物总权重相同。baseline 与 conditional predictor 使用完全相同 donor pool 和权重；目标动物按其内部记录等权平均，animal×AN 单位不因重复数增加总体权重。

类别全集固定 \(\mathcal C=\{-1,0,+1\}\)。source-only prior 为
\[
p_0(f)=\frac{\sum_{j,r}w_{jr}\,1[F_{jr}=f]}{\sum_{j,r}w_{jr}},
\]
只由 source 未来符号估计，不读取目标的 P 符号。方向条件预测为
\[
p_1(f\mid p)=\frac{\sum_{j,r}w_{jr}\,1[P_{jr}=p,F_{jr}=f]}{\sum_{j,r}w_{jr}\,1[P_{jr}=p]}.
\]
若该目标过去类别在 source 中权重分母为零，条件预测必须显式标为 `undefined_source_category`；不得回退到 \(p_0\)、加平滑、合并类别或制造 fallback。source prior 无分母则标 `no_source_prior`。

按每个目标记录的真实 \(F\) 符号计算三类 Brier 分数
\[
BS(p,F)=\sum_{f\in\mathcal C}(p(f)-1[F=f])^2.
\]
仅比较 conditional 与 prior 的成对目标单位 Brier 差（`conditional − prior`，负值代表 conditional 分数较低）；Brier 可直接处理稀疏/零概率类别，**不**使用需 clipping 的 log-loss。prior 可对所有有支持且 prior 定义的目标单位评分；conditional 单位分数仅在该目标单位全部重复记录的过去类别都在 source 中出现时定义。任一重复记录类别未见时，该单位的 conditional 与成对差均记 `undefined_source_category`，不对余下重复记录部分平均；其 prior 单位分数仍可独立报告。这样成对比较始终在同一完整目标单位/记录上。

输出按每个 16 个 strata 给出 11/8 个固定目标单位行：支持状态、重复数、source animal 数、source prior、目标过去类别条件概率或未定义状态、prior/conditional Brier 与成对差。stratum 描述表注明 `defined n / expected 11 or 8`，只在已定义单位上报中位数与范围，并同时列状态计数；不把缺失单位当零或等效。不给 p 值、bootstrap、population CI、跨层总分或全局“赢家”，也不设置自动科学接受阈值。

## 可区分的解释与边界

- 候选预测命题：过去方向条件表在相同 target 上相对 source-only 先验降低 Brier，且在多个 animal-held-out 单位可描述；这至多支持该已暴露队列、给定 literal 通道、AN、间隔和处理后信号上的方向预测运输。
- 竞争解释包括：固定周期驱动下的共同时间结构/自相关、未表征的潜状态、既有观测混合、未知 median/filter/fill/QC 的时序支持、有限动物与类别支持；仿射不变性只排除任意扣除的全局 affine 项与正 rescale 直接改变此符号，不能排除这些竞争解释。
- 预测运输、时间依赖、状态充分/闭合和 control identifiability 是不同问题。本卡只测第一项的指定符号预测，不检验 Markov/sufficiency、算子半群或跨时间块算子一致性，也不识别物理增益或刺激因果效应。一般观测隐藏状态表示可经可逆坐标变换共轭而保持同一观测分布，故在未限定观测/动力学族时，唯一 latent \(F\) 有结构性不可辨识；这不等于任何受限模型族都必然不可辨识。相反，周期驱动在明示的 LTI/观测族中可以约束某些响应分量；本批仅有固定名义周期下的回顾窗口均值、未知上游处理与有限输入支持，尚未建立对新 stimulus 的因果控制泛化或唯一 \(F\)。这属于当前证据未验证这些主张，不能表述成周期输入“什么也识别不了”。
- 若该指定符号关系不改善 Brier，只能说明此方向/支持/预测器在当前条件下未给出改善证据；不证明所有时间依赖、记忆或可控动力学不存在。后续若另行研究状态/动力学，应先独立评估跨时间块同一操作子的一致性与闭合，再讨论受限模型的可辨识性；不得声称本卡识别了 \(F\)。

## 运行前冻结

在任何新符号统计量读取前，由负责人锁定本卡版本、既有 source manifest / paired-ID / signal hashes、精确 frame-bound 实现及结果 schema；独立复核分组/支撑/加权与符号—Brier 代码。因样本已暴露，锁定仅降低进一步分析自由度，不能追溯成为盲法预注册或独立复现。此卡获批或运行不代表科研结论自动接受。
