# Toyoshima 下一轮：状态与校准时距设计

> **状态：设计稿；科学实验未执行。** 这是同队列窗口诊断与未来独立时序迁移实验的方案，不是分析结果、注册记录或科学接受判断。仅运行了 §7 所述的 E5 元数据窗口几何核验与 E6 命令时序/滤波特征算术检查；未拟合/评分任何新神经窗口，未模拟神经响应 `Y`，未运行生物实验，也未部署控制策略。本文为 AI 辅助草拟，不代表人类作者单独撰写、审阅、批准或预注册；不声明任何动物伦理批准。

## 1. 证据边界与问题

上一轮是同一批处理后 YC2.60 比值数据的探索性计算。`primary20` 为 20 条记录、17 只动物；AN0 为 12 条记录/11 只动物，AN1 为 8 条记录/8 只动物；动物 15、17 跨层重复；样本 3、8、16、21 排除。`all24` 仅为依赖 row-origin 时钟对齐的敏感性分析，不进入本轮主设计。主记录周期数 `N=13…23`，时间轴来自行序与逐记录平均 fps，并非真实逐帧时间戳。metadata 记载 6 条记录的“记录开始至名义刺激起点的时距” `first_frame/fps=30 s`（`first_frame/half_period_frames=1`），14 条为 `630 s`（比值 21）；记录的绝对采集 epoch 与可用 prefix-normalization 时长因此不同。这只是 row-clock 推断，不是生物刺激 onset 的时间戳，不代表药物或麻醉效应，也不得因果解释 `N` 或窗口差异。刺激是名义 50↔25 mM、每 30 s 切换；无逐帧鼻尖浓度。处理比值包含全局非因果预处理，不能当作在线观测或已知潜在神经状态。

上一轮感觉组在同一 far 上的 recent→early MSE 有符号相对差 `(M_recent−M_early)/M_early` 中位数为 AN0 −55.4%、AN1 −73.5%；offset 与 phase 也改善。gain 相对 phase 的 early→far 中位 MSE 缩减是 AN0 +8.33%、AN1 +5.23%，recent→far 为 AN0 +1.66%、AN1 −0.50%。这些是同队列描述性结果，不是正式等效性、因果效应或机制检验；near/far 及旧 within/transfer 结果均已暴露，本数据后续任何拟合仍属探索性随访，不是独立复现。

**核心问题（E5）**：对同一 late test 的相同 `Y`、帧和支持，改变两周期校准块相对该目标的“新鲜度”（间隔 1、3、5 个完整周期），是否改变有限输入读出相对 offset/phase 竞争读出的同时间预测效用？这是校准窗口选择的操作性预测问题，不是物理漂移率或因果校准寿命。

**核心问题（E6）**：在新采集、同一因果观测处理契约下，预先冻结的有限输入 `input_gain` 能否在 held-out 新 dwell 时序上优于 phase/clock 竞争预测器，并在同管线匹配周期新记录中分别报告桥接 QC/支持/拟合和各模型表现？`offset_only`-vs-phase 与 gain-vs-offset 是预先指定的次要对比，不是输入存在/不存在检验。E6 的输出对象是“名义命令→因果可观测 plant”的有效 I/O 预测；plant 可包含递送、神经与报告器。它不以识别内在神经律为前提。

## 2. E5：同目标上的晚期校准新鲜度

### 卡片与样本

- **类型**：既有数据的预先写明的探索性、同时间预测诊断；非随机化，非因果。
- **固定人群/单位**：`primary20` 全部 20 条记录、17 只动物，不按响应、拟合成败或神经元结果筛记录。以动物为报告单位；AN0/AN1 分层沿用既有 source-fit 规则。动物 15、17 跨层出现，分层计数不得相加当作独立动物数。感觉组 ASEL、ASER、BAGL、BAGR 为主；all_named、ASEL、ASER 分开作次要描述，缺失字面标签不填零。
- **已知支持基线（不是新 cell 覆盖保证）**：旧报告的 ASEL 标签支持 AN0 8/11、AN1 8/8；ASER 为 AN0 9/11、AN1 8/8。新的 E5 窗口/臂支持需按 cell 重新记录；这些既有覆盖不能被当作新评分结果或筛选规则。
- **主读出**：与既有主分析相同的同时间刺激锁定读出，无预测时距。既有 10 s 条件预测是不同 estimand，不在此重做或合并。
- **模型冻结**：使用原 donor-fitted `A_d(t)=b_d+d_d s(t)`（`s` 为按既有定义换算的 elapsed minutes）、`K_d(t)=U(t)β_d` 与 `U=[u,f1,f3,f10,f30]`，`u=(名义 mM−50)/25`，固定 `tau={1,3,10,30}s`；`g=1+δg` 仅为该有限输入分量的有效尺度，不是物理增益。source β、prefix mean/scale、时间轴、`alpha=0.001`、tau、参考模板均固定，不重拟合供体、不按校准窗重缩放或调参。

### 窗口定义（半开周期区间）

每条记录按既有元数据 `N` 取三个测试锚点 `j={7, floor((N+5)/2), N−2}`，测试块 `T_j=[j,j+2)`。对 `ell∈{1,3,5}`，校准块

```text
C(j,ell) = [j−ell−2, j−ell)    # 两个完整周期
ell = C 的结束到 T_j 起点之间的完整周期数
```

另加 onset bridge `C0=[0,2)→T_j`。第一个锚点的 `ell=5` 恰为 `[0,2)`，按完全相同的窗口去重。因此有 9 个局部 lag cell + 2 个额外 onset bridge，即每条记录 11 个不同 cell；上次 metadata-only builder 对 primary20 的 20×11=220 个窗口记录几何作过核验（见 `window_plan.json`，最终协议 pin 的同一 fast-session rebind 待完成），这些是计划窗口而非 220 个模型分数。所有测试块互不重叠，边界均在记录内。

最有解释力的主目标是最后一个锚点 `j=N−2`：`T=[N−2,N)`；`ell=1` 校准 `[N−5,N−3)`，`ell=3` 为 `[N−7,N−5)`，`ell=5` 为 `[N−9,N−7)`。因主记录 `N≥13`，此处最早校准从周期 4 开始；周期 0–3 被排除只是本方案的**操作性边界**，不是从数据学习到的 settling time。其余两个锚点用于观察诊断在较早测试 epoch 是否重复，不与 late 主对比混成独立重复。late onset bridge `[0,2)→[N−2,N)` 与旧 early→far 相同；late `ell=1` 与旧 recent→far 相同。未来如核对旧桥接，只能在旧 G2 原配对掩码及确有对应的 per-case artifact 时重放/对照；本轮结构盘点只检查了 `sample_1` 的存储拟合字段，不声称所有记录参数都已核验。新 `R/D` joint-mask 汇总不必与旧 G2 mask 或其覆盖聚合相同，应分别标识。
两周期只规定相同的名义窗口长度/校准预算，不保证相同的输入信息量、有效独立样本量、calibration variance 或参数精度；尤其 onset bridge `[0,2)` 包含有限滤波器的初始化 transient。故 age 梯度不是状态或 `θ` 改变的单独证据；本方案不拟合噪声参考/额外模型来消除此限制。

### 冻结 arms、支持与拟合状态

保留既有定义：`input_gain_primary`、`offset_only`、`phase_template_control`、`drift_nuisance_control`、`five_coefficient_flexibility_reference`；`shared_input_only` 只作每个测试块一次的无目标校准基线，不重复伪装成年龄臂。数学上 `offset_only=A_d+K_d+c`（固定 `g=1`，已包含输入项），`input_gain=A_d+c+gK_d`；故 gain-vs-offset 是增量标量增益校准问题，不是“有输入 vs 无输入”。`phase_template_control` 是独立时钟竞争预测器；drift 与 full-five 仅作诊断。phase 不是因果负对照；full-five 比 scalar gain 多自由系数且 ridge 坐标惩罚不同，不是嵌套机制检验。
phase 与 drift 沿用既有 donor template：phase 是固定 60 s 正弦/余弦谐波 1、3、5 的读出，目标窗拟合 offset 与 phase 标量；drift 拟合 offset 与中心化时间斜率。gain 同样拟合 offset+标量 gain。校准使用 `alpha=0.001`、未惩罚截距，并按相应校准窗 population SD 标准化零先验修正；full-five 以 5 个系数修正加截距，共 6 个目标参数，其坐标 ridge 惩罚与标量臂不等价。

每个 unique calibration window/record/channel/arm 仅拟合一次，再评分它对应的测试块；多个校准/测试 cell 共享同一 calibration window 时应按窗口缓存，不重复拟合。11 个 cell 是校准—目标窗口配对数，不是 11 次独立拟合。相同 onset calibration 可用于三个目标块。允许较早的测试 `Y` 在实际时间过去后成为后续校准窗口的观测，但不得用测试后缀择窗、改超参或重拟合 shared β；滚动时间点不是全局 holdout。

- **支持由主要对比自身决定**：`R_5vs1` 只要求同一 late target 上 `input_gain` 的 `ell=1/5` 预测与 truth 的交集；`U_1−U_5` 在同一目标 `gain/offset × ell=1/5` 四个预测的交集上算；`D` 在同一目标 `gain/offset/phase × ell=1/5` 六个预测的共同支持上算。任何完整 `ell=1/3/5` 年龄曲线（包括单调趋势）必须先取各自所需臂在三年龄上的共同 channel/frame mask；若仅有分年龄/逐对掩码，只能列各自对比，不能解释成共同支持上的梯度。
- 对比内需使用**同一测试目标、同一帧、同一 prefix normalization** 与精确有限 truth/support 掩码；不同 old/new cell、桥接或锚点不必共享一个人为全局掩码。drift/full-five 是诊断，不能参与裁剪或缩小 `R`、`U` 或 `D` 各自按预设规则定义的 contrast support；诊断臂按自身对比另报支持。
- 沿用既有源支持门槛：source 留出按目标动物剔除其跨所有麻醉层的记录，再限同麻醉层、同字面神经元名至少 3 个供体动物；源 `h10` 有效数不少于 140。目标校准和目标评估每记录—通道各至少 100 个有效帧；估计臂需满足其矩阵秩、正尺度/方差及有限参数条件。阈值失败、缺失标签、rank/variance 失败、unsupported、numerical failure、零损失分母均保留不同状态/原因；不插补、不零填充、不静默丢弃。拟合臂在声明有效的帧上出现非有限预测，按数值失败处理，不删该帧。

### 主对比与汇总

对 late 主锚点及每个动物/组，先在记录内按共同支持平均所选通道 MSE/MAE；同一动物重复记录先在**损失尺度**等权平均，再形成比值。报告 AN0、AN1 分层的动物级 median、range、正号数/固定合格动物分母、defined n 与有效/undefined 覆盖（11、8）；ASEL/ASER 的 unsupported 动物仍留在 11/8 分母。median/range 仅用 defined 动物值；undefined 单列原因，不填为零，也不从固定覆盖/分母中静默删去。不得把帧、通道、锚点或重复记录当独立动物；不做总体 p 值、生物置信区间或一个全局 pass。

```text
R_5vs1 = (L_gain,ell=5 − L_gain,ell=1) / L_gain,ell=5   # >0 表示较新校准损失较低
U_ell   = 1 − L_gain,ell / L_offset,ell                # 相对固定 K 的 target-specific gain 校准增量效用
P_ell   = 1 − L_phase,ell / L_offset,ell               # phase/clock 相对同一固定-K 输入基线的次要比较
D       = (U_1 − U_5) − (P_1 − P_5)                    # gain 校准年龄增量变化，相对 phase 年龄变化
```
`U_1−U_5`、`P_1−P_5` 与 `D` 先在每只动物内由其年龄臂损失计算，再汇总动物分布；不得用组中位数相减。offset 固定 `K`，因此这些量不代表“输入存在/不存在”的辨识。E5 不要求误差随绝对 epoch 单调变大：时间齐次 random walk 在匹配 gap 下可于不同 epoch 有相近误差。

主描述量为 late `R_5vs1` 与 late `D`；同时列 `U_1−U_5`、`P_1−P_5`、年龄臂损失及各自覆盖以显示其组成。若分母为零/非有限则对比 undefined，不能写成零效应。`ell=3` 与较早锚点、onset bridge、gain 对 phase 的各 age-loss 变化均为次要诊断。既有 5% 约定仅是旧报告的描述性约定，不是此处的通用阈值、功效界或科学接受规则。

## 3. E5 竞争解释与结果判读

| 候选解释（均未证实） | 事前可观察预期 | 会削弱什么 | 仍不能推出/不确定时的下一步 |
|---|---|---|---|
| **操作性 late freshness**：短 gap 校准对同一目标有预测效用，且 gain 的年龄效用不只是 phase/固定-K offset 同样变化。 | late `R_5vs1` 为正；`D`/`U_1−U_5` 与 `P_1−P_5` 的动物级分布显示相对增量变化，跨 late targets 有覆盖支持。 | 若 late fresh 与 old 无一致方向，或 gain 校准相对固定-K offset/phase 没有可检测增量年龄变化，则削弱“在此测试区间有操作性 gain 校准新鲜度优势”的有界主张。 | 方向混合、支持少、零基线、拟合失败或影响被组间差异主导时为 indeterminate；不加阈值判决，转向 E6 新数据独立测试。 |
| **起始建立后稳定**：只允许前 0–4 周期不同，之后 effective readout 近似稳定。 | 在最后锚点使用的校准均始于周期≥4；若 late freshness 无效而 onset bridge 不同，与该有界版本相容。 | 若 late freshness 可重复，削弱“周期4后不再有任何可检测预测效用年龄差”的有界预测。 | 这不能否定任意未知时长的适应/settling；4 周期是选择的边界，不是估出的时间常数。 |
| **固定 `Fθ,hθ` + 不同潜在初态**、**固定系数 + 平稳有色残差/局部拟合噪声**。 | 两者都可产生新校准较佳或窗口差异；stationary correlated residual 可使近期校准对相同目标占优，即使真实系数恒定。gain、固定-K offset 或 phase 也可能出现类似 recency；这些相对模式不唯一识别机制。 | 不以 E5 结果“证伪”此 rival；E5 无独立残差噪声参考，也不拟合噪声模型。 | 机制仍未决。绝不把年龄梯度单独称为持续非平稳、适应或神经机制；也不称作超出“噪声底”（本轮未测得）。 |
| **phase/clock、drift 或有限模型错设**。 | phase/drift 能匹配 gain，或 full-five 优于 scalar gain；输入时序与观测时钟/状态仍可能重叠。 | gain 未优于 phase 削弱的是此周期数据上有限预测器的相对效用，不是所有输入律。full-five 胜仅说明受限标量形式不充分或校准灵活性有帮助。 | 任何单一胜负不识别 clock、状态、饱和或物理核。需 E6 的新时序与同管线桥接。 |

**E5 结论上限**：若观察到 age 相关效用，只能说在指定同时间测试窗/支持和已处理信号上，校准窗口新鲜度与预测损失相关；同目标比较排除了“测试 Y/相位完全不同”的简单混杂，但没有随机化校准窗，也不能排除校准窗内容差异、固定动力学下的潜在状态/初值或 stationary colored residual。`Fθ,hθ` 未学习；时间齐次 random walk 在相同 gap 下可不随绝对 epoch 增大。不得将结果描述成区分起始适应和 ongoing physical nonstationarity 的完整证明。

## 4. E6：独立因果测量下的时序迁移

### 目的、measurement bridge 与拆分

E6 是未来新记录设计，不是现在的数据分析或 collection-ready preregistration。旧 β 来自全局/非因果预处理过的旧 `Y`；新因果在线兼容观测是不同测量契约。**不得**把旧 β 直接预测新因果 `Y` 的失败归因为 dwell timing 失败。推荐路径不依赖旧 raw 的可得性：用新实验的同管线训练动物拟合有限输入 source β 与周期竞争模板，并在独立 held-out 动物上安排同管线 periodic bridge/control 与 novel timing。

- **每只动物的共同前缀**：先周期性 4 个 60 s cycles 作 warm-up（240 s，操作性选择，不是已证明 settling），再周期性 2 cycles 作 target calibration（120 s），再周期性 1 cycle 作 guard（60 s）。所有组从 25 mM 开始，接受相同的 420 s chronology、causal pipeline、帧时钟和 prefix 定义；guard 从校准结束到 suffix 首帧恰为 1 cycle。
- **训练/校准/测试**：source-training animals 在共同前缀后随机分配一个 540 s suffix：periodic 或既有 command-only variable training sequence；有限输入 source β 只用训练动物 suffix 拟合，60 s phase/clock 模板只用 periodic training suffix 拟合并冻结。每只 held-out animal 在共同前缀后只随机分配 periodic、A 或 B 之一；其两周期校准窗上的 target normalization 与 offset/gain/phase 参数在 suffix 前锁定。
- **首要时序测试**：suffix 起点在 session 420 s。只把 suffix 的前 120 s（2 cycles）定义为 primary timing-transfer target；它与共同 calibration 之间有同一 1-cycle gap，校准长度、总 elapsed time、刺激历史、first step 和目标时长在 periodic/A/B 间匹配。suffix 剩余 420 s 是 secondary long-horizon age/epoch 描述，不可与前 120 s 合并成“纯 timing-transfer”主分数；全 540 s 均不得重新校准或重拟合。
- **分组与隔离**：source-training animals 与 held-out evaluation animals 完全按动物隔离；held-out calibration 只用于该动物的 prefix normalization/target calibration，不进 source β/clock 拟合，held-out suffix 不进任何再拟合。held-out animals 在 acquisition day/batch 内按周期、A、B 随机分配，并随机化采集顺序；每只动物只测一个 suffix，不假定跨 session washout/crossover。
- **神经元/统计单位**：主身份为 ASEL、ASER、BAGL、BAGR，all_named 与 literal ASEL/ASER 次要；按字面神经元身份建模，缺失/unsupported 保留，不按响应筛选。每只动物是 replicate；帧、通道和时间点不作为独立样本。

### 固定的二水平计划时序

下表是**候选命令 schedule**，不是已采集数据。每个 suffix 18 个交替 dwell、共 540 s；浓度从 25 mM 起始，18 段交替 25/50 mM，每种浓度总 exposure 为 270 s。periodic/A/B 的首 120 s 均各包含 25 与 50 mM 各 60 s、2 个周期；A/B 的 first four dwell 分别固定为 `[20,20,40,40]` 与 `[40,40,20,20]`，余下 420 s 使用不同的固定平衡次序。上述 warm-up/calibration/guard 为所有 suffix 前共同的 periodic 前缀，不计入 540 s suffix。数组须在打开 held-out 结果前冻结。

| 用途 | dwell (s)，对应浓度从 25 mM 起交替 | 状态 |
|---|---|---|
| 同管线 periodic bridge/control | `[30]×18`；首 120 s `[30,30,30,30]` | held-out matched bridge；低/高各 270 s |
| 训练 variable sequence | `[20,20,20,20,40,20,20,30,40,40,30,40,40,40,30,30,30,30]` | 既有 command-only 设计数组，不含神经 outcome |
| held-out novel A | `[20,20,40,40,20,40,20,40,20,40,30,30,40,20,40,20,40,20]` | 首 120 s `[20,20,40,40]`；余 420 s 固定平衡次序 |
| held-out novel B | `[40,40,20,20,40,20,40,20,40,20,30,30,20,40,20,40,20,40]` | 首 120 s `[40,40,20,20]`；余 420 s 固定平衡次序 |

### 预测、模型与判读

有限输入候选为用新因果训练动物冻结的 `[u,f1,f3,f10,f30]` 模型，`tau={1,3,10,30}s`、source penalty `alpha=0.001` 在训练动物内定型后、打开 held-out 输出前冻结；τ 是有限字典，不是神经常数。E6 新时间戳滤波只对实际命令日志定义：在相邻图像时间戳间按每个命令事件切成常值片段 `[a,b)`，逐段更新 `fτ(b)=exp(−(b−a)/τ)fτ(a)+(1−exp(−(b−a)/τ))u_segment`；命令阶跃只改变独立直接输入 `u(t_i)`，滤波状态连续、不跳变。只用端点 `u(t_i)` 的滤波递推仅在整段间隔命令恒定时精确；滤波状态从 session 开始初始化并连续穿过 warm-up、校准、guard 与 suffix，不重置。例：`τ=1, f(0)=0`，命令在 `[0,.75)` 为 0、`[.75,1)` 为 −1，则 `f(.75)=0` 且 `f(1)=−(1−exp(−.25))`；这是命令特征算术检查，不是神经响应模拟。E5 旧行时钟 replay recurrence 不变。`input_gain=A_d+c+gK_d` 与 `offset_only=A_d+K_d+c`（固定 `g=1`）均含输入项：首要 timing-transfer 对比是 held-out periodic/A/B 前 120 s 的 `input_gain` 对冻结 phase/clock；`offset_only` 对 phase/clock 是预先指定的次要比较，gain 对 offset 是独立的增量标量校准问题。drift 为诊断。各组报告动物级同时间 MSE/MAE、覆盖及各预先指定预测器表现，不因一个预测器输赢而改选家族；剩余 420 s 另报 secondary long-horizon age/epoch 描述，不能混入 primary。所有模型与支持失败保留，不能按 suffix 择模。

| 结果模式 | 解释上限 / 下一步 |
|---|---|
| periodic 同管线桥接可评估。 | 分别报告时钟对齐、QC、支持/秩、拟合状态和每个冻结预测器在 periodic 上的行为；它不是要求 `input_gain` 同时胜过 offset 与 phase 的全局“通过”门。再依 primary/secondary 预设对比读取 A/B，不把 predictor-specific periodic loss 当作 timing 试验的总门槛。 |
| A/B matched 前 120 s 中，`input_gain` 相对 phase/clock 有优势。 | 支持这个有限 `input_gain` predictor 在共同 warm-up/calibration/gap 后的短时命令→可观测 timing-transfer 效用；不证明唯一输入律或神经机制。另报告 `offset_only` 对 phase 的预设次要比较及 gain-vs-offset 增量校准比较。 |
| `input_gain` 未优于 phase/clock，但 `offset_only` 仍有预测效用。 | 削弱所声明的标量 gain 策略在该主测试域的效用；固定-K offset 本身仍含输入。不得把 secondary 结果事后提升为主对比或宣称整个 input family 失败。 |
| 共用时钟/因果处理契约、同步、QC、支持或拟合问题使指定对比无法计算。 | 仅对应受影响的 predictor/measurement contract 对比为 **indeterminate**；说明失败发生在哪一层。不能由旧 β→新因果 `Y` 的不匹配或单个预测器 periodic loss 推断无输入律。 |
| `input_gain` 可评估但在 A/B matched 前 120 s 无 phase/clock 优势。 | 削弱所声明有限 `input_gain` predictor 在此匹配校准年龄下的 short-horizon timing transfer；不否定 `offset_only` 的预设次要结果或任意输入动态。 |
| 仅在 suffix 后 420 s 出现差异，或全 540 s 平均胜负与前 120 s 不同。 | 只能作为 long-horizon age/epoch 描述；校准间隔、绝对 epoch 与测试历时已变化，不能称作纯时序迁移。 |
| 只观察到旧 β→新 causal Y 失败。 | 这是跨 measurement contract 比较，不能判为刺激时序迁移失败；不依赖旧 raw 数据，不把它作为 E6 必需前置。 |

**采集/测量边界**：黑箱名义命令→因果可观测 plant 的预测不要求鼻尖实际浓度普遍先验可得；须同步记录实际发出的命令事件时间戳与每帧图像时间戳，按事件间隔积分因果滤波器，不假设命令阶跃与图像帧对齐。新 `Y` 用帧对齐原始 YFP/CFP 作逐帧比值，validity/QC 规则在看 held-out 结果前冻结；不使用全局居中、双向平滑、全记录 detrend 或缩放。每只训练/held-out 动物均执行 4-cycle periodic warm-up、其后 2-cycle calibration 与 1-cycle guard。每只动物/neuron 的 mean 与 population SD 仅由 warm-up 后的指定 120 s calibration 窗计算，并冻结 `(ratio−mean)/SD` 用于其后 suffix；warm-up 或任何 suffix 不参与归一化。滤波状态从 session 起连续递推过共同前缀。若要将变化归因到内在神经而非递送/报告器，需增加实测/校准递送与报告器桥接；否则这些环节属于黑箱。不得把新测量输出与旧 β 的尺度/信号自动视为等同。

**样本量与收集就绪度**：无现有证据可支持 E6 动物 N、功效或精度；因此不填 N、不宣称 collection-ready。定 N 前需同 assay、同 causal pipeline、含 4-cycle warm-up/2-cycle calibration/1-cycle guard/540 s suffix 的动物级 pilot 变异、支持率与 prefix-to-suffix QC，针对首 120 s periodic/A/B 随机分配组间 transfer 对比的目标精度或有科学依据的最小差异、acquisition batch/day 变异与处理分配可行性；据此确定 animal-level N 和分配。还需实验负责人落实适用伦理/动物照护审查、采集接口与时间同步验证。每只动物单一 960 s continuous session，不依赖未验证的 crossover/washout。缺这些信息不妨碍现在冻结模型、序列和判读边界，但不应启动采集或声称注册。

## 5. 可选 E7（不并入 E6）

中间剂量 37.5 mM 是独立幅度/非线性问题，不是二水平 timing-transfer 的先决条件。当前编码 `u=(mM−50)/25` 下，二值 `u∈{0,−1}` 满足 `u²=−u`，所以声明的 `[u,u²]` 模型内无法分开一次/二次项；第三水平可打破**这个有限列集**的精确别名，但满秩不证明任意非线性、控制必要性或生理系数精确。若另立 E7，应先冻结线性 predictor，再以独立中间剂量/匹配历史测试；不得在本轮补采或模拟响应。

## 6. 局部文献边界

以下只按本地已核验账本使用，不新增文献断言：

- Toyoshima et al. 2024, DOI `10.1371/journal.pcbi.1011848`（FT）：全脑 motif 与 sample-specific occurrence weights 的论文表述不等同于单神经元输入核。
- Suzuki et al. 2008, DOI `10.1038/nature06927`（FT）：ASE ON/OFF 响应可为瞬态且幅度可饱和；记录使用 YC2.12，不可直接提供本 YC2.60 核/时间常数。
- Kato et al. 2014, DOI `10.1016/j.neuron.2013.11.020`（FT）：研究对象 AWC/ASH，不是 ASE；长时失配针对论文的具体 LN-ODE 实现，只提示模型失配/额外适应可能，不能否定所有共享状态空间系统。
- Gordus et al. 2015, DOI `10.1016/j.cell.2015.02.018`（ABS）：网络状态竞争解释仅来自另一嗅觉回路的摘要级证据，不是 ASE 因果证据。

原文锚点与证据界限见 `../toyoshima_gain_kernel_20261030/literature/LITERATURE.zh-CN.md`。引文是设计动机，不给本地结果背书。

## 7. 元数据验证（可复现范围；不是科学接受）

**E5 window-geometry receipt（最终重绑与独立算术核验）**：从仓库根目录实际运行 `.venv/bin/python experiments/toyoshima_state_recency_design/build_window_plan.py`，exit code 0；`window_plan.json` 与 `design_validation.json` 现均绑定整个 `protocol.json` 的 SHA-256 `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf`。生成器报告 primary20 的 20/20 记录有效、220 cells、141 个独特校准块、60 个目标窗口、20 个 onset alias 去重，18/18 结构检查通过；合成 `N=13` 接受、`N=12` 因测试块重叠拒绝，边界取整误差最多 1 frame。`independent_design_validation.json` 未导入 builder helpers，直接按 manifest 的每记录元数据公式重算 `N` 与 `b(k)`，并逐条核对 20 个源 ID、目标/校准/guard/unused-gap 半开区间与帧界、每记录 9 个 local lag edge（共 180 个，含 early `ell=5` alias）、去重与旧分区重叠标记、late recent→far / early→far 身份，以及 220/141/60 计数；独立重算的最小名义测试跨度为 443 frames，高于 100-frame 几何门槛。以上仅为元数据几何与结构核验，不是神经数据支持、rank、拟合或科学接受判断。

**E6 命令时序与滤波输入检查**：`command_design_validation.json` 绑定同一当前协议 hash，报告 31/31 检查通过；该既有 receipt 的 prose/schema 检查不作为独立数值证明。最终独立核验另从 `protocol.json` 的四个 dwell 数组直接重算：每个序列 18 dwell、总长 540 s、25/50 mM 各 270 s，仅用 20/30/40 s，training/A/B 次序互异；共同前缀为 240+120+60=420 s，suffix 540 s、session 960 s；periodic/A/B 的首 120 s 均为各剂量 60 s。按 `tau=1`、`f(0)=0`、命令先在 `[0,.75)` 为 0 后于 `[.75,1)` 为 −1 逐段计算，阶跃处 `f(.75)=0` 且 `f(1)=−(1−exp(−.25))=−0.22119921692859512`；这是输入特征连续性/算术核验，不是神经响应模拟。E7 未声明候选 schedule，未作 E7 时序验证；E6 仍是未来设计、未达到 collection-ready。

`window_plan.json` 的 `onset_delay_seconds` 是 row-clock 推得的**记录开始至名义刺激起点**时距 `first_frame/fps`，不是反向的“onset-to-first-frame delay”，也不是生物时间戳。它连同 `prefix_stop_frame`、`prefix_stop_seconds`、`prefix_stop_rule=min(floor(first_frame)-1, floor(60*fps))` 只作前缀/时钟上下文（prefix stop 122–247 frames，约 29.601–60.0 s）；不得用于解释 `N`、窗口或药物/麻醉/生物差异的因果。`metadata_feasibility.json` 只在 `sample_1` 检查了旧 source-fit 字段结构，不外推所有 per-case artifacts 均可用。E5 geometry 与 E6 schedule 检查都没有读取/拟合/评分 neural `Y`、生成响应或验证支持掩码/rank/噪声/生物假说，也没有科学接受判决；其余旧实验与源资产保持只读。