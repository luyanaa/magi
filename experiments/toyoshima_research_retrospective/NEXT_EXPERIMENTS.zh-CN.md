# 下一步实验卡：从固定 scalar 到可组合 observable state

## 决策摘要与顺序

目标已固定为**可推广的控制动力学**，不是让既有 H 结果翻正。旧 OLS `ψ_F` primary 及其方向永久保留；下列工作均属同一队列上的新探索，不是独立复制，也不回溯改写旧比较。

这些都是通向而非替代项目终点的中间诊断。第三卡只测处理后 observable state 的有限预测/组合模型；它不把一般控制动力学目标偷换成“shape regression 已成功”，也不识别未测输入 `u` 的因果律。

**优先顺序：**

1. **先做一次小型同 target shrinkage 诊断**：只改 B1/BH/BQ 的估计器，不改 features、`ψ_F`、动物折、共同 mask 或 loss。它回答当前负点差是否对有限无惩罚 WLS 特别敏感；不把 BH 赢作为后两步通行证。
2. **再做一组新信息的 C 表示 × H/no-H 对照**：只加两项预定帧内 shape summary，不再加 `ψ_C²` 或搜同 scalar 的 basis。它区分“旧 C scalar 丢掉当下信息，H 只是代理”与“此丰富 C 之外 H 仍改善 conditional-mean prediction”。
3. **随后桥接到明确的新 estimand：非重叠 local-invariant state 的 animal-transfer、多步预测与 affine-operator 组合诊断。** 这才直接面对“可复用动态状态”目标；它不是继续做 AR/within-vs-transfer，也不是旧二值 K01/K12/K02 对照的改名。第三步不要求 H 在前两步获胜；即便前两步没有 H gain，也仍是不同的、对主目标更直接的可证伪任务。

这一序列按“最小改动定位当前不确定性 → 增加真实 C 观察信息 → 明示改换操作目标”排序，不是每失败一次就再开一个模型菜单。任一步若结果不支持预定解释，应记录该解释被削弱；不得按 held-out outcomes 改窗、改目标、改权重、换子群或继续搜 λ/feature 直至找到赢家。

## 共同执行约束

- **本轮只是卡片设计，不运行模型/提取新特征/重算结果。** 未来卡片仅使用已有 20 条、每条 6000-frame 的处理后 float32 `Y[channel,frame]` 与字面 label/animal/AN metadata；不需 raw YFP/CFP movie 或新 acquisition。所有结论仍是 retrospective processed-observation prediction，不是 online 预测或因果输入律。〔`toyoshima_observable_state/data_contract/contract.json:30–73`〕
- 旧 primary 的 76 个 target-unit slots 均须原样保留：62 个既 scored units 与 14 个 `unsupported_target_unit` statuses 都是 cohort 结果的一部分，unsupported 不是从队列排除。卡 1/2 的目标是沿用旧 62-score domain；若新内层 tuning/outer fit 无法产生完整配对，仍输出全部 76 slots/status，另报各 comparison 的共同可比 coverage 与 unknown/unsupported reasons。不得静默缩小新 mask 后替换旧 primary、改变其方向或把 14 个 unsupported 当作“未观察动物”。〔`toyoshima_state_sufficiency/RESULTS.zh-CN.md:15–25`〕
- **名义时距不可误读。** 原 C/H/F 各含 3 个名义完整周期；按 60 s protocol、以 C 末端为 0，C≈[−180,0)s、较旧 H≈[−360,−180)s、F≈[0,180)s。它们是 nominal-cycle 尺度，不是逐图像实测秒；`ψ_F` 是整个未来 F-block 的 summary label，不是 t=180 s 的单点预测。因此 B1 “current-only” 已使用约 180 s C-block history，BH 只问更旧 H summary 是否增益；不要与早期 0–20 s lag/10 s AR 任务混读。〔`toyoshima_state_sufficiency/CARD.zh-CN.md:27–36`；`toyoshima_control_20261029/RESULTS.zh-CN.md:20–22`〕
- 所有 outer train/test 均按 physical animal 分组；一个 target animal 的全部记录/所有 AN 必须从相应 donor/context 排除。frame、transition、record、anchor 和 literal-neuron 单元均嵌套于 animal，不得据此增加独立 N。所有既有 animal/stratum 保留；局部变化可报告，但不设“每只动物/每层/每单元都获益”的门槛，也不让一只动物否决整体。
- 卡 1/2 的 feature/support、缩放与 `λ` 只用相应训练动物计算。目标尽可能使用旧 task 的 source rows/weights、62-score mask、`ψ_F` squared error 和 animal hierarchy；如出现新 failure，保留所有固定 slots、报告实际共同可比覆盖和不可估原因，不把未完整覆盖的摘要说成旧 primary 的同域新估计。
- 卡 1/2 使用 source-L2-scaled ridge WLS，但**只惩罚连续 feature coefficients**，不惩罚 `onehot(s_C)` category coefficients：
  \[
  \arg\min_{\beta_{\rm cat},\beta_{\rm cont}}\sum_i w_i(y_i-X_i\beta)^2+\lambda\lVert\beta_{\rm cont}\rVert_2^2.
  \]
  当前 `ψ_F` columns 不中心化、无 intercept；源权重与既有 weighting 层级不变。固定正 λ 网格 `{10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1, 10}`。**每个既有 outer target fold 只按 B1 的 source-animal 内层 CV 选一次 λ**，再将该同一 λ 用于 B1/BH/BQ 与卡 2 两个 richer-C cells；各模型不各自调参。这是 common-regularizer 下的增量对照，不是“每个模型最佳调参”竞赛。每个 inner split 仅用 inner-training animals 重建 source rows/weights、onehot 类别列与 continuous norms/scales。对每个 λ，先按既定 record→anchor 权重算每个 validation animal 的 loss，再对 validation animals 等权平均；取动物等权 CV loss 最小的 λ，精确并列取较大 λ。既有 76 outer source folds 均有两个 `s_C` source classes；但若某 validation prediction 所需类别未在 inner-training 中出现，该 prediction/fold loss 为 unknown/unsupported；不得依 held-out sign 建类别、亦不得把未估出的未罚类别系数置零。若这导致无法形成预定共同内层比较，该 outer fold 标为 tuning-unsupported；76 个 target slots/status 仍全部保留，不静默缩域。若一个源训练 continuous column 的 weighted norm 恰为 0，定义 scale=1 并将其 coefficient 固定为 0（ridge 对该无变化连续列的最优系数），不改 feature、mask 或目标。未惩罚 OLS 是既存估计器 comparator；source scaling 不是 ridge。〔`toyoshima_state_sufficiency/RESULTS.zh-CN.md:23–25`〕
- 卡 3 的 state transition 是另一估计对象：`T1` 与 direct `T2` 可各自按同一固定 λ grid 做 source-animal CV 调参，使用动物等权最小 CV loss、精确并列取较大 λ；rollout 复用 `T1`。每个 inner split 的中心/尺度只从 inner-training donor animals 重算。逐 trace/block 的非重叠几何不能消除序列相关，因此汇总先到 record/unit，再到 animal；不得按 frame/transition 个数作独立样本推断。

## 卡 1 — 同一冻结 `ψ_F` 任务：无惩罚 WLS vs source-only ridge

**问题与边界。** 检验当前 BH 无总体优势是否对无惩罚线性估计敏感。BH 只有 `K+2=4` 列（`K=2`），不是高维历史；可能的问题是有限 donor 下的系数/外推风险，而非“特征维度爆炸”。本卡是同 target 的估计器敏感性，不是新数据复制，也不改变旧 OLS primary。历史 `toyoshima_control_20261029` 确实固定使用过 ridge `α=.001`，但其目标是原始 Y 的 10 s AR/input/clock 条件预测，使用六个钙滞后；并非此 `ψ_F` scalar task 的 ridge 灵敏度。〔`toyoshima_history_ablation/CARD.zh-CN.md:13–21`；`toyoshima_state_sufficiency/state_core.py:247–297`；`toyoshima_control_20261029/RESULTS.zh-CN.md:20–22`〕

**冻结的模型/主要 contrast。** 这里 `s_C=sign(Ũ_C)` 是由 C 块三个周期均值构成的曲率 proxy `Ũ_C` 的符号，不是施加的刺激符号或观测到的 `u`。只比较同一 target/rows 上的 B1=`onehot(s_C)+ψ_C`、BH=`onehot(s_C)+ψ_C+ψ_H`、BQ=`onehot(s_C)+ψ_C+ψ_C²`；三者共享该 outer fold 内由 B1 source-only CV 选出的同一 λ，另保留已完成的未惩罚 OLS 结果。`BH−B1` 仍为唯一历史增量 primary；`BH−BQ` 是非嵌套替代表示描述。BQ 与 BH 同列数不匹配 effective complexity。B0 不加新科学 primary或新 ridge fit；复用原同权重 onehot 解作为 common-ridge 的极限基线，因为 `λ→∞` 时连续系数趋零而未罚类别系数仍等于 B0。报告 `BH_ridge−B0` 只作 collapse 诊断；若 `BH_ridge−B1_ridge<0` 但 BH prediction/loss 只是回到 B0，不称非平凡 history-dynamics 收益。也不得把 `ψ_C²` 重新包装成新 C 信息。〔`toyoshima_history_ablation/CARD.zh-CN.md:9–21`；`toyoshima_state_sufficiency/CARD.zh-CN.md:13–19`；`toyoshima_current_quadratic/RESULTS.zh-CN.md:26–44`〕

**数据与汇总冻结。** 沿用 17 physical-animal outer folds、同 AN/literal-neuron donor 规则、source animal 跨 AN 排除、原有 76 target slots 及 `(ψ_F−ψ̂_F)²` 层级目标。原 62 score/14 unsupported 状态不变。期望新 ridge 上全部原 62 有配对分数；若任一内层 tuning/outer fit 失败，所有 76 slots 仍输出状态，报告 `B1/BH/BQ` 新结果共同可比覆盖、不可估 folds 与 unknown；不能在新较小 mask 上替代旧 62-unit primary。逐 animal 报旧 OLS 与 ridge 的 `BH−B1`、`BH−BQ`，另报 `BH_ridge−B0` collapse 诊断和连续项预测贡献；不重加权、不挑 strata、不作 p/CI/等效性结论。

**结果怎样改变解释。**

- 若 ridge 改善各个模型的绝对 loss，但 `BH−B1` 仍为非负均值/方向混合，则该预定 common-regularizer 未恢复 H 净收益；不能仅凭旧 OLS 未正则就预设 H 会改善，也未排除所有其他估计器。
- 若 `BH−B1<0`，同时 `BH_ridge` 明确优于同折 B0 且 H 的预测贡献没有被连续项收缩成零，则该 common-regularizer 对照支持一个有限 estimator-sensitive H 增量；仍只是同 cohort 预测诊断，不是 memory/控制律或独立复制。
- 若 `BH−B1<0` 但 BH 的连续项贡献趋零、其预测/损失回到 B0，则观测到的是 shrinkage 向当前 sign baseline collapse，不是非平凡历史动态收益；记录该结果，不寻找其他 penalty/阈值。
- 若只有看过 held-out 结果、换 λ 或单一 animal/stratum 才出现负差，解释不成立。λ 总在网格边界、内折不稳定或新 common coverage 低于旧 62 时，标记该 estimator diagnostic 不确定并如实报覆盖；不扩大网格、不重算旧 primary。

**保留/不变。** 已保存 OLS JSON/summary 只读；新 ridge 是并列的新 estimator 输出，不覆盖历史值。所有推断仍为 17-animal 内部、已暴露结果后的 exploratory diagnostic。

## 卡 2 — 固定 `ψ_F`：scalar C / 新 within-block C-shape × 无 H / 同一个 H

**问题。** 检验旧 `ψ_C` scalar 是否丢掉了 C block 中能解释当前预测的局部 shape，而非在同一 scalar 上加平方/多项式。四格唯一候选为：

| C 表示 | 无 H | 加同一个 `ψ_H` |
|---|---|---|
| 旧 scalar：`onehot(s_C), ψ_C` | B1 | BH |
| richer C：`onehot(s_C), ψ_C, z_cos, z_sin` | C+ | C++H |

卡 2 直接复用卡 1 在每个 outer fold 的 ridge B1/BH fits 与由 B1 source-only CV 选出的 λ；不重拟合 scalar cells、不重新选择 λ。只在该 λ 下拟合 C+ 与 C++H 两个丰富 C cells；category columns 不罚，连续 columns 共用该 λ。旧 OLS B1/BH 仍只作历史参考。没有从多种 basis/窗口/核中择优，也不加 `C²`。〔`toyoshima_state_sufficiency/CARD.zh-CN.md:13–23`；`toyoshima_current_quadratic/RESULTS.zh-CN.md:28–44`〕

**两项形状特征的精确定义。** 对现有每个三周期 C block，周期帧支持为 exact integer 半开区间 `[l_i,u_i)`，令帧内相位 `τ_t=(t-l_i+1/2)/(u_i-l_i)`。在 C 的所有帧上定义固定 `g_cos(t)=cos(2π τ_t)`、`g_sin(t)=sin(2π τ_t)`；各自对 `[1,t]` 做离散 OLS 投影并取残差 `q_k`，再缩放到 C 内均方为 1。令 `r_t=Y_t−â_C−b̂_Ct` 为同一 C block 对 `[1,t]` 仿射拟合的 residual，`s_C²=mean_C(r_t²)` 为既存 block RMS square；定义

\[
z_k=\frac{\mathrm{mean}_{t\in C}[q_k(t)r_t]}{\sqrt{s_C^2}},\quad k\in\{\cos,\sin\}.
\]

加入任意局部 `a+bt` 不改变 `r` 的相关投影；若 `Y'=a+bt+cY, c>0`，`r` 与 `s_C` 同乘 c，故 `z_k` 不变。`z_cos/z_sin` 是当前观测 Y 投影到固定 cycle-phase basis 后的 data-dependent 系数，可能随 animal/state 的 Y waveform 变化；这与旧 `phase_template` 中只由 nominal clock 定义的 deterministic regressors 不同，因此不是重做旧 phase-clock 比较。它只摘要已观测 C 的帧内首个周期相位谐波，不是新的观测、不等同于隐状态，也不把实际输入加入 predictor。C 支持无效时不设 epsilon、不插补；形状基若因几何退化而不可定义，保持明确 unsupported，不换另一频率。

**固定 estimand/折/评分。** 目标仍是同一 `ψ_F`，17-animal outer folds、76 target slots/status、旧 62-score domain、原权重/记录/anchor 汇总与平方损失；若新 fitting/tuning failure 发生，保留所有旧 slot labels，另报四格共同可比覆盖、unknown 与不可估原因，不静默缩小 mask 或替换旧 primary。卡 2 复用卡 1 的 scalar B1/BH ridge fits 与 λ；C+ 两格用同一 outer source rows/weights、同一 λ/共同惩罚方案。输出旧 scalar 下 `Δ_H^scalar=L(BH)−L(B1)`（复用卡 1），rich C 下 `Δ_H^rich=L(C++H)−L(C+)`、丰富 C 的 no-H change 及预先定义的描述性 interaction `Δ_H^rich−Δ_H^scalar`。不以单一 interaction/stratum 另立 primary；不以未完整的新 coverage 重算旧对比。

**预定可证伪解释。**

- 若 richer C 的 no-H 格优于 scalar C，且 H 的增量差从旧 scalar 变小/消失，符合“scalar C aliasing/信息压缩让 H 看起来像补偿”的解释；这只支持此候选 shape summary，并不证明 C-state 完整或 H 与未来分布独立。
- 若 richer C 有增益而 `Δ_H^rich` 仍有一致的负方向，说明这两个固定 C 帧内特征没有解释尽 H 在该 conditional-mean task 中的预测增量；历史项仍可能是 phase、slow drift、measurement memory 或其他 proxy，而非 control input/latent memory。
- 若 richer C 和 H 都不改善同一外层 loss，较不支持“当前 scalar 是唯一瓶颈”或“该 H 有可用均值信息”的说法；保留当前 null/negative operational result，不再扫描更多频率、局部窗口或 polynomial。若误差变化只随 estimator/边缘支持变动，则记为对该小型 C/H 对照的估计不确定，不挑有利格。

## 卡 3 — 新 task：non-overlap local-invariant state 的跨动物一步/两步 affine predictive-composition 检验

**为什么是新实验对象。** 旧 `ψ_F` 预测不是连续 forecast。过去 control task 已有原始处理 Y 的 dense rolling-origin 10 s 预测（5/20 s 敏感性）、六个钙历史滞后、目标线性漂移、固定 ridge `α=.001`、within-record 前 2/3 周期训练+1 周期 gap+尾段测试及 whole-animal transfer；仅重跑 AR/within-vs-transfer 会重复。旧方向卡也已对三周期符号 kernel 做 K01/K12 row-TV、`K01K12` vs `K02`、`K12²` vs `K02`，其结论已限定为描述性预测比较，不是 time-homogeneity/Markov 证据。本卡的新点是把**同型 local-affine/positive-scale-invariant 连续 observable state**作为转移输入和输出，并在新预测尺度上检验一个固定 affine family 的一步/两步组合误差。〔`toyoshima_control_20261029/RESULTS.zh-CN.md:20–22`；`toyoshima_direction_consistency/RESULTS.zh-CN.md:7–30,36–73,105–114`〕

**冻结新状态与几何。** 对每条有字面标签的 trace，用 source plan 的 exact nominal cycle boundaries；从既存 guard 后 cycle 4 开始，按非重叠三周期块 `[4+3j, 7+3j)`（只保留完整块）依次计算同卡 2 定义的 `S_j=(ψ_{C,j},z_{cos,j},z_{sin,j})`。这是新 state sequence，不是旧 overlapping H/C/F 的重标。每一步覆盖 3 个名义完整周期≈180 s，h=2 覆盖约 6 cycles≈360 s（均按 nominal 60 s protocol，非实测精确秒）；预测对象是整块 state，不是 180 s 单点输出。这是慢/粗粒度的 state-family 桥接，不评估秒级 memory 或完整 control bandwidth。Nominal geometry 下每 record 有 13–23 cycles，故每条完整 trace 约 3–6 states、2–5 个 h=1 transitions、1–4 个 h=2 pairs；这是几何量级，不是新增拟合/功效声称。稀疏 transitions pooled donor animals 估计，不拟合 per-animal oracle。

**折、中心/尺度及共同比较。** 每个 AN×literal-neuron stratum 的 source model 使用其它 physical animals 的同 stratum transitions；source weights 按 `1/(D_s·R_a·J_r)`，在 stratum 内 donor animal→record→该 record 的 eligible transitions 等权。每个 inner CV split 只按 inner-training donor animals 重建其 source rows/weights（重算 `D_s`）和 component centers/scales，不读取 validation animal 作为训练统计。Target animal 的全部 AN/records 全部排除；Outer 是 17-animal leave-one-animal-out。每个 outer source fold 的三个 state-component centers/scales，以参与该 fold 任一 eligible h=1/h=2 source pair 的 distinct state blocks 计算：donor animal→record→该 record distinct blocks 等权，每个 block 即使出现在多个 pairs 中也只计一次；使用加权 population mean/variance（ddof=0），scale 为标准差。内层 CV 用同一规则仅从 inner-training donor states 重算。该 source-fold normalization 由 `T1`、direct `T2`、`T1²` rollout、persistence 与 source-mean baseline **共同复用**。各 horizon 的 source-mean baseline 则分别是该 horizon 训练 transitions 的 targets `S_{j+h}` 在该 horizon 原 transition weights 下的加权均值；它不同于 state normalization mean。若任一 source component scale 恰为 0，该 component 与依赖全三维 state 的 joint loss 均不可估；不加 epsilon、不删掉 component、不 fallback。h=1 的 `T1`、persistence 与 source mean 必须使用相同 `S_j→S_{j+1}` pairs/mask；h=2 的 `T2`、`T1²`、persistence 与 source mean 均必须用完全相同的 input `S_j`、target `S_{j+2}`、state normalization 和 test pair mask；支持不同则另列各 contrast 的 common pair coverage，不把不配对 loss 作直接比较。

**单位、可用记录域与权重。** 保留 80 个 record×literal-neuron slots、65 个 present traces/15 个 `missing_label` slots、76 个 animal×AN×neuron unit slots 与 17 个 physical-animal slots。新 task 的 available-record 域是所有 present traces：每条 present record×neuron trace 单独形成记录级 transition loss；同一 animal×AN×neuron unit 的多个 present repeats 可各自进入 unit，但只作为等权重复记录，不是独立 units/animals。15 个缺标签槽不补零、不猜身份。若 present trace 因完整 block/zero component support 不可估，保留该 record status；unit loss 只对其 scoreable present records 等权平均，同时报告 `scored/present` coverage；无 scoreable repeat 的 unit 保留 unsupported。先 record 内 transition 等权，再 unit 内 available record 等权；各 AN 内 available neuron units 等权，animal 内 available AN 等权，最后对有定义的 animal loss 等权平均，并明确报告 17 个固定 slots 中实际 `scored/17` 与所有 undefined/status。缺失/unsupported 不当零，不宣称 17 只必然全评分；loss 结果不得决定是否保留记录。

**任务范围。** 这是零 target-calibration 的跨动物转移：不做 target prefix calibration，不做新 within-animal fit；3–6 states/trace 不够支持该类 local fit。非重叠块仅用于避免 frame overlap，所有 source 与 held-animal 可用时间位置仍进入各自 animal-level score；没有单独的 time-block/late-epoch train/test，因此不声称时间段外推广，也没有新输入时序或实际 `u` 变化。

**冻结 predictor family 与对照。** 对每个支持 stratum 拟合一个 pooled-donor 的低阶 affine map

\[
T_1(S)=b+A S,\qquad A\in\mathbb R^{3\times3},\ b\in\mathbb R^3,
\]

用 source-only ridge；只惩罚 9 个 slope coefficients，不惩罚 intercept。`T1` 与 direct `T2` 各自在同一固定 λ grid 上按 source-animal CV 选择 λ；每个 validation animal 内按 record→transition 权重计 loss，再在 animals 间等权平均，取最小 CV loss，精确并列取较大 λ。inner-fold 标准化只从 inner-training source states 计算；`T1²` rollout 复用所选 `T1`，不另调 λ。比较两步直接拟合 `T_2(S)=b_2+A_2S` 与迭代 rollout `T_1(T_1(S))=b+Ab+A^2S`。同一 state/score 下的冻结 baseline 为 persistence `Ŝ_{j+1}=S_j` 与各 horizon 对应的 source-only target mean（依上项按 horizon-specific training target 与 transition weights 计算）；不添加其它非线性菜单、输入滞后、窗口或频率搜索。主损失为三个 source-standardized continuous state components 的等权 squared error；先报 h=1 转移 map 对 persistence/source mean，再报 h=2 direct 与 one-step rollout 的 paired held-animal prediction loss。列出所有 strata/animals 的覆盖与 paired losses，不要求每层同胜，也不设新 PASS 门槛。

**这张卡检验什么、不检验什么。**

- h=1 与 h=2 分开判读。若 `T1` 在 held-out animals 上较 h=1 persistence/source-target-mean 有预测增量，则只支持一步 transfer。要称非平凡的两步预测可迁移，至少一个预定 h=2 predictor（direct `T2` 或 rollout `T1²`）须在同一 paired h=2 mask 上较该 horizon 的 persistence **和** source-target-mean 有预测增量；要把 `T1²≈T2` 解释为成功的组合，`T1²` 自身也须超过这两个 h=2 baselines。若 h=1 有信息、而 `T1²≈T2` 但两者都无 h=2 baseline 增益，只报“h1 有信息、h2 未见超 baseline；组合接近不等于成功”。这些是各 horizon 的局部解释，不是全卡或全动物统一验收。即使两步结果支持上述有限结论，也不是因果 control law、真实 `u` 的作用、online forecast 或完整神经轨迹恢复。

即使上述 affine predictor 成立，它也只是主目标 generalizable control dynamics 的一个局部、处理后、可证伪桥接；要声称输入—响应控制律还需其对应的输入/时钟条件证据，不能把此卡的 shape/state loss 当项目最终判据。
- 若一步有效而 rollout 明显失准或直接 `T₂` 胜过 `T₁²`，学到的是这一冻结有限 operator 不够可组合/不够跨时域；不是“有记忆”/“无 Markov”的二元判断。
- 对随机非线性 Markov 过程，条件均值一般不满足 `m_{2h}=m_h∘m_h`（Jensen）；本卡有意把检验限定为一个**确定 affine predictive model family**，因此均值 map 不组合只反驳此候选模型的多步预测，不反驳一般 Markovity。也不重做已有 binary-kernel composition 对照。
- 若一步 map 连固定 baseline 都不能稳定胜出、source-only tuning 无法形成可估模型、或 held-out 支持过少，则结论是“此固定 local-invariant state/affine family 在该 cohort/任务上未显示可迁移预测力/不可估”；不加更大非线性模型来追 H 赢。可以随后独立设计更改输入时序/新队列用于更强因果或输入泛化主张，但那不是本卡执行前提。

## 设计锁定的失败分支与停止规则

| 结果模式 | 学到什么 | 不做什么 |
|---|---|---|
| 卡 1 ridge 调整误差但 BH−B1 未改善 | regularization 有助于当前有限 estimator，但不是 H 均值增益证据 | 不继续搜 λ；不把 BH 收缩回 B0 说成非平凡 H 收益 |
| 卡 1 BH−B1 对 source-only shrinkage 敏感 | finite estimator 是可信竞争解释；结果仍同 cohort | 不替换/回写旧 OLS primary，不说独立 replication |
| 卡 2 richer C 改善，H increment 消失 | 该 C summary 可能已解释 H 的一部分 proxy 价值 | 不把此两个 harmonic summary 升格成完整 latent state |
| 卡 2 H 在 richer C 后仍改善 | 该有限 C 表示尚未吸收 H 的条件均值预测作用 | 不把它叫作 causality/memory；不扩大 basis 搜索 |
| 卡 3 one-step 能预测、rollout 失败 | 有一步 transfer、无此 affine family 的多步组合表现 | 不据此否定随机 nonlinear Markov，不马上开大模型菜单 |
| 卡 3 h1 有信息，但 h2 的 `T1²` 与 `T2` 接近且两者均无 h2 persistence/source-target-mean 增益 | h1 有信息；h2 未见超 baseline，组合接近不等于成功 | 不宣称非平凡两步预测可迁移；也不据此否定一般 Markovity |
| 卡 3 fixed state family 对 baseline 无优势/支持不足 | 这个新 operational state-model 失败或此 cohort 无法估计 | 不改回旧 `ψ_F` primary 追成功，不按 animals/strata/window 重筛 |

## 主要引用

- 旧标量任务、目标域/权重与 primary：`experiments/toyoshima_state_sufficiency/{CARD.zh-CN.md,protocol.json,source_plan.json,RESULTS.zh-CN.md}`。
- B0/BH/BQ 与旧当前特征对照：`experiments/toyoshima_history_ablation/{CARD.zh-CN.md,RESULTS.zh-CN.md}`、`experiments/toyoshima_current_quadratic/RESULTS.zh-CN.md`。
- 老 AR、direction kernels 和已做控制/转运比较：`experiments/toyoshima_control_20261029/RESULTS.zh-CN.md:20–22`、`experiments/toyoshima_direction_consistency/RESULTS.zh-CN.md:7–30,36–73,105–114`。
- 全 19 家族与重复/缺项边界：`experiments/toyoshima_research_retrospective/EVIDENCE.zh-CN.md:25–136`。