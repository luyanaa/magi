# Toyoshima 实验计划：全局科学批判

## 结论先行

现有工作把问题、数据版本、预测对象、动物层级和若干估计风险写得比常见探索分析更清楚；不过它尚未回答项目的主目标——**可推广的控制动力学**。最新一轮的固定比较确实给出一个不利于 BH 的点估计：在原冻结的 `ψ_F` 目标、17 只动物、62 个共同可评分 target units 上，`H_noP = L_BH−L_B1` 的动物等权均值为 `+0.0034329927`、中位数 `+0.0005603873`；`+` 表示 BH loss 较高，8/17 个动物的差值为负（BH 在这些动物上改善）。因此只能说**当前这一有限 predictor 在此域未显示总体平均优势**；没有 p/CI 或等效性结论，也不能写成“无 memory / 无条件信息 / 无可推广动力学”。`BH−BQ` 均值仅 `+3.285×10⁻⁶`、中位数仍为正，7/17 个动物差值为负；这不是等效性证据，更不能把它当作 Markov 充分性证明。`BH−B0` 也为正均值。〔`toyoshima_signal_plausibility_history/conditional_results.json#/contrasts/{H_noP,H_vs_Q,BH_minus_B0}/global`；`toyoshima_state_sufficiency/RESULTS.zh-CN.md:9–25`〕

19 家族账本是**同一来源计划的研究路线图，不是 19 次独立神经实验**：其中一项 `control_id_20261029` 是合成压力案例；其余多项重复使用同一处理信号队列，也含设计、命令几何、技术复核和不同目标/表示，并非 18 次独立模型拟合或独立复制。真实 cohort 的核心仍是 20 条记录、17 只 physical animals、19 个 animal×AN 单位；同一动物跨 AN/记录重复。早期工作在特定预测任务中有正收益，例如固定 10 s 任务中的预设感觉组 `AR_level`/形状对照出现正预测技能；但固定 60 s 时钟对比未区分输入表示与 phase。那些结果的材料、target、split、权重和估计对象与最新 `ψ_F` scalar task 不同；旧 canonical 与当前 literal-float32 materialization 也不是同一字节/同一列空间，故“早期正、当前 BH 无总体优势”不是直接矛盾。既不能把早期正结果抹掉，也不能合并成“已证控制律”。〔`EVIDENCE.zh-CN.md:25–91`；`toyoshima_control_20261029/RESULTS.zh-CN.md:5–8,20–30,64–80`；`toyoshima_observable_state/data_contract/contract.json:30–43`〕

**决策：**不改写旧 primary、不再堆叠同一 `ψ_F` loss 的重复汇总；未来仍用现有 processed traces 做探索，不把独立队列或原始 YFP/CFP 变成此类预测研究的前置门槛。下一步按逐层辨别安排：先做一次同 target 的 source-only shrinkage 诊断；然后只加一组事前固定、真正来自 C block 帧内形状的信息，与相同 H 做 2×2 对照；之后把 observable state 接到明示的新 multi-step/transition 目标上。第三步是通向主目标的必要 task change，不以“先证明 H 有用”为准入条件。细则与失败分支见 [`NEXT_EXPERIMENTS.zh-CN.md`](NEXT_EXPERIMENTS.zh-CN.md)。

## 已有强项：该保留的，不是追加的验收门槛

1. **验证层级明确。** 最新外层按 physical animal 留出（目标动物的跨 AN 记录均不得进入 donor），stratum 与 target aggregation 有明示权重；各对比使用共同来源行、权重与 mask。`62/76` 可评分单位与 `14` unsupported 分开保留，不把 unsupported 记成零 loss 或“无记忆”。这比把 record、anchor、neuron 或 frame 当作独立 N 更稳妥。〔`toyoshima_state_sufficiency/protocol.json:137–174`；`toyoshima_state_sufficiency/RESULTS.zh-CN.md:15–25`〕
2. **观测材料有可追溯性。** 当轮恢复的 20 signal 与 20 label pins 为 40/40 匹配；20 张图覆盖 65 条有字面标签的处理轨迹，15/80 槽缺失。loss-blind 的 AI 静态审图称轨迹整体连续、多样、大体合理；局部尖峰如实记录而未被用作排除规则。这提升材料可审计性，不证明原始荧光、身份或生理机制。〔`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md:7–12,29–43`〕
3. **已区分计算正确与科学证据。** state-sufficiency、BH、BQ 的独立数值路径核对通过；这支撑实现/复算可信度，不等于因果验证或独立 replication。技术复核、pin 恢复、重复读同一 `conditional_results.json` 是审计增量，不应被计作新增科学样本。〔`toyoshima_state_sufficiency/RESULTS.zh-CN.md:80–88`；`toyoshima_history_ablation/RESULTS.zh-CN.md:1–7`；`toyoshima_current_quadratic/RESULTS.zh-CN.md:7–22`〕
4. **部分关键不变性已被认真处理。** 对理想局部仿射趋势和正全局尺度不变的 `ψ_B` map 已有精确推导；不能继续把这些已代数抵消的分量列成当前结果的首要未控原因。处理后滤波/填补的时间支持、边缘规则和名义行时钟仍限制 temporal/causal interpretation，但不阻断对现有处理信号的回顾性预测。〔`toyoshima_state_sufficiency/CARD.zh-CN.md:13–23`；`toyoshima_observable_state/data_contract/contract.json:30–73`〕

## 主要威胁（按对科学主张的后果排序）

### 1. 目标对象仍比“控制动力学”窄一层

当前 task 把每个恰三名义周期的 C/H/F block 映射为一个无量纲局部曲率/RMS scalar；按 60 s protocol、以 C 末端为 0，C≈[−180,0)s、较旧 H≈[−360,−180)s、F≈[0,180)s（名义周期尺度，非逐图像精确秒）。`ψ_F` 是整个未来三周期 F-block 的 summary response，不是全时序轨迹 forecast，也不是 t=180 s 的单点预测。故 B1 “current-only”并非瞬时无历史模型：它已输入约 180 s 的 C-block summary；BH 仅问更旧三周期 H summary 是否在此基础上增益。B0 是 `onehot(sign(Ũ_C))`，即处理后信号 **C 曲率的符号**，不是刺激 sign 或真实输入 `u`。BH 的 H 也是一个 anchor-local scalar。当前比较不能与早期 0–20 s calcium lags/10 s AR task 混读；也没有估计可重用的 `S_{t+1}=G(S_t,u_t)` 或对新时序/输入的动态响应。〔`toyoshima_state_sufficiency/CARD.zh-CN.md:7–21,27–36`；`toyoshima_history_ablation/CARD.zh-CN.md:9–21`；`toyoshima_control_20261029/RESULTS.zh-CN.md:20–22`〕

目标压缩与依赖结构很重要：65 个 rolling anchors 不是 65 个独立轨迹；C/H/F 的分析块各含 3 个名义周期，C/H 实际约 664–1030 frames，并随周期几何变化；跨 anchor 的支持会重叠。20 条记录中 11 条只有 1–2 个 anchors；因此现有 anchors 不足以支撑每只动物独立拟合 p=4–5 的“local oracle”，更不能把 overlapping windows 当成新 animal samples。若未来使用 dense frames，必须另定不重叠时间 block、输出对象及按动物分组的 train/validation/test；这会是新 operational task，不是旧卡片的重排。〔`toyoshima_state_sufficiency/source_plan.json:167–213`；`toyoshima_state_sufficiency/protocol.json:94–99,137–149`〕

### 2. Bayes conditional-mean 信息与有限拟合风险没有被同一个 loss 分开

平方损失的 Bayes 风险满足

\[
R^*(C)-R^*(C,H)=\mathbb E\!\left[(\mathbb E[Y\mid C,H]-\mathbb E[Y\mid C])^2\right].
\]

这只测量 H 对 **条件均值** 的增量预测；即使它为 0，也不推出 `Y ⟂ H | C`、conditional independence 或零互信息，因为 H 仍可能改变条件方差/尾部/其他条件分布结构。当前 held-out MSE 还包含表示近似、有限 source/估计器和跨动物 transport 的 excess risk；observed BH−B1 不等于 Bayes-risk 差。相反，若该 operational target 上 H 真没有可用的条件均值信息，也是应保留的真实竞争解释，不能反射性地归因于估计器。

此处**不是高维历史失控**：K=2 时 BH 只有 `K+2=4` 列，H 为一个 scalar；BQ 也为 4 列，但 `same p` 并不匹配设计矩阵条件数、杠杆或外推方差。最新 ψ task 是 source-L2-scaled、无 intercept、无 ridge 的加权 OLS；列缩放不是 shrinkage。历史 control task 曾用固定 ridge `α=.001`，但那是不同的 lag/input/clock 10 s prediction task，不是此 `ψ_F` 结果的 ridge 灵敏度。leverage 与 H 差异在层间方向混合，也不支持“OLS instability 已被证明”为主解释。故小型 shrinkage 检验有价值，但不是“高维大模型”补救。〔`toyoshima_state_sufficiency/state_core.py:247–297`；`toyoshima_history_ablation/RESULTS.zh-CN.md:11–15,35–38`；`toyoshima_current_quadratic/RESULTS.zh-CN.md:26–44`；`toyoshima_support_stability/RESULTS.zh-CN.md:153–159`；`toyoshima_control_20261029/RESULTS.zh-CN.md:20–22`〕

### 3. 一维 C summary 不是完整当前状态；不变性也不自动给出动态 closure

已做 B0/B1/B2/B3/BH/P/H ablation、当前二次 `ψ_C²` 对照 BQ、多个历史/方向/输运对照。BQ 只检验同一个 `ψ_C` 上的确定性平方基，并未检验三周期 C 原始处理形状中是否还有能补充 `ψ_C` 的帧内信息；再试更高的同标量多项式、切窗或调特征会扩成后验搜索，也不能把 C state 变成可组合对象。下一张同 target 卡应只加一组事前规定、保留局部仿射/正尺度不变性的帧内 shape summary，与原 C 及同一个 H 做有限 2×2 对照；不从窗口/特征菜单中择赢家。〔`toyoshima_current_quadratic/RESULTS.zh-CN.md:28–44`；`EVIDENCE.zh-CN.md:95–107`〕

**额外的数学边界——观测 quotient 不等于动力学 quotient。** 令 `Φ(x)` 为当前处理块到 invariant summary 的映射。即使 `Φ(x)=Φ(x′)`，也不推出对同一输入 `u` 有 `Φ(F_h(x,u))=Φ(F_h(x′,u))`；后一条才是把状态等价类向下投影为 closed transition 所需的兼容性条件。当前 `ψ_B` 对局部仿射变化与正尺度不变，只说明两条轨迹在这个读出上等价，不保证删掉每个 block 的 scale/slope 后，后续状态更新仍可由 `ψ` 唯一预测。特别地，P/H/C/F 分别除以本块自己的 RMS 会丢掉跨块 relative RMS；例如 `a_HC=(s_H²−s_C²)/(s_H²+s_C²)` 对共同的全迹线 affine drift/正尺度仍不变，却不是当前 `BH` 使用的 `ψ_H`。这是“观测不变性≠state closure”的未决边界，不把 `a_HC` 自动列入新卡或借它事后挽救 H；当前 BH 负点差只约束所测的一个 `ψ_H`，不覆盖所有可能 history summary。新卡仍只测一组冻结的 C 帧内 shape 与一个明确的 affine state-family，不开特征菜单。〔`toyoshima_state_sufficiency/CARD.zh-CN.md:13–23`；`toyoshima_history_ablation/CARD.zh-CN.md:13–21`〕


### 4. 处理后观测和固定协议约束因果/在线解释，不是预测项目的“raw movie gate”

可用信号是已处理、已缩放的 YC2.60 YFP/CFP ratio，6000 样本的存储轴并非逐图像物理时钟；上游包含 median/outlier 处理、填补、去趋势与缩放，实际 filter/fill 支持和边缘规则未完全证实。配置根未提供鼻尖实际浓度、实测命令事件或逐图像 timestamp。过去的 AR/phase 对比也明确固定 60 s 条件下输入与时钟无法区分。故不能称因果 input-response、online readout 或 neural control law；但已有处理 signals 足以支撑有限 retrospective prediction，不需为每一步预测诊断先找原始电影。若要更强因果/输入泛化主张，改变/记录输入时序或独立数据才是以后可选的验证途径，而非当前小型探索的前置 gate。〔`toyoshima_observable_state/data_contract/contract.json:30–73`；`toyoshima_control_20261029/RESULTS.zh-CN.md:5–16,42–48`；`toyoshima_e6_feasibility` in `EVIDENCE.zh-CN.md:74`〕

### 5. 重复账本的增量需要有边界

过去的 AR/input/clock/offset/drift/five-coefficient、recency、history blocks、`ψ_C²`、source deletion、LOO scoring、误差分解、binary direction kernels、visual audit 等问题已各有报告。对同一 data/target/mask 重算相同 loss，不增加科学信息；新的估计器或真正新表示能给出同 cohort 内部诊断，但仍不是独立复制。特别地，方向一致性报告已经做了 K01/K12 的 row-TV、`K01K12` 对 `K02`、`K12²` 对 `K02` 的预测比较；下一张卡不能把二值 kernel 的 `K8=K4²`/K01K12 的相同描述换名重提。新卡应桥接到连续 local-invariant state 与明示 multi-step predictive model family。〔`EVIDENCE.zh-CN.md:95–120`；`toyoshima_direction_consistency/RESULTS.zh-CN.md:7–30,36–73,105–114`〕

## 本轮回顾备注：新 ledger 草稿的语义更正

以下是整理本轮新写的全局 EVIDENCE/ledger 草稿时发现的转写/归属修正，**不是**对旧神经 pipeline、输入数据或旧模型重算结果发现了计算错误；旧主源报告仍是科学结果优先级更高的证据。该草稿曾把 BH 最早 smoke 中的 316 条 metadata 映射差异归到 support-stability；主 `history_ablation/RESULTS` 显示它来自 BH 首轮技术 receipt。另，support-stability 的固定评分贡献分析是省略 animal 12 时 AN1-ASER mean **由正转负**。这两项只用于纠正本轮汇总表的语义与归类。账本中“当前 BH comparisons 无整体优势”也只限这组三个 BH-derived contrasts；不能推广成所有研究都没有正收益，早期 control 的特定 sensory H1 与其他任务内正收益仍完整保留。〔`toyoshima_history_ablation/RESULTS.zh-CN.md:1–7`；`toyoshima_support_stability/RESULTS.zh-CN.md:141–159`；`toyoshima_control_20261029/RESULTS.zh-CN.md:5–8,62–80`；`EVIDENCE.zh-CN.md:25–91,125–136`〕

## 可说 / 不可说

| 已观察证据 | 可说 | 不可升级为 |
|---|---|---|
| 最新固定 `BH−B1` 动物等权均值为正；8/17 animal difference 为负 | 在当前 processed-signal、当前 scalar response、当前共同支持与有限 OLS 上，BH 没有总体平均 MSE 优势点估计；个体/层内有异质性 | “BH 与 B1 等价”“H 没有条件信息”“系统无 memory”“找到了一个因果控制机制” |
| BH 与 BQ 同列数、H-vs-Q 均值近零 | 当前固定替代表示下点差小、动物方向混合；该比较不是嵌套增量 | “证明 Markov sufficiency”或“同复杂度因而等价” |
| 20 个图/65 条处理轨迹整体视觉合理 | 现有输入材料足以继续做限定的 processed-observation prediction | “荧光/追踪/神经生理完全正确”或“异常尖峰已判定为噪声” |
| 早期特定有限输入/recency任务有正点结果，current scalar H 任务总体无优势 | 不同操作性任务给出局部方向不同的诊断；其间可能由 representation、target、materialization、split/weights 导致差异 | 把早期正值并入当前 BH primary，或把当前负值外推为所有输入/历史均无用 |

## 当下应停止、保留、先做

- **停止**：再做一次同数据、同 ψ_F、同权重和同主 contrast 的纯汇总；`C²`/binary kernel、方向核对照、leave-one-animal-catastrophe veto、post-hoc 挑窗/挑动物/挑 strata；在 3 个高度依赖 episodes 上拟合 animal-local p4–5 oracle；把更多数值/metadata receipts当成“又一个实验”。
- **保留**：旧 OLS `BH−B1` primary 与所有历史 positive/negative 结果；既定 17-animal/62-unit 评分域、unsupported 状态、对动物异质性的描述；视觉尖峰仅记录、不清洗；把技术复核与科学推断分列。
- **先做**：按 [`NEXT_EXPERIMENTS.zh-CN.md`](NEXT_EXPERIMENTS.zh-CN.md) 的固定次序：小型同 target shrinkage 对照 → 一组 invariant C-shape × H/no-H 对照 → 新 operational non-overlap state transition/multi-step 桥接。前两项是当前 scalar task 的诊断；第三项更贴近主目标，但仍是 processed-observation predictive-model check，不是最终控制律，也不把“轨迹 shape prediction”擅自改作研究终点。每项都是同 cohort 的可证伪诊断，不要求动物/strata 全赢，不把“没有独立 cohort”作为不行动理由，也不承诺找到 H 赢的表示。

## 本批审阅引用的核心源

- 全局目录与完成/未完成项：`experiments/toyoshima_research_retrospective/EVIDENCE.zh-CN.md:25–136`、`evidence_inventory.json`。
- 当前主 task / estimator：`experiments/toyoshima_state_sufficiency/{CARD.zh-CN.md,protocol.json,source_plan.json,RESULTS.zh-CN.md}`。
- B0/BH/BQ 和风险解释：`experiments/toyoshima_history_ablation/{CARD.zh-CN.md,RESULTS.zh-CN.md}`、`toyoshima_current_quadratic/RESULTS.zh-CN.md`、`toyoshima_support_stability/RESULTS.zh-CN.md`。
- 信号/处理边界：`toyoshima_observable_state/data_contract/contract.json`、`toyoshima_signal_plausibility_history/RESULTS.zh-CN.md` 与 `conditional_results.json`。
- 已有 dynamics/transport 检查：`toyoshima_control_20261029/RESULTS.zh-CN.md`、`toyoshima_direction_consistency/RESULTS.zh-CN.md`、`toyoshima_state_recency_design/DESIGN.zh-CN.md`、`toyoshima_recency_error_decomposition/RESULTS.zh-CN.md`。