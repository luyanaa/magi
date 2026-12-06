# Toyoshima 动力学闭合路线：证据审查与最小设计

> **状态：研究/设计交付；未训练模型、未运行新实验、未改旧实验/代码/缓存，也未访问原始 YFP/CFP 或影片。** 本文承接已封存的 residual/linear-summary 方向，不再提出 λ、特征或旧卡片调参。可执行设计卡见 [`EXPERIMENT_CARDS.zh-CN.md`](EXPERIMENT_CARDS.zh-CN.md)，可追溯事实与限定见 [`evidence.json`](evidence.json)。

## 🔎 结论先行：先做观察空间预测，不先做大 latent framework

1. **A 与 B 是两种不同的科学目标。** A 是有限观测集合、有限记录和指定时钟下的 *predictive closure*：给定过去的处理后观测和已存名义时钟，下一时刻/多步的观察空间预测分布是否充分校准、可滚动、并能通过直接两步核与复合一步核的比较。B 是 *mechanistic unique identification*：从观测唯一恢复物理神经状态、突触耦合或生物动力学。A 的好结果不能推出 B；B 不可唯一识别也不是 A 的前置失败。设计目标是 A 的有限预测等价类，不是普遍几何/机制证明。
2. **当前不是“无输入”。** 已配置的 `../data_ladder/c_elegans_salt/stimulus/{sample_id}.npy` 和 `stimulus_trials/{sample_id}.json` 存在；`contract.json` 称其为 `provided_nominal_schedule_only`。可以用现存 `u_nom` 与逐记录 nominal phase 做同记录 retrospective prediction；不得把它叫实测 command、鼻尖浓度或真实递送，也不得称为真实控制/新输入泛化。[`contract.json` 的 source 与 stimulus/clock 字段](../toyoshima_observable_state/data_contract/contract.json#L11-L30) [`contract.json` 的 stimulus 与 clock 字段](../toyoshima_observable_state/data_contract/contract.json#L62-L73)
3. **首选是单动物全观察空间的“连续 delay history + nominal phase”预测核。** 主记录 `sample_id=6` 的当前数组有 83 个 literal observed channels；用所有 83 个作为历史和预测目标，而非旧跨记录交集。先与 schedule-only、persistence、regularized 全观察 ARX/filtered-LDS 比较；训练 prefix 学得的低秩历史编码必须由 decoder 预测全部 83 个输出。只有支持足够时再评估有非零、依赖上下文的 conditional-mixture means；不先上大 MoE-SDE/GNN。这个有限预测表示不声称 Takens 重构、真实状态充分或必然 Markov。
4. **候选记录按 metadata 预先固定，不按 rollout 成绩挑选。** record 6（animal 6）在冻结的 20-record cohort，当前 `(83,6000)`、83 个唯一 literal labels，是主单动物分析。record 3（animal 3）是不同动物、`(91,3000)` 且不在旧 cohort；旧 cohort exclusion 不禁止另行预先注册的单动物复核，但须先处理 manifest `duration_s=1049.923` 与 3000 帧的未解不一致，且绝不能作为看过结果后替换 record 6 的理由。[`contract.json:112–123`](../toyoshima_observable_state/data_contract/contract.json#L112-L123) [`manifest.csv:19,22`](../../../data_ladder/c_elegans_salt/manifest.csv)
5. **三个诊断族回答不同问题，不合并成统一 PASS。** 观察预测/半群一致性、驱动与 attractor 解释、遮挡/恢复是不同假设；每族单独报告效应、校准、支持与反例，不用总分或任意阈值裁决。

| 类别 | 可核实事实 | 合法推论 | 当前不能声称 |
|---|---|---|---|
| 输入/时钟 | nominal waveform 数组、frame-index trials、`fps/first_frame/stimulus_period_frames` 有；逐图像时间戳、实测 command event、鼻尖实际浓度/递送延迟无 | 名义 `u_nom`/phase 可用于有限 retrospective 条件预测 | physical control、真实 delivered-u 因果效应、新输入 transfer |
| 信号 | `cleandata_smoothened2` 的 processed YC2.60 YFP/CFP ratio；已做 5 点 median、outlier/fill、linear detrend、每迹 mean/SD scaling；上游时序支持/边界未知 | 当前观测足够做处理后信号预测 | 在线/因果神经状态、原始幅值/慢均值可由换一个 observer 恢复 |
| cohort/panel | active cohort 20 records/17 animals；record 6 有 83 个当前 literal labels；旧 mode-transition 的 `[RIMR, RMED]` 是另一个任务的 2-channel panel，不是本主分析 | record 6 的全 83 维 processed-observation forecast 可单独研究 | 把旧 E5、pairwise intersection、C0 或 gKDR MAT 当成同一材料化；把 2D diagnostic 当 full-space closure |
| connectome | `conneurons.csv` 299 个唯一名字；`multiconmatrix.csv` 为 299×299、值 0–10、非对称；无边类型/方向图例 | 图可作为待审计的结构候选 | 由拓扑单独推出观测可辨识或缺失神经元可恢复 |
| 机制 | 观测数据不是物理状态；潜变量存在坐标规范自由度 | 同一 `p(Y)` 可对应多个 latent parameterization | 30/302 观测比例或未做扰动本身是“任何模型都不可能识别”的定理 |

## 🧭 本地可用数据与硬边界

### 时钟、名义输入和实际信号

- `contract.json` 的 profile literal `../../../data_ladder/c_elegans_salt` 按 `train.py::build_data_loaders` 规则解析到 repo sibling `../data_ladder/c_elegans_salt`；它指定的是 `calcium/{id}.npy`、`calcium_ids/{id}.txt`、`stimulus/{id}.npy`、`stimulus_trials/{id}.json`。`source_plan.json` 自身是 `METADATA_ONLY_NO_Y_VALUES_NO_FEATURES`，不能单独当作输入波形。[`contract.json:11–30`](../toyoshima_observable_state/data_contract/contract.json#L11-L30)
- 实际 `stimulus/{id}.npy` 是已存在的**名义**驱动数组，`stimulus_trials` 是其帧索引半周期区间；它们不是新增合成输入，也不是事件日志。仓库的 `data/stimulus.py` 将 waveform 定义为 `sign(sin(πx/P))·|sin(πx/P)|^0.25`，刺激前置零；`P` 是浓度切换间隔/半周期，不是完整周期。[`data/stimulus.py`](../../data/stimulus.py#L1-L18) [`data/stimulus.py`](../../data/stimulus.py#L149-L179)
- `manifest.csv` 的 `stimulus_period_s=30.000` 是每次翻转的 nominal half-cycle；`source_plan.geometry` 用 `2*half_period_frames` 计算 nominal full cycle。因此“每半周期 30 秒、nominal 全周期 60 秒”与元数据一致，但**没有严格物理 60 秒递送的验证**。名义首刺激时间按样本变化：早期 sample 1–8 为 30 秒，后续记录为 630 秒；不要把一个全局首刺激 frame/time 套到所有记录。逐记录 fps 约 3.69–5.72；`i/fps` 是 nominal row-clock，不是实测逐帧时钟。[`manifest.csv:1–25`](../../../data_ladder/c_elegans_salt/manifest.csv) [`source_plan.geometry`](../toyoshima_state_sufficiency/source_plan.json#L145-L158) [`contract.json:62–73`](../toyoshima_observable_state/data_contract/contract.json#L62-L73)
- record 3：`animal=3`, `fps=5.714703`, `stimulus_first_s=30.000`, `stimulus_period_s=30.000`, `frames=3000`, `duration_s=1049.923`（manifest 第 19 行）；只存 3000 帧的 `calcium/3.npy` `(91,3000)`、`stimulus/3.npy` `(1,3000)`，`stimulus_trials/3.json` 最后到 frame 3000。record 6：`animal=6`, `fps=5.708530`, 首刺激 30 秒、半周期 30 秒、6000 帧、`duration_s=1051.059`（第 22 行）；当前 `calcium/6.npy` `(83,6000)`、`stimulus/6.npy` `(1,6000)`。这些 shape/dtype/标签数量来自只读 mmap/header 与 label 行检查；没有读 raw YFP/CFP。record 6 在主 cohort，3 不在。[`manifest.csv:19,22`](../../../data_ladder/c_elegans_salt/manifest.csv) [`contract.json:112–123`](../toyoshima_observable_state/data_contract/contract.json#L112-L123)
- 通道身份来自每个当前 `calcium_ids/{id}.txt` 的逐行 literal label：record 3 有 ASEL/ASER/RIMR/RMED；record 6 有 ASER/RIMR/RMED、无 ASEL。主设计使用 record 6 的全部 83 个现有 literal channels；旧 `[RIMR,RMED]` 只可作明确标注的 secondary diagnostic，不能声称代表全观察空间。若谈 ASE 生物学编码，也不能据此声称某个两通道 panel 重构了驱动。[`mode_transition_design/protocol.json:94–105`](../toyoshima_mode_transition_design/protocol.json#L94-L105)
- 不同材料化必须分开：当前 canonical record 3/6 是 `(91,3000)` / `(83,6000)`；本地 `~/Documents/elegans/bakeoff/gkdr_work/common_data/sample{3,6}_data.mat` 是另一套矩阵，`data` 形状分别 `(3000,188)` / `(6000,165)`，另带 `targetcells/targetcellnames`。相同 sample ID 不等于相同张量、通道材料化或独立 subject label。`contract.json` 明确禁止把旧 E5 channel-coverage/fits 合并到当前 arrays；sample 1 当前 array 50 行，而 prior E5 manifest 报 78 canonical unique channels。[`contract.json:28–30`](../toyoshima_observable_state/data_contract/contract.json#L28-L30) `~/Documents/elegans/bakeoff/gkdr_lab/gkdr.py:42–50`
- 处理后的数组在当前主 cohort 是有限值；原始时序支持未证实：上游有 5-point CFP/YFP median、按过滤 CFP 的 outlier threshold、4-point median fill/神经元移除、ratio linear detrend、全迹 mean subtraction/SD scaling；原始预处理实现缺失，未来样本信息可能经 global normalization/滤波进入过去。故新方法可以增加 train-only scaling，但不能撤销既有全迹处理。**推论：** 当前 Y 是处理后的 calcium ratio，并包含未知 calcium kinetics 与预处理效应；简单 emission 不能把神经动力学、钙信号动力学和处理/观测噪声分开，也不能据此识别物理 neural `f`；无需臆造 kinetic parameters。raw YFP/CFP/movies 按用户地面事实不可用且不需要。[`contract.json:75–90`](../toyoshima_observable_state/data_contract/contract.json#L75-L90)

### “8 common channels”与 C0 的归属

在 repo 的 `results/closure/c0/` 与 `/Users/yanlu/Documents/elegans` 中未定位到一份明确宣称“8 common channels”的 C0 文档/字面命中；repo 内的 `results/closure/c0/c0_data_feasibility.json` 自述是 C0.0 metadata/file/trial/channel-feasibility audit，不是结果或全 cohort 通道证明，报告的 recording channel count 范围为 10–110。当前可信的 panel 数字来自另外一份 mode-transition protocol：按 19 个 `animal×AN` 单位做 literal-label union 后求交，再要求同一记录联合出现，结果为 2 个通道 `[RIMR, RMED]`；若改成物理动物任意记录交集为 4 个 `[RID,RIMR,RMDVR,RMED]`。这既不是 8，也不能反推用户指的 C0 “8”来自哪里。旧 conditional-history 材料里的“8”是 8 个 `AN×literal-neuron` strata，不是 channel intersection。未找到原 C0 声称的 cohort/materialization 之前，保持该声称未核实，不把 pairwise limit、旧 E5、当前 arrays 混为一谈。[`C0 feasibility audit:1–10,16–26`](../../results/closure/c0/c0_data_feasibility.json#L1-L26) [`panel rule:94–105`](../toyoshima_mode_transition_design/protocol.json#L94-L105) [`8 strata:27`](../toyoshima_conditional_history/CARD.zh-CN.md#L27)

### Connectome：名称/矩阵存在，不等于有可识别拓扑

实际本地 `~/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com/マイドライブ/gKDR-GMM/metadata/` 中，`conneurons.csv` 有 299 个唯一 label，`globalNames.csv` 有 159 个（是前者子集），`multiconmatrix.csv` 是 299×299、取值 0…10、非零约 98.66%、且不对称。三文件中没有边方向/chemical/electrical 类别图例，也没有 species/sex 字段。`gkdr.py` 用 `C[:,cellc] == 1` 取列并展开“indirect”邻居；这是代码使用约定，不足以恢复矩阵生物语义或方向。`~/Documents/elegans/bakeoff/gkdr_lab/gkdr.py:117–135`

拓扑先验可以是 hard-zero constraint、soft prior/penalty 或候选边限制，不是只能软正则；但本地矩阵语义未核实，不足以选任何一种。更基本地，已知 graph 不决定权重矩阵 `A` 或观测矩阵 `C` 的 observability：线性系统需要检查 `rank([C; CA; …; CA^(n−1)])`；同一 graph 对应的参数可 observable 也可不 observable。单输出的合适线性链可 observable，所以 30/302 的观测比例或缺少扰动本身**不是一般不可能性定理**；它们会限制实际神经机制 claim。connectome topology 也不自动恢复缺失节点或保证该 panel 观测充分。

## 🧮 数学批判：四个旧论点分别如何收窄

### 1. Observation-invariance quotient 不等于 closed state quotient

设处理状态为 `x`、观测不变量/摘要为 `φ(x)`。对给定同一 control `u`，存在闭合 quotient transition `F̄_u` 的必要/充分 fiber 条件是

\[
\phi(x)=\phi(x')\;\Longrightarrow\;\phi(F_u(x))=\phi(F_u(x')),
\quad\text{即}\quad \phi\circ F_u=\bar F_u\circ\phi.
\]

若 `φ` 把两个未来会分开的真实状态压成同一 fiber，quotient 就不闭合；但若被去除的 scale/drift 是转移等变的 nuisance symmetry，fiber 可前向保持，商动力学仍闭合。随机过程对应 strong lumpability：对同一 quotient fiber 中的状态，下一步落在任何 quotient 可测集合的概率都相同。**局部仿射/正尺度不变性既不证明闭合，也不证明必然失败。** 当前处理观测和带历史的 state 是不同对象；有限结果没有证明当前 quotient 不满足 Markov sufficiency。数据处理中全迹 detrend/scale 也意味着单靠换 observer 不能恢复原有慢均值或物理幅度。

### 2. 驱动 vs autonomous：真实输入可用性是分层结论

一般 `x_{t+1}=F(x_t,u_t)` 若把 `u` 漏掉，观测条件律会混入未建模驱动；但“隐藏/未测驱动”不推出每个 augmented autonomous state 或 belief state 数学上不可能。Stark 的 abstract 宣布了未知 forcing 与可独立确定 driver-state 两类结果；可见 pp.255–256 还说明不能仅把 `(x,y)` 拼起来就直接套普通 Takens，因为 forced-system 结构并非任意 generic dynamics。完整定理不可访问，故具体 embedding target/界限/假设保持未知。周期 exosystem/phase 可能在适当条件下自治化；方波/切换是 hybrid，平滑假设不能默认。当前 `φ_nom` 只是名义 schedule proxy，不是已观测 driver/physical forcing，也不自动满足 embedding 条件或 iVAE 所需的 auxiliary-variation rank。

这里 `u_nom` 与 `φ_nom` 确实存在，因此先做**同记录、给定 nominal schedule 的预测**；但未测 command event、逐帧时钟、鼻尖实际浓度/递送时延不存在，因此不做 delivered-input causality、真实控制或 unseen-`u` transfer。名义相位不是“已验证 physical forcing”。内部模型原理讲的是在适当条件下的 robust regulation，不等同于观测器/物理参数唯一识别。

### 3. Observer 与 dynamics 可耦合，但不是 identifiability guarantee

分开训练的 observer `qφ` 与 transition `pθ` 可能在 rollout 中出现 support drift；joint objective、joint KL/admissibility 或预测分布训练可能缓解该失配，但不能保证有限维充分状态、参数可识别、不会 posterior collapse、decoder compensation 或 variance inflation。过滤器写作 `qφ(z_t|z_{t−1},Y_{≤t},u_{≤t})`，平滑器写作 `qφ(z_t|Y_{1:T},u_{1:T})`：后者使用未来观测，不是在线 filter。若以后确需 latent state-space，可比较 `qφ(z_t|z_{t−1},Y_t,u_nom,t)`、`pθ(z_t|z_{t−1},u_nom,t−1)`、`pψ(Y_t|z_t)`，但这不是当前首选，也不是本地已实现/已验证的系统。

任意可逆 latent reparameterization `w=g(z)`，若 prior、transition、emission 与 posterior 一致 push-forward，可保持同一 `p(Y)`；这是独立的模型变换事实，不是 Khemakhem 论文的定理。固定对角高斯变分族通常不在任意非线性 diffeomorphism 下封闭；Neural SDE 换坐标时 Itô drift 还含 Hessian correction，不能把 ODE 链式法则漂移公式原样套用。Khemakhem et al. §2.3 说无条件 latent prior 的 deep latent-variable models 通常不可识别，这是模型族层面的结果，不是每个 learned ELBO 或有限样本“不可能”定理。该文 Thm 1 的正向识别结论也有条件：conditional factorial exponential-family prior、额外观测的 `u` 在 natural parameters 上有足够 full-rank variation，以及噪声/光滑性/秩条件；结果是 sufficient-statistic `A,c` 等价，而非任意 smooth gauge。Thm 4 的 ELBO 结论还需变分族含真 posterior、联合最大化与 infinite-data limit。时间/phase 可作 observed auxiliary variable，但现有 nominal phase 本身不证明 rank 条件，也不意味着它是 intervention；30/302 或缺少 perturbation 不是普遍不可能定理。完整条件、corrigendum 与访问边界见 [理论源核查](THEORY_SOURCES.md) 和 [结构化来源](theory_sources.json)；此文不把它们套作本地数据结论。[3]

### 4. Conditional mixture 的分布能力不等于持续动力学

线性/Ridge 在平方损失下主要估条件均值；**一般** Gaussian mixture/rSLDS 输出的是完整条件分布，能表达 multimodal futures，不能一概说“都是均值所以不能跨 saddle”。但静态条件 mixture 的多个 `μ_k(x)` 本身不表示长期 persistent regimes、bistability 或 limit cycle；需要时序转移/持续性证据。反例很直接：标量 ODE `ż=z−z³` 有两个稳定平衡点，不需要任何 GMM；一个带单 Gaussian observation noise 的非线性 oscillator 也可有 limit cycle。反过来，分离的 mixture means 不自动产生持续 regime 转移/attractor；确定性 MoE 加权平均 velocity 仍可能把分支平均。非线性确定性系统也可以有周期循环，不能从一个均值 rollout 就否定 stochastic mode。

若一支 residual K2 head 强制所有组件误差均值 `μ_k=0`、共同中心为 `m_P`，它强制的是**模型**条件均值 `m_P`，不是对真实 data 的残差无偏性；旧 zero-head 归档，不重训/调参。新路线允许 conditional mixture 的非零且依赖 state/phase/input 的组件均值。现有 `density.py` 与 gKDR `conditional_gmm` 在其现有参数化中确实可有自由且随输入变化的 means，所以无需先发明 MDN/MoE；但这不证明其实现可直接处理新主路的 `83×L` history、83 维一步输出或 166 维两步联合输出。后续需先核对协方差/维度/样本支持，不宣称已有全观察 delay kernel。[`density.py:229–285`](../toyoshima_mode_transition_round/density.py#L229-L285) [`density.py:341–395`](../toyoshima_mode_transition_round/density.py#L341-L395) `~/Documents/elegans/bakeoff/gkdr_lab/gkdr.py:149–185,215–237`

有限 Gaussian mixture 尾部是 Gaussian 型，不能精确声称 strict power-law tail。局部 mode-transition 报告的 `Z∈R²` 是固定 `[RIMR,RMED]` 的 10 秒 processed ratio 窗均值，已有 `Mb/Mt/P` 是该任务里的模型，不是当前逐帧 delay-state filter，也没有证明 saddle/attractor。[`REPORT.zh-CN.md:9–14`](../toyoshima_mode_transition_round/REPORT.zh-CN.md#L9-L14)
本地 `~/Documents/elegans/bakeoff/rslsd_freerun.py` 的 switching-linear free-run 使用观察状态的 K-means 分区、每状态最小二乘 `A_k`，下一步均值为 `A_k x`，并单独采样 covariance；这也不是“零条件均值”架构，但它没有 nominal/actual input 条件、Bayesian filter 或 q/p observer，也不是当前 delay kernel。`gkdr.py` 的 conditional GMM 同样可表达非零、随上下文变化的 component mean。两者仅是现存可复用模型族/基线，不能称作本地已有的 controlled filter 或本轮结果。


### 5. Delay embedding 与 derivative-state：一条主路、一条受限备选

最小主路用 record 6 全部 83 个处理后观察的连续历史与 `φ_nom/u_nom` 做条件预测，不以共同 channel intersection 限制输入/输出，也不声称普适 Takens reconstruction。Takens (1981) §2 Thm 1 的 `2m+1` 延迟坐标结论针对紧致光滑 `m` 维流形与 generic smooth diffeomorphism/scalar-observation pair；`m` 是底层流形维数，不是 attractor box dimension。有限长度、噪声、预处理或部分神经元观测不自动满足此定理条件。Stark 的 forced-system 全 theorem 不可读，不能泛化套用；当前全 83-channel finite-history forecast 也未证明重构、Markov sufficiency 或 closure。[理论源核查](THEORY_SOURCES.md) [1][2]

可比较的高阶导数/差分状态 `Δ^jY_t` 不是默认更好。独立测量噪声方差 `σ²` 经 j 阶差分变为 `σ²·C(2j,j)`，随阶数迅速放大；central difference 使用未来样本，会造成直接泄漏。若以后有证据再测导数，只能用 past-only backward difference/已知 causal filter，并在每个 split 内处理 warm-up/边界；上游现有 median/fill/detrend 的 temporal support 未证实，任何导数都仍是 retrospective processed-trace diagnostic。当前优先实际 delay，不另建导数工具。

#### 历史增益 `H_historygain` 与指定 pattern sufficiency `H_suff(m,H)`

`H_historygain` 是有限预测问题：相对于预先指定的较短历史/phase-only baseline，额外过去观测是否改善指定 observable pattern `Ψ_H(Y_{t+1:t+H})` 的 heldout probability forecast。`H_suff(m,H)` 更强，但仍只针对指定目标/期限的条件律：

`law(Ψ_H(Y_{t+1:t+H}) | Y_{≤t},u_nom[t+1:t+H]) = law(Ψ_H(Y_{t+1:t+H}) | S_{m,t},u_nom[t+1:t+H])`

这里 `S_{m,t}` 是仅由截至 `t` 的观测/可用 controls 构成的候选 m 维状态；`H` 与 `Ψ_H` 必须预先界定，若 `Ψ_H` 是学习得到的也只能在 training data fit。旧历史预测增益只有在估计误差、训练支持与模型容量可比后，才是 state insufficiency 的诊断，不是证明。有限模型分数或 non-rejection 不能证明该等式、完整 Markov sufficiency 或拓扑；不从 fitted NLL 宣称通用精确 CI 定理。主目标是分布与预先定义的 pattern forecast，不是点轨迹重叠。

## 📏 预测创新、半群与三种诊断族

- **观察空间先验预测**：对过去信息 `ℱ_{t−1}` 与名义 schedule，计算 `p(Y_t | ℱ_{t−1}, u_nom)`；若 `h(z_t)=E[Y_t|z_t]` 是观测条件均值，则 `E[h(z_t)|ℱ_{t−1},u_nom]` 一般不等于 `h(E[z_t|ℱ_{t−1}])`。评估 heldout log score/多变量 proper score、每通道 PIT 与联合覆盖/条件校准，再看 rollouts。当前 `Y_t` 是含 calcium kinetics 与 upstream preprocessing 的 YC2.60 ratio；学得的 emission/noise covariance 只描述该处理信号的预测分布，不能分别识别 neural flow、calcium dynamics 或 measurement/preprocessing noise，也不是 physical noise estimate。
- **不是 latent posterior jump**：任意 learned `μ_post(z_t)−μ_prior(z_t)` 不是一般可观察 innovation；它依赖 latent coordinates，忽略 observation/posterior collapse 时也可为零。若两项是真正同一 `z_t` 在嵌套观测 filtration 下的 Bayes posterior/prior conditional means，且 `E||z_t||²<∞`，它们的差由 tower property 是 martingale difference（不因此 iid、高斯或平稳白）；该结论不适用于任意 `q` encoder jump。`Δ μ = Kν` 仅是精确线性 Kalman filter（或特定近似）的关系。在真实条件均值且有限二阶矩时，`e_t=Y_t−E[Y_t|ℱ_{t−1},u_nom]` 是 martingale difference；白残差不能单独证明 closure，残差也可能 misdispersed 或只学了时钟。白噪声检验不是任意 encoder 的必要/充分证书。
- **半群一致性必须在同一个完整历史状态上独立检验**：每条记录用 native frame grid `τ_r=1/fps_r`，状态是全 83 维观察在至少一个逐记录 nominal full-cycle 上的连续 buffer `B_i=(Y_{i−L_r+1},…,Y_i)` 加 nominal phase；`L_r=ceil(fps_r·T_full,r)+1`，一步 kernel 输出 `Y_{i+1}` 后对 buffer 作确定性 shift。独立拟合 direct `K_{2τ_r}` 的**联合** `p(Y_{i+1},Y_{i+2}|B_i,φ_i,u_nom[i+1:i+2])`，与 composed `K_{τ_r}∘K_{τ_r}` 对中间观察/状态积分后的 full joint law，在相同 heldout origins 比较；更新使用该 record 实际存储 schedule、frame boundary 与 phase，不把稀疏三点 ξ 冒充可 shift 的状态。若只能支持 `Y_{i+2}` endpoint marginal，明确标为较弱诊断，不称 full-kernel CK 检验。`K₂` 不可由定义置成 `K₁∘K₁`；条件均值一般不组合：`E[F(X)]≠F(E[X])`。直方比较只涉及有限模型族与支持，不证明真实拓扑。
- **rollout error growth ≠ Lyapunov exponent**：Lyapunov 需定义同一 input/noise 约定下的 tangent perturbation/growth；预测误差还混合模型偏差、随机观测噪声、initial-state uncertainty、相位错位与 input mismatch。常值/阻尼 free-run 对常值 control 也可能正确，不能无数据就要求 autonomous limit cycle。
- PSD、cross-correlation、switch rates、correlation dimension 或有限轨迹上的 Lyapunov estimates 都不能单独证明 path-law indistinguishability 或拓扑等价；phase-only forced periodic baseline 也能有明显谱峰。没有真实新输入/输出和明确行为 forward/reverse labels 时，不报告 new-input transfer/F1；DTW 可能掩盖时序错位。

三类卡片对应三个可分开的假设：**A predictive kernel closure；B forcing/attractor解释；C observation occlusion/recovery**。任一非拒绝都不是等价检验；需报告目标、支持、误差与校准，不能拼成统一科学 acceptance gate。

## 🪜 最小下一步顺序

1. 冻结旧 residual 路线（已 DONE）；不再改旧模型/卡、λ、summary feature。
2. 静态 preflight 锁定主分析为 record 6 / animal 6 的全部 83 个 literal observed channels；旧 `[RIMR,RMED]` 只作 secondary legacy diagnostic，不作主 panel。record 3 可另行预先注册为独立单动物复核，但先保留并解决其 duration/frame discrepancy，且绝不按 rollout 结果替换 record 6。
3. 设 `τ_r=1/fps_r` 为逐记录 native frame step，主状态是完整连续 83-channel history buffer，覆盖至少一个该 record nominal full cycle；phase/input 只用现存 per-record `stimulus`、`stimulus_trials`、fps/onset metadata。所有训练 target（含 direct two-frame kernel 的 `i+1,i+2` 联合输出）必须严格结束在相应训练 cutoff 之前；heldout origin 之前已观测的历史可作 context，但不 teacher-force heldout future。新增变换只 fit 于训练 prefix；按完整、连续 cycle forward-chaining，不随机打散 frames、不跨动物训练/transfer。上游全迹处理造成的潜在 global leakage 无法撤销，结果仍是 retrospective processed-signal forecast。
4. 先比 nominal stimulus/phase-only、persistence、regularized full-observation ARX/filtered-LDS（若压缩 history，encoder 与 rank selection 仅在 training folds fit，decoder 预测全部 83 observables）。再在支持许可时试有 free, state-dependent component means 的 conditional mixture；结构复杂度只能用内层 chronological training folds 选择，outer heldout 不选参。做观察空间 prior-predictive scores/calibration 与多 horizon rollout，不先上大 MoE-SDE/GNN。
5. 在 frame grid 独立拟合 direct two-frame **joint** kernel 和 composed one-frame kernel；composition 积分中间 full observation、执行确定性 buffer shift，并更新 exact per-record nominal phase/input。用相同 heldout origins 比较 proper joint scores/calibration 与预测分布差异；额外 rollout 到可用的 nominal half/full-cycle 边界。若 166 维 joint distribution 不可估，报告 not estimable 或仅做明确标注的 endpoint-marginal 次级诊断，不宣称完整半群证据。
6. 只有 A 的有限预测诊断支持后，才考虑 B/C 的机制/attractor 或 occlusion follow-up。真实 physical input/control 或新输入 transfer 目前不可测，不阻塞步骤 2–5 的 observational prototype。

四个内部视角的真实张力：**architect** 偏好尽早 joint latent observer+dynamics 以控制 support drift；**minimalist** 认为当前数据先足够检验全观察连续 delay/nominal-phase kernel，而非只用旧 2D intersection；**empiricist** 同意名义 schedule 可预测，但拦住 physical-control 因果话术；**contrarian** 指出尚无 saddle/attractor 或 quotient-failure 证据，且唯一物理模型本来就不是 A 的必要目标。综合顺序是“先观察、先预测、后解释”，不是把 latent model 永久排除。

## 📚 有界 primary-literature 核查

仅核查用户点名的 Takens (1981)、Stark (1999)、Khemakhem et al. (AISTATS/PMLR 2020)，未做系统综述，也未使用 Sauer/Francis–Wonham；理论 agent 的逐源证据与链接汇总在 [THEORY_SOURCES.md](THEORY_SOURCES.md) 和 [theory_sources.json](theory_sources.json)。

- Takens (1981), “Detecting strange attractors in turbulence,” *Dynamical Systems and Turbulence, Warwick 1980*, LNM 898, 366–381. [Springer record](https://link.springer.com/chapter/10.1007/BFb0091924). 公开原章扫描的 §2 Thm 1, p.369 已核：紧致 `m` 维流形、generic `(diffeomorphism, scalar observation)` pair、`2m+1` 个坐标；具体条件/反例及非有限数据边界见 [理论核查 §1](THEORY_SOURCES.md)。这不是当前预处理 worm signals 的 embedding 保证。[1]
- Stark (1999), “Delay Embeddings for Forced Systems. I. Deterministic Forcing,” *Journal of Nonlinear Science* 9, 255–332. [Springer record/abstract](https://link.springer.com/article/10.1007/s003329900072). 只读 abstract 与 pp.255–256 preview：支持未知 forcing 和独立已知 forcing-state 两类版本，也警告不能把 forced state augmentation 直接交给普通 Takens；全文 theorem 具体假设、delay bound 与 embedding target 未核实，见 [理论核查 §2](THEORY_SOURCES.md)。[2]
- Khemakhem, Kingma, Monti & Hyvärinen (2020), “Variational Autoencoders and Nonlinear ICA: A Unifying Framework,” *PMLR* 108:2207–2217. [Official PMLR page](https://proceedings.mlr.press/v108/khemakhem20a.html); checked full author manuscript [arXiv:1907.04809v4](https://arxiv.org/abs/1907.04809v4). Thm 1 的 conditional-prior/observed-`u` full-rank and regularity conditions、`A,c` equivalence, Thm 4 的 variational-family/infinite-data conditions以及 discrete-case corrigendum均见 [理论核查 §3](THEORY_SOURCES.md)；phase 的存在本身不证明这些条件。[3]

[1]: https://link.springer.com/chapter/10.1007/BFb0091924
[2]: https://link.springer.com/article/10.1007/s003329900072
[3]: https://proceedings.mlr.press/v108/khemakhem20a.html
