# Toyoshima 闭合路线：三张 design-only experiment cards

> **共同设计边界：** 本交付是 design-only，尚未 fit/train 或运行新实验；卡片定义的是未来受约束的分析，不是全局禁止训练。计划仅用现有 processed calcium、nominal stimulus/phase 和 literal labels；不下载、不采集、不读 raw YFP/CFP/movies，也不改历史实验。历史 residual/linear-summary 路线已 sealed。三卡检验不同假设，不设合并 PASS/总分。详细数学/本地证据见 [`README.zh-CN.md`](README.zh-CN.md) 与 [`evidence.json`](evidence.json)。

## 🧪 Card A — 单记录 delay + nominal-phase 观察预测核

### 目标与可证伪假设

在固定单 animal 的全观察空间上，使用逐记录名义 phase/input 与连续 delay history，能否比 schedule-only 与全观察线性/persistence 基线更好地预测 heldout future **all-channel** observations，并在多步 rollout 与 direct-vs-composed frame-kernel 检查中保持预测分布校准？

- **H0/竞争解释：** nominal stimulus/phase alone 已解释可预测部分；额外延迟值不增益，或表面增益来自静态尺度、慢变波动、滤波/预处理、相位错位。
- **有限目标 H1：** record 6 当前 83 个 literal observed channels 的历史，在这份处理记录上包含超出 nominal phase/schedule 的可重复预测信息；指定的全观察 delay kernel 在 heldout horizons 上有充分概率预测校准。这是 `H_historygain`，不是 `H_suff(m,H)` 或完整 Markov/拓扑证明（定义见 README）。
- **不检验：** 真实潜状态 Markov 性、神经生物学唯一模型、实际 delivered-u 因果效应、unseen-u transfer、全动物普适性或 attractor 拓扑。

### 固定数据与时钟

- 主 pilot 预先锁定 `sample_id=6, animal=6`：它在冻结 active cohort，当前 `calcium/6.npy` 为 `(83,6000)` 且有 83 条唯一 literal labels。主目标保留全 83 行，不按旧跨动物 intersection 限缩。record 3 是不同 animal、`(91,3000)` 且不在旧 20-record cohort；旧 exclusion 不禁止另外预注册的单动物复核，但其 manifest `duration_s=1049.923` 与 3000 帧不匹配，须先解决/保留为 not estimable；绝不看 rollout 后用 3 替代 6。[`contract.json:112–123`](../toyoshima_observable_state/data_contract/contract.json#L112-L123) [`manifest.csv:19,22`](../../../data_ladder/c_elegans_salt/manifest.csv)
- 观察目标 `Y_i∈R^83` 为当前全部 literal labels 的 frame-level processed arrays。旧 `[RIMR,RMED]` 可单独作 secondary legacy diagnostic，但不能将其结果称为 full-observation closure；不降为旧 10-second window means。[`mode_transition_design/protocol.json:94–105`](../toyoshima_mode_transition_design/protocol.json#L94-L105)
- 输入确有现存 `stimulus/6.npy` 与 `stimulus_trials/6.json`；使用该记录实际数组、frame-index trials 与 manifest 的 `fps`, `stimulus_first_frame`, `stimulus_period_frames` 逐帧构造 `u_nom`/`φ_nom`。`stimulus_period_s=30` 是 nominal half-switch，full cycle 为 60s；sample 6 `fps≈5.70853`，约 342.5 frame/full cycle。Phase 更新逐 record 使用 nominal row-clock 与已存 schedule/boundaries，不用全局 frame index。不是 measured image clock、command 或 delivered concentration。[`contract.json:62–73`](../toyoshima_observable_state/data_contract/contract.json#L62-L73) [`data/stimulus.py:3–18,149–179`](../../data/stimulus.py#L3-L18)

### 预先固定的表示/对照

1. 令 `τ_r=1/fps_r` 为 native frame grid，`T_full,r=2·stimulus_period_s`，`L_r=ceil(fps_r·T_full,r)+1`。主 state 是完整连续历史 `S_i=(B_i,φ_nom,i)`，`B_i=(Y_{i−L_r+1},…,Y_i)∈R^{L_r×83}`；sample 6 的一周期 buffer 为 344 帧。它不是稀疏三点 `ξ`，不是 Takens embedding claim，也不预设 Markov sufficiency。一步后用新 `Y_{i+1}` 执行确定性 shift，故 buffer transition 的 state/grid 定义一致。
2. 先比 nominal phase/`u_nom`-only、当前观察+phase、persistence、regularized 全观察 ARX/filtered-LDS；若用低秩历史 encoder/decoder，所有 83 个输出保留，编码/秩/正则选择只在内层 chronological training folds fit。支持许可时再评估 full conditional mixture，`μ_k(B_i,φ,u_nom)` 可非零且依赖上下文；旧 shared-center/`μ_k=0` residual head 不重开。复杂度候选预先限定并仅由 outer training data 的内层时序验证选择，不按 rollout / heldout outcomes 选分量数、秩或 seed。现有 free-mean code 只是参数化 precedent，不保证能直接承载新维度。
3. 所有预测变换只 fit 于训练 prefix；按 per-record nominal full-cycle boundaries 做 contiguous chronological forward-chaining，不随机拆帧。每个训练 origin 的**全部 target frames**必须严格早于训练 cutoff，包括 direct two-frame joint target `i+1,i+2`；窗口不得跨 cutoff。heldout origin 前真正已观测的历史可作 context，但不 teacher-force heldout future。cycle/record 是依赖组，不把连续 frames 当独立样本。record 6 约 17.5 个 nominal full cycles、有效历史 warm-up 后更少，且 `B_i` 高维；若 fold/support/协方差不能支持完整分布估计，原样报告 not estimable，不删 channel、不换动物、不选性重试。上游全迹 detrend/mean/SD scaling 无法撤销，结果仍是 retrospective processed-signal prediction。

### 评分与关键半群检查

- 对 heldout one-frame `p(Y_{i+1} | S_i,u_nom[i+1])` 报全 83-channel joint log score（若规范化 density 可用）、多变量 energy score、逐通道 CRPS/PIT 与 joint coverage/calibration；另外报 observation-space mean error `e_i=Y_{i+1}−E[Y_{i+1}|past,u_nom]`。latent posterior/prior mean jump 不作通用 innovation；白残差不是充分通过条件。
- 从同一 heldout origins 做不 teacher-force 的 multi-horizon distributional rollout；未来 schedule 只取该 record 实际存储的 nominal `u_nom`/phase。另报 30s half-switch 与 60s nominal full-cycle 边界上的预测分布（受完整 heldout support 限制）；误差增长不叫 Lyapunov exponent。
- **完整 direct-vs-composed two-frame kernel：** 独立拟合 direct `K_{2τ}` 的联合 `p(Y_{i+1},Y_{i+2}|S_i,φ_nom,i,u_nom[i+1:i+2])`（166 个新观察值），在完全相同 heldout origins 上与 composed law 比较。精确地，`q_comp(y₁,y₂|S_i,u_{i+1:i+2})=q₁(y₁|S_i,u_{i+1})·q₁(y₂|shift(S_i,y₁;φ_{i+1}),u_{i+2})`，shift 同时按本 record 的 schedule 更新 phase；full-state CK 积分的中间 state 含 `y₁`，而 `S_{i+2}` 的新 buffer 保留两个新 observation。把 `y₁` 积分/投影掉只得 endpoint marginal，不是 joint law。proper joint score 对 166 个新观察坐标评分，**不**对含确定性重复 lag 坐标的整个 buffer 假设 Lebesgue Gaussian density；直接核与复合核都应报告该 joint law 的校准/分数和预测分布差异。joint log-score 的 chain factorization可用 heldout `(y₁,y₂)` 作目标；自由 rollout 时必须用模型采样的 `y₁`，不可用 heldout `y₁` teacher-force。若 full joint distribution 支持不足，只能另报较弱 endpoint-marginal comparison，明确不能据此宣称 full-kernel Chapman–Kolmogorov consistency。

### 对照、反证和允许结论

- 若 phase/input-only 已校准且与 delay kernel预测相当，当前支持不显示额外 delay 的增量预测用途；不能推成无 memory/Markov 已证。
- 若 delay 改善 one-step 但 direct-vs-composed 不匹配，说明当前有限 kernel/表示/采样支持不足或 law 非闭合；不能指认唯一缺失神经状态。
- 若分数提高但 PIT/coverage 变差，不能称校准更好；白 residual 也不能补救 misdispersion。若 direct 与 composed 一致，只支持此记录、此处理观测、此名义输入与此模型族的有限预测兼容性，不是吸引子拓扑证明。
- `stimulus`/phase 是周期 schedule 的确定性材料化，不是独立随机干预；条件预测收益不能解释成物理因果控制。真实 delivered input 缺失**不阻止本卡**，但阻止 physical-control/unseen-input claim。

## 🌌 Card B — 强迫周期 vs 自治 attractor/持续模式的解释检查

### 目标与假设

问观测中的周期/多模态特征能否被已知 nominal phase baseline 解释，还是在同一记录内表现为跨周期持续、并对观测预测有增量的状态依赖模式？这是 Card A 后的解释诊断，不是大模型的先决条件。

### 分析顺序与 controls

1. 先对固定 `sample 6 / all 83 observed literal channels` 报 phase-only 与 phase+full-history delay 的 heldout predictive distributions；旧 `[RIMR,RMED]` 仅是次级 legacy 描述，不代表全向量。保留 cycle-wise residual/phase alignment。
2. 报 full-vector PSD/cross-correlation、条件均值/方差、conditional-mixture occupancy/autocorrelation、切换率作为**描述性诊断**，至少与同 schedule phase-only baseline 比较。静态 conditional GMM 的 separated `μ_k` 只表达一个时点的未来分布可多峰，不建立 persistent Markov modes。需要声称持续 regime 时，必须有显式时序转移模型并在 heldout cycles 上检验转移持续性，而不是用 mixture component 标签当生物模式。
3. 只有在现有本地材料真的含有未见的不同 `u` 与相应 response 时，才设计 new-input transfer；当前实际材料是 periodic nominal schedule，未检出真实 forward/reverse behavior labels，所以本轮不计算 F1，不以 DTW 为 transfer gate。不得合成未记录刺激或捏造标签。

### Falsifiers / interpretation ceiling

- Phase-only 能解释谱峰/周期统计，且 delay 无预测增量：不支持本记录需要 autonomous-cycle 解释；不能证明系统只有外部 forcing。
- Delay/multimean kernel 有 heldout 预测增量：支持有限预测结构，不证明 saddle、bistability、attractor 或 mechanism。
- PSD/cross-correlation/switch rates 相似不意味着 path law 不可区分或拓扑等价；有限 function class 内 non-rejection 不是 equivalence。
- correlation dimension/Lyapunov 对短、噪声、预处理序列不能认证 topology；Lyapunov 需同一 input/noise convention 下的 tangent perturbation，不等于 rollout error 增长。constant/damped free-run 在 constant input 下也可能合理，不预设必须出现 autonomous limit cycle。
- 当前不做未见 input transfer；名义时钟观测预测合法，physical response identification 仍不可检验。

## 🕳️ Card C — observation occlusion、filtering 与恢复

### 目标与假设

固定已拟合/已冻结的 Card A 模型，在评估中短时拿掉真实观察，比较其 observation-space predictive distribution 与恢复能力相对 persistence、线性 ARX、filtered-LDS 基线。该卡检验有限观测缺失下的预测/校准，不检验神经损伤或生物恢复。

### 实施与边界

- 使用当前 frame-level processed `Y∈R^83`，不使用旧 10-second window means：record 6 nominal 5s≈28.5 frames、10s≈57.1 frames，均可按逐记录 fps 表示；record 3 可另行预注册，但时长/frame discrepancy 未解决前不作为替代。窗口转 frame 用各 record 自己的 fps/索引。
- 先固定 Card A parameters/hyperparameters。只在 heldout contiguous cycle 内连续 mask **全 83-channel observation vector** 5s、10s；用 missing mask 表示不可观测，**不喂 fake zeros、不把点插补值当作真实状态、不用 mask 内 heldout truth teacher-force**。mask 内用冻结的一步 kernel 将 full-buffer belief 传播为多条带权 sampled histories，而非单条伪造状态。观察返回时，对每条返回前路径按 `w_l ∝ w_l^- Kτ(Y_observed | B_path,φ_nom,u_nom)` 更新权重并归一化，然后把新观测 append 到每条路径；已遮挡历史仍由各路径样本表示为不确定量，不回填 heldout truth。Gaussian ARX/filtered-LDS 可用其等价解析条件更新。此为未来评估的通用 assimilation 定义，不表示已有 particle-filter 实现；不使用返回时点之后的未来观测或 smoother。报告权重退化/assimilation failure，不作 oracle 修复；再逐步报告全向量预测分布/coverage recovery，与全观察 persistence/ARX/filtered-LDS 同点比较。
- 若另做 latent state-space 版本，主项只能是 filter（只看过去观测）；smoothing posterior（看未来）单独列为泄漏参照，不作在线结果。posterior-mean jump 仍不是通用 innovation。
- 预先列出不同 mask episode 与 cycle-level predictive scores、PIT/coverage、mask结束后恢复曲线及不确定度；不设任意秒数外的统一通过阈值、不挑最好 mask/动物。

### Falsifiers / 解释上限

- 若模型在缺失期明显 miscalibrated 或恢复不优于简单 persistence/ARX，说明当前预测器在该 outage setting 不够；不是“系统无状态”。
- 若恢复较快，也仅表示该 processed observation forecasting 设置恢复较好，不能推为机制鲁棒或观测器能恢复缺失生物神经元。
- 上游存在全迹标准化/去趋势，滤波/填补的精确 causal support/边界未知；对处理后 `Y` 做 mask 仍可能保留来自原始未遮挡邻帧/全迹统计的信息。故本卡是 **retrospective processed-signal occlusion robustness**，不是严格 causal/online outage test。raw channel/movie 不要求、也不会索取。
