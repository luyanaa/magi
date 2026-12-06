# C23：等变跨记录迁移设计

_设计冻结稿；仅规划，不训练、不评估。_

---

## 📋 目的与当前证据

C23 目标是检验：在每个目标记录独立建立的 3D calcium chart 中，来源记录学得的各向同性动力学能否迁移到真正未见的动物。独立单位是动物，不是帧、起点、神经元或记录片段。

当前归档不足以支持“未见动物”确认性结论：[`manifest.csv`](../data_ladder/c_elegans_randi/manifest.csv) 将 `subject` 记为 `randi_recording_<id>`，并重复对应的 `source_recording_id`；没有 `animal_id` 字段。记录路径和 recording ID 均不等同经验证的动物身份，因此目前最多按跨记录探索性分析。

已检查的 [`opto_events/0.json`](../data_ladder/c_elegans_randi/opto_events/0.json) 记录 `start_frame`、`end_frame`、`duration_frames`、目标索引及有效标志；这些帧注释不是预先发布的发光计划，也未给出计划发出时间、曝光/硬件时钟或与 calcium 帧的时钟溯源。事件起始帧不能单独证明刺激已发出及其实际曝光。

C0 恢复审计 [`c0v3_1_mechanism_isolation_recovered_audit.json`](results/closure/c0/c0v3_1_mechanism_isolation_recovered_audit.json) 的 `summary.ranks_meeting_both_width_algebraic_gate` 为空；其推断限定为 target-equal 描述性汇总，不提供 p 值或置信声明，且全七目标代数界不是统计保证。C0.3/C0.4 保持 HOLD；本设计不改写或推翻 C0 结论。

## 🎯 主要 chart 与等变约束

对每只动物，只用预先核验的无刺激静息前缀确定有效通道、标准化参数和自己的 PCA chart：`P = Λ^(-1/2) Vᵀ`，`z_u = P x_u`，通道方向 `v_k = P e_k`。前缀不得含刺激响应；它只定义目标 chart，不拟合目标 AR/转移系数、不调参、不提供响应标签预算。

每只动物自己的目标 chart 仍只由无刺激静息前缀建立。背景 lag 系数 `a,b` 仅从来源动物预定静息时窗估计，例如 `ẑ_(u+H)=a z_u+b z_(u−H)`。刺激核不能从恒零的静息输入识别：`K_{a,k}(u,h)=Σ_ℓ κ_ℓ r_ℓ(u,h)v_{a,k}`，其中 `r_ℓ` 只由预先签发的时序表决定并含事件 origin 项；`κ_ℓ` 与 ScalarPulse 时序核均从来源动物预定刺激训练段的已成熟残差估计。`ScalarPulse` 是无身份参数的时序项乘目标当前协变状态向量；`SourceSharedIso` 在同一背景之上加共享方向项。不得跨动物池化 PCA 坐标，也不得把独立 PCA 的绝对方向直接当作共同生理网络向量。

正交 chart 变换 `Q ∈ O(3)` 下，`z → Qz`、`v → Qv` 且欧氏损失、Energy Score 与各向同性正则保持不变。`GL(3)` 下的代数协变不自动保证欧氏目标或正则不变；除非同步变换度量，否则主要保证只声称 `O(3)` 等变。来源 Gram 按动物等权汇总并报告每动物及联合的 rank/condition；ridge 不得被解释为补造不可辨识方向。

## ⚙️ 预注册主协议

- 背景系数 `a,b` 只从来源静息时窗估计；`κ_ℓ` 与 ScalarPulse 时序核只从来源预定刺激训练段的已成熟残差估计。来源内独立 validation 与严格因果 calibration 固定 `λ` 及主臂公共概率协方差；不得从恒零静息输入识别刺激核。
- 目标静息前缀只做通道筛选、标准化和目标自身 PCA；主臂共享同一个来源标量骨干、同一个目标 chart、同一发出时可见的目标当前/滞后状态、同一事件/时间支持，不给目标刺激响应拟合预算。因此 `SourceSharedIso` 不是无目标数据的 zero-shot animal transfer：它只允许使用目标的无刺激静息前缀建立 chart，不使用目标响应标签。
- 主概率形状优先用来源估计的 `Σ_steps = C_steps ⊗ I₃`；不假设 pooled PCA 坐标。任何目标 quiet-only AR/协方差重拟合都只能另行预注册为敏感性分析，不属于主试验。
- 预测时仅将已签发的时序/靶 ID 作为可用条件；目标未来响应标签不得进入主臂拟合或选择，只用于终点计分及预先限定的次级成熟校准，且校准残差须满足 `v + 6H ≤ u`。方案、时钟映射、排除规则和分析代码须在查看目标测试响应前冻结。

```mermaid
flowchart LR
    accTitle: C23 Transfer Protocol
    accDescr: Identity and provenance eligibility is separated from endpoint evidence; failed identity limits claims to cross-recording exploration, while endpoint failure remains non-confirmatory

    source_only[📚 Fit source-only components] --> identity_gate{🔐 Animal identity verified?}
    identity_gate -->|No| recording_exploration[⚠️ Report cross-recording exploration]
    identity_gate -->|Yes| target_chart[⚙️ Build target quiet-prefix chart]
    target_chart --> shared_arms[🔄 Apply matched frozen arms]
    shared_arms --> event_score[📊 Score held-out event support]
    event_score --> endpoint_gate{🎯 Preregistered endpoint met?}
    endpoint_gate -->|Yes| confirmatory_report[✅ Confirmatory report]
    endpoint_gate -->|No| nonconfirmatory_report[📋 Non-confirmatory report]
```

## 🧪 比较臂与支持
下表为五个核心比较臂；`ScalarPulse+8` 只是 `SourceShared+8` 的等预算次要副臂，不构成第六个确认性假设。

| 臂 | 冻结定义 | 解释边界 |
| --- | --- | --- |
| `ScalarPulse` | identity-blind 来源标量核；脉冲时序与目标局部 `z_u`、`Δz_u` 协变交互 | 强主比较基线；不共享目标绝对方向；`ScalarPulse+8` 仅作 `SourceShared+8` 的预算匹配副臂 |
| `SourceSharedIso` | 同一标量骨干上的来源共享各向同性 `Kκ` | 主要迁移臂 |
| `SourceShared+8` | 额外加入最早 8 个完全成熟且合格的目标事件标签 | 次要弱标签臂；只与 `ScalarPulse+8` 作等预算子比较，不作主证据 |
| `TargetTrained` | 用目标早期标签训练 | 仅标注预算基准，不代表零样本迁移 |
| `TargetDirectionMatchedShuffle` | 相同滤波器与时间下打乱方向对应 | 方向机制负对照 |

主终点为 `W_24` 事件起点、步长 2/3/4 的 9D 多变量 Energy Score；每只动物先汇总同支撑差值，再按动物配对 bootstrap。`W_46`、NLL、MSE、平均边际覆盖、Mahalanobis joint χ²₉ 覆盖分别为次要结果；边际覆盖与联合覆盖必须用不同字段报告。C22 概率与机制门分别判定；no-self 仅在 C22 合格后作为机制补充。

确认性条件预先定为：真正未见动物上的 `ΔES = ES(SourceSharedIso) − ES(ScalarPulse)` 配对 bootstrap 95% 上界 `< 0`；`Δ_cal = |joint90_SourceSharedIso−.90| − |joint90_ScalarPulse−.90|` 的同类上界不超过 `0.05`。来源记录支持量决定预注册的最小支持下界；当前没有已核实的外部独立动物数，故样本数/支持阈值暂不填写，不能事后按结果放宽。起点不是独立样本，bootstrap 单位必须是动物。

## 🔐 新数据与判定门

确认性试验前需取得并冻结：可审计的 animal/session 身份映射；计划脉冲的预先发布版本及实际发出/曝光记录；硬件触发、stimulus 与 calcium 帧的时钟溯源/误差界；真正无刺激的目标前缀；同批次 sham/no-light 与 artifact 读数；预定义缺失、污染、失效和排除规则。以动物为区组，在动物内平衡/随机化刺激方向、时序和 sham；记录随机种子、采集批次并按动物报告支持量。若没有 artifact/sham 对照，结论只能是观察性迁移，不作刺激机制因果解释。

当前身份只到 recording ID，因此不得把留出若干记录称为留出动物；新数据身份及暴露/时钟 provenance 核验通过后，才由来源支持分布冻结样本量与下界，再预注册并运行。C24 保持 HOLD；`H_a/K` 辨别偏置更新及 `B-P` 历史状态充分性均另立问题，不纳入 C23、不执行。