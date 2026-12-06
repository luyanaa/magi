# E5 真实数据执行结果（revision_2）

**状态：** revision_2 smoke、原始 full-run 当时的 20/20 records 与 220/220 cells，以及后续同冻结实现 verification repeat + no-refit replay 均实际完成。原始 full-run 目录现已缺少大部分逐记录文件；没有恢复或重建旧文件。当前可移植的完整逐记录证据来自新 verification run 的归档。独立审计已报告 `PASS_NUMERICAL_AUDIT`（6,286,748 checks、0 failures）；这是数值验证，不是科学接受、因果结论或 human approval。verification repeat 不是独立生物重复或 blinded outcome。

## 执行与来源

- 冻结科学输入：protocol `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf`；独立 audit plan `8fc703c0e96b71abbd9482aea1db02419b8d14311efbdd61814bb389c17cf3a7`。两者未改。独立数值回执 `../independent/audit_receipt.json` SHA-256 `209fa95ebc03d8f1e724bd92d04306943b525b7d11889c91df9471d951a2c13d`；reviewer-owned 报告 `../independent/INDEPENDENT.zh-CN.md`。
- revision_2 唯一实现修复：从冻结 `targets[].aliases` 注册逻辑别名 `early/ell5 → early/onset_bridge`；每记录仍为 11 个物理 score cells，没有第 12 个评分单元或重复拟合。
- v1 原始实现、`pure_core.py`、freeze 和失败 smoke 均保持原样。v1 sample9 的新校准拟合、预测和 scores 曾在 RAM 中计算后触发 `KeyError ('early', 'ell5')`；`completed_records=[]`，其 `records/` 目录为空，未持久化或检查 scientific scores。该暴露及 v1 run-state 原文均由 revision_2 freeze 绑定；revision_2 freeze 只先于 revision_2 的运行，不声称先于所有 E5 计算或盲化。
- revision_2 preflight：`preflight_01.json` SHA-256 `e85f9699b231e552cc333ce5dca8f8275f56765f530578979247f26703883c45`；452,655 checks、0 failures；20 records/17 animals，AN0 12 records/11 animals，AN1 8/8；220 cells、141 unique calibration blocks、60 target windows。旧 source/calibration/prediction bridges、prefix normalization 和 truth 数值差异为 0；匹配 NaN 单独计数。
- revision_2 freeze：`freeze_manifest.json` SHA-256 `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972`；`verify_freeze()` 通过。冻结实现 SHA-256：driver `416e77cf1d03523d0f26254e7ead002abff3ae46af85a942842c375d7fa7da18`，source plan `dfeb0038e92342247a53d54f867382ec046e195a7246ebf7abb089502133d1e3`，execution contract `248ee6db087d533f747eeaac4800061346c878c0cbd944b1facbd0213c2ecd04`，copied helper `545efd88c30db27d0b35112b6d1011292c33dcdc437b4d271e358e8a1278cef3`。

## 本次实际执行的冻结 E5 卡

- 主要身份是 ASEL、ASER、BAGL、BAGR；其他命名 neuron 仅按冻结 secondary groups 报告。读取的是既有 processed YFP/CFP ratio snapshots，按 nominal row-clock 做 same-time target evaluation；不是原始成像/新因果数据，也不是 10 s forecast。该时钟不是逐帧真实时间或生物 onset。
- 每个校准和目标测试均为两个完整名义周期（各 120 s）。ell=1/3/5 表示校准结束至测试开始之间分别 1/3/5 个周期，即 60/180/300 s；区间顺序是 END-calibration → START-test。late target 最旧的 ell=5 校准从 cycle 4 或更晚开始（按冻结 cycle indexing）。
- donor β 与 prefix Y normalization 均冻结；未重估 donor source。`offset_only` 是 $A_d(t)+K_d(t)+c$ 且 $g=1$，保留固定 donor 输入 $K_d$，不是 no-input。`phase_template_control` 使用冻结的 60 s sine/cosine clock harmonics 1/3/5 template，目标校准 offset 与一个 phase amplitude；它不是因果负对照。所有主要读出都是同一测试时点的预测分数。

## 实际运行覆盖

| 阶段 | 机器工件 | 覆盖与结果 |
|---|---|---|
| Smoke | `runs/smoke_20261030T040706Z/` | sample IDs 9, 1, 23, 24；4/4 records、44/44 cells；20 new calibration blocks、8 legacy calibration references、8 legacy far cells、36 new prediction cells。serialized rollup + no-refit roundtrip 为 `SMOKE_NO_REFIT_ROUNDTRIP_PASSED`；target fit calls=0，246,402 checks、0 failures；15,152,124 finite pairs 的 max absolute/scaled error 均为 0，197,687 matching NaNs 独立计数，mask mismatch/infinity 均为 0。该 smoke 明确仅为 pipeline-boundary 证据，不作 cohort 推断。 |
| Original full（历史） | `runs/full_20261030T040730Z/` | 实际 CLI 当时报告 20/20 records、220/220 cells、101 new calibration blocks、180 new predictions，manifest 状态为 COMPLETE；但当前 `records/` listing 仅见 `sample_19.json`、`sample_24.json`、`sample_24.npz`。旧 run manifest 与 animal rollup 保留，逐记录 bytes 不完整。|
| Original replay（历史） | `replay_01.json` | 当时完成 20/220、target fit calls=0、1,392,820 checks / 0 failures；其结果仍作为历史 replay 报告，但不提供缺失的 original record bytes。|
| Verification full（当前可移植证据） | `runs/full_20261030T055838Z/` | 未改 revision_2 CLI/freeze/protocol，重新执行同一 primary20：20/20 records、220/220 cells；101 new target-calibration blocks、40 legacy references、40 legacy far cells、180 new predictions。此为同一 cohort/selection 的验证重复，不是新生物重复或盲化。|
| Verification no-refit replay | `replay_02.json` | 对新 full root 实际 CLI replay：20/220；target fit calls=0；1,392,820 checks / 0 failures；96,216,436 finite pairs 的 max absolute/scaled error 为 0，1,152,808 matching NaNs 单独计数，mask mismatch/infinity=0。|

原始 `040730` records 目录当前缺失上述 40 个 record 文件中的大部分；没有触碰、恢复或重建它们。当前完整逐记录证据在 `runs/full_20261030T055838Z/portable_full_evidence.tar.gz`（756,397,232 bytes，SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`）：43 个成员包括全部 20 JSON + 20 NPZ 以及 run manifest、animal rollup、run state。独立索引/校验收据为 `runs/full_20261030T055838Z/portable_evidence_receipt.json`（SHA-256 `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`），列出归档成员 digests。43/43 成员与新 run 当前文件逐字节/哈希吻合；40/40 新 record 文件哈希匹配新 manifest，且也全部匹配旧 manifest 预期的 40 个 record digests。新旧 run manifest SHA-256 相同（`1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5`）；新旧 animal rollup SHA-256 相同（`4c765db6657f47c66f74ce0ba9d4e8fff3eccb53d26334344058ff710b936f09`），AN0/AN1 `prespecified_sensory` 子树的 2,718 个数值字段及状态结构完全相同。新 `run_state.json` 的 status/count 为 COMPLETE、20 records/220 cells，但其中 `outcome_exposure` 原文仍写“Partial revision_2 E5 outcomes persisted”；该字段随文件原样保留，不以其覆盖 manifest/CLI 的完成状态。下表及后续 primary numeric summary 以当前 portable verification run 为可复核记录来源。

## Primary sensory animal-level 结果

定义：$R=(L_{gain,5}-L_{gain,1})/L_{gain,5}$；$U_\ell=1-L_{gain,\ell}/L_{offset,\ell}$；$P_\ell=1-L_{phase,\ell}/L_{offset,\ell}$；$D=(U_1-U_5)-(P_1-P_5)$。U/P 曲线按协议采用所有三个 ell 与相关模型 arm 的共同 support；R、U1−U5、P1−P5、D 各自使用预定 joint support。先按 record/channel 求 loss，再对同 animal 重复记录在 loss 尺度求均值，然后形成 animal-level ratio/difference；`sample_23` 和 `sample_24` 因而先合成为 animal 23 的 loss。表中范围与中位数均跨定义的 animal；“正值/定义数”使用固定 eligibility 分母 AN0=11、AN1=8。D 是逐 animal 按 joint six-arm support 直接计算后汇总，不是两个组中位数之差。

**AN0（固定分母 11）**

| 指标 | animal 中位数 | 范围 | 正值/定义数/固定分母 |
|---|---:|---:|---:|
| R（late 5 vs 1） | 0.318666 | [-0.072015, 0.860652] | 9/11/11 |
| D（late） | 0.000653 | [-0.031162, 0.069092] | 6/11/11 |
| U1 | 0.287238 | [-0.051503, 0.746022] | 9/11/11 |
| U3 | 0.328422 | [-0.775983, 0.682329] | 7/11/11 |
| U5 | 0.221961 | [-3.562793, 0.638423] | 7/11/11 |
| P1 | 0.260218 | [-0.010756, 0.740760] | 10/11/11 |
| P3 | 0.305254 | [-0.739817, 0.689189] | 8/11/11 |
| P5 | 0.271572 | [-3.597133, 0.646760] | 8/11/11 |
| U1−U5 | 0.131594 | [-0.082879, 3.724976] | 9/11/11 |
| P1−P5 | 0.137322 | [-0.151972, 3.746974] | 9/11/11 |

**AN1（固定分母 8）**

| 指标 | animal 中位数 | 范围 | 正值/定义数/固定分母 |
|---|---:|---:|---:|
| R（late 5 vs 1） | 0.382601 | [-0.001379, 0.804471] | 7/8/8 |
| D（late） | -0.009710 | [-0.045691, 0.043422] | 3/8/8 |
| U1 | 0.214711 | [-0.081766, 0.607349] | 7/8/8 |
| U3 | 0.135558 | [-0.094998, 0.441763] | 6/8/8 |
| U5 | 0.082924 | [-0.047851, 0.444518] | 5/8/8 |
| P1 | 0.226988 | [-0.104171, 0.596729] | 7/8/8 |
| P3 | 0.143421 | [-0.133406, 0.424084] | 7/8/8 |
| P5 | 0.144060 | [-0.082576, 0.414478] | 6/8/8 |
| U1−U5 | 0.089031 | [-0.051029, 0.181521] | 7/8/8 |
| P1−P5 | 0.089294 | [-0.021595, 0.184116] | 6/8/8 |

### Coverage/status 摘要

- Primary `prespecified_sensory` 的 R、U1/U3/U5、P1/P3/P5、U1−U5、P1−P5、D 均为 AN0 11/11、AN1 8/8 defined，undefined causes 为空。该数不代表所有单 neuron/arm 的每个 channel 都有 support；详细 status 保留在 record JSON。
- rollup 的 per-group status counts：AN0 `all_named`/`prespecified_sensory` 各 scored=672；`ASEL_only` absent_label=224、scored=448（各指标 defined 7/11，4 个 `missing_record_support`）；`ASER_only` absent_label=168、scored=504（defined 8/11，3 个 `missing_record_support`）。AN1 四组均 scored=448；ASEL_only/ASER_only 各指标均 defined 8/8。
- AN0 的新 E5 `ASEL_only` 指标为 7/11 defined、`ASER_only` 为 8/11；对应未定义均是记录级 `absent_label` / `no_group_channel_present`：ASEL-only 缺少 sample 1、6、18、24 的 ASEL 组通道，ASER-only 缺少 sample 18、22、24 的 ASER 组通道（animal 23 的重复记录中 sample 24 缺失）。这是新 target/joint-mask animal-record support 的结果。协议记载的旧 G2 bridge support 为 ASEL 8/11、ASER 9/11，使用不同历史配对 masks；不可把旧支持率当作新 E5 coverage、重复验证或可互换分母。
- producer full-run 共 135,960 个 channel×cell×arm fit/score status 事件：133,760 fitted/scored、2,200 `unsupported_source` 并保留；独立 audit 的五个模型 arm 各为 26,752 fitted + 440 `unsupported_source`。101 个 new target-calibration blocks 的 channel×block×arm status 事件为 61,185 fitted、1,065 unestimable。它们是状态事件数，不是动物或独立 frames。

## 独立数值审计（PASS_NUMERICAL_AUDIT；非科学接受）

回执 `../independent/audit_receipt.json`（SHA-256 `209fa95ebc03d8f1e724bd92d04306943b525b7d11889c91df9471d951a2c13d`）绑定当前 portable verification run：20 records、220 unique cells，冻结 10 个 literal-case 审核项中 7 个有字面标签、3 个 absent（不当作拟合）；225/225 次 selected actual-row independent least-squares refit 成功、selected unsupported fit states=0。固定 eligible animal 分母 AN0=11、AN1=8。每 arm 有 26,752 个 fitted 与 440 个 `unsupported_source` 的 channel×cell×arm 状态。

| 比较类别 | 冻结容差（absolute + relative） | 有限值对 | 最大绝对差 | 最大 scaled 差 | 匹配 NaN 对 |
|---|---:|---:|---:|---:|---:|
| 已知特征 / truth | $1\times10^{-12}+0$ | 22,510,487 | $4.440892098500626\times10^{-16}$ | 0.0004440892098500626 | 0 |
| 参数 / predictions | $1\times10^{-8}+1\times10^{-10}$ | 89,691,711 | $2.162714451969805\times10^{-12}$ | 0.00021111522927194317 | 1,368,840 |
| losses / rollups | $1\times10^{-9}+1\times10^{-12}$ | 1,095,448 | 0 | 0 | 0 |

共 6,286,748 checks、0 failures、`additional_failures_omitted=0`；三类比较均在原冻结容差内，未放宽规则。Scaled difference 使用 $|actual-reference|/(atol+rtol\cdot\max(|actual|,|reference|))$。所有类别的 all-NaN unsupported-array count 均为 0；params/predictions 的 1,368,840 matching NaN pairs 是逐位置相同的 unsupported NaN mask。receipt 绑定 verification run manifest SHA `1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5`、portable archive SHA `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`、index SHA `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`、freeze SHA `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972`、protocol `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf` 与 audit plan `8fc703c0e96b71abbd9482aea1db02419b8d14311efbdd61814bb389c17cf3a7`。独立报告与回执：`../independent/INDEPENDENT.zh-CN.md`、`../independent/audit_receipt.json`；reviewer 已公布的实际审计命令及环境见 `RUN_REPRODUCE.zh-CN.md` 的“独立数值审计”节。

## 谨慎解释与边界

### 五项冻结假设的 E5 结果状态

| 假设 ID | E5 结果与限定 |
|---|---|
| `H_freshness` | 见上方 primary sensory 表：late R 整体偏正，描述性支持 nominal row-clock 下的同时间 operational predictive-utility 差异；D 接近零且 animal 方向混合，gain-specific 年龄证据较弱/混合。不能据此宣称 gain mechanism，也不构成零效应/等效证据。 |
| `H_settled_bounded` | 冻结命题仅称 onset 相关变化限于 cycle 0–3、cycle 4 后无可检测 readout-age effect。观察到 late R 关联只会削弱这条有界 readout 预测；不估计 settling time、不否定所有 onset 机制。 |
| `H_stationary_colored_residual` | 未解决：E5 未拟合噪声模型或测量噪声下限/残差协方差，不能确认或排除固定动力学加相关残差/局部校准噪声。 |
| `H_latent_initial_state` | 未解决：E5 未学习 $F_\theta,h_\theta$ 或 latent state；不能识别或排除固定动力学下的不同初始/适应状态。 |
| `H_clock_or_model_mismatch` | 未排除：有限 phase/drift/filterbank 预测结果不能唯一识别 clock、neural state 或 kernel；E5 不作机制归因。 |

`H_stationary_colored_residual` 的条件性数学说明（不是拟合、模拟或 E5 数据结果）：固定 $y(t)=m(t)+\epsilon(t)$，令零均值校准 offset $\hat c_C=\mathrm{mean}_C\,\epsilon$，则 $\mathbb{E}[(\epsilon_t-\hat c_C)^2]=\mathrm{Var}(\epsilon_t)+\mathrm{Var}(\hat c_C)-2\mathrm{Cov}(\epsilon_t,\hat c_C)$. 一个充分的条件性例子是残差平稳、正滞后 covariance 为正且随滞后衰减、窗口几何相同；较新的 $C$ 因而可以仅通过协方差项降低 MSE，即使 $F/\beta$ 固定。E5 没有测量该协方差或噪声下限；这不是残差假说的经验确认。此处不宣称 early/mid 单调趋势、统计零效应或等效。

### E6 下一步决策卡（未执行；当前不具备 collection readiness）

- 冻结设计问题是独立 causal pipeline 的 held-out timing transfer：source-training 与 held-out 按 animal 完全分开；同动物全部记录留在同一角色。每只动物的 420 s common preamble 包含 240 s 四周期 warm-up、120 s calibration（[240,360) s）及 60 s guard（[360,420) s）；随后 suffix 从 420 s 开始。
- 用同一 causal online-compatible measurement contract；held-out animals 分配到 matched periodic/A/B suffix，主要目标为 suffix 首 120 s。primary 对比是 frozen `input_gain` vs frozen phase/clock；`offset_only=A+K+c`（fixed $g=1$）保留输入，仅为 secondary baseline，不是 no-input。不得将 secondary 改作 post-hoc primary。
- timing / measurement / QC failure 若妨碍有效比较，E6 timing-transfer 问题为 **indeterminate**。模型特异的 support、rank 或 estimability 失败须按病例/模型明确报告，不作全局 gate。只有 measurement、timing、support 与 fit 均允许比较而 `input_gain` 未优于 phase/clock 时，才削弱预声明的 scalar-gain predictor；这不否定所有 input laws。$K$ offset 的 secondary 结果仍保持 secondary。
- collection 前仍缺 animal N（冻结方案为 null）、代表性同 assay causal-pipeline pilot、科学上有根据的 precision/minimum-effect 与 N、验证的同步 timing/QC/预处理方案、parallel-group feasibility 和适用 oversight。E7 是若另行论证才开展的独立可选中剂量非线性验证，不属于 E6 必要条件；E6/E7 本次均未执行。

## 主要机器证据

- `preflight_01.json` — SHA-256 `e85f9699b231e552cc333ce5dca8f8275f56765f530578979247f26703883c45`
- `freeze_manifest.json` — SHA-256 `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972`
- `runs/smoke_20261030T040706Z/run_manifest.json` — SHA-256 `378c367c91513c0dfd2ab3174b6106a714d5f776bebcf3ddfc75cf0381c188c8`
- `runs/smoke_20261030T040706Z/smoke_replay.json` — SHA-256 `48018ed35f21d2e56bd0c2d2a711b1b317bad92eac1884ed45fed130bf698175`
- `runs/full_20261030T040730Z/run_manifest.json` — SHA-256 `1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5`
- `runs/full_20261030T040730Z/animal_rollups.json` — SHA-256 `4c765db6657f47c66f74ce0ba9d4e8fff3eccb53d26334344058ff710b936f09`
- `replay_01.json` — SHA-256 `42d46f1d53d9167503a5b224a3f6f74bdbae431779ceebe551f5e99d3e4e5fe9`
- verification repeat `runs/full_20261030T055838Z/run_manifest.json` — SHA-256 `1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5`
- verification repeat `runs/full_20261030T055838Z/animal_rollups.json` — SHA-256 `4c765db6657f47c66f74ce0ba9d4e8fff3eccb53d26334344058ff710b936f09`
- verification repeat `runs/full_20261030T055838Z/run_state.json` — SHA-256 `758050cd4a350ae50b4446a33c19760bea82805dcd23a8ecde72a8e1d6b05a6d`
- portable archive `runs/full_20261030T055838Z/portable_full_evidence.tar.gz` — SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`
- portable index/receipt `runs/full_20261030T055838Z/portable_evidence_receipt.json` — SHA-256 `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`
- verification replay `replay_02.json` — SHA-256 `42d46f1d53d9167503a5b224a3f6f74bdbae431779ceebe551f5e99d3e4e5fe9`
- v1 provenance preserved under `../runs/smoke_20261030T035143Z/`; its immutable freeze SHA-256 is `5abbec5ea7847b7f17e215bdef122d631a5c13872a2b40674735963637b2c41c`, failed run-state SHA-256 `28bfe568343ec3d7fd5d3c3658986b7ab82553a93dcafa7fa8003e09c8a580a7`.

本报告为本地 exploratory AI-assisted 记录；不声称 human approval、authorship 或 preregistration。机器数值由 `../independent/audit_receipt.json` 与上列 run/archive artifacts 支持；`PASS_NUMERICAL_AUDIT` 不表示 human approval 或 unified scientific acceptance。independent reviewer report: `../independent/INDEPENDENT.zh-CN.md`。