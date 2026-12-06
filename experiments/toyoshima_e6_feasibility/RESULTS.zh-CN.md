# Toyoshima E6 可行性、输入几何与下一实验

_本报告整合公开文献/数据清单、本地配置数据审计与已执行的 command-only 几何计算；不报告新神经实验结果。_

---

> **结论。** 本轮检查的公开与当前配置本地数据中，没有核验到可直接替代 E6、同时具备新因果 YFP/CFP、逐图像时钟和实际命令事件时钟的同 assay 数据包；这仅描述已检查清单，不能推出全球不存在合适数据。父级授权后的五案例 command-only 矩阵显示冻结 A/B 输入特征在首 120 s 有可与任意固定 60 s 周期函数区分的形状分量；revision 4 独立数值实现与 producer 的五案例矩阵/谱/几何比较全部 `NUMERICAL_AGREEMENT`，三个 target direct-X phase-fold residuals 通过原定阈值。这只确认冻结命令数组上的几何数值一致性，不是神经 transfer 或 E6 primary 结果。真实 E6 仍被明确阻塞：当前 protocol 是 `FUTURE_DESIGN_NOT_COLLECTION_READY`、`animal_N=null`，而当前可核验证据包未提供同 assay 因果 pilot/QC 与同步 clocks。

## 证据到实验的路径

```mermaid
flowchart LR
    accTitle: Evidence To E6 Experiment
    accDescr: Literature and data inventories delimit what can be reused; the command-only calculation tests finite input geometry but does not test neural transfer, which still requires a new causal assay and synchronized clocks.

    literature[论文与公开文件清单] --> data_audit[本地与公开数据可用性边界]
    data_audit --> geometry[五案例连续时间命令几何]
    geometry --> h_transfer[窄化的 H_transfer 预测]
    h_transfer --> requirements{新测量前置条件已满足？}
    requirements -->|否：当前状态| blocked[真实 E6 仍阻塞]
    requirements -->|满足后| experiment[独立动物 source/held-out E6]
```

## 文献与现有数据

### 论文支持什么、不能替代什么

- **Toyoshima et al. (2024)** 报告 25/50 mM 盐刺激每 30 s 切换的名义 60 s 周期，并说明 YFP/CFP 旧信号经历平滑、异常点处理、漂白趋势处理与整迹线缩放；这些方法不等于新 E6 所需的因果在线 Y，也不提供实际命令事件日志/逐图像时间戳。论文给出的近似采集速率不能替代同步实测 clock。[^1]
- **Suzuki et al. (2008)** 的 ASE step 响应和幅度饱和提示“纯线性标量增益”应作为受限预测器，而不是既定生理规律；研究条件/报告器不是 E6 新因果通道。**Kato et al. (2014)** 在 AWC/ASH 研究中用刺激通道 fluorescein 作为输入代理，是测量方法先例，不能把其神经元、参数或数据移给 ASE/NaCl。[^2][^3]
- **Bokman et al. (2024)** 的公开方法是一次 ON 与一次 OFF step；刺激中的 rhodamine 用于核验切换，不等于测得鼻尖浓度，也不具备 E6 多切换时序。其 OSF 页面公开一个 ZIP 清单，但 ZIP 内部内容/时钟未在本轮下载检查。[^4]
- **Borghesi et al. (2025)** 区分 classical PE（所有移动固定长度窗口上的一致下界）与 Willems finite-data WPE。这里审计的是冻结回归特征在指定有限窗上的 Gram/rank，不证明 classical PE、WPE 定理条件或神经参数收敛。[^5]

### 可见数据清单与时钟缺口

| 已检查对象 | 可确认内容 | E6 限制 |
|---|---|---|
| 配置的 Toyoshima salt 数据 | 24 条记录、21 个动物，动物 15/17/23 各有重复；是已处理 YC2.60 YFP/CFP 比值。fps、首刺激帧、周期表值及 `stimulus_trials` 帧区间是样本/逐记录元数据或由其生成的名义 row-clock schedule。 | 统一 manifest 中 source-level 字段 `source_timestamp_start_s`、`source_timestamp_end_s`、`source_stim_event_count`、`source_stim_valid_event_count` 均为空（非空记录数 0/24）；这些是源级起止/事件计数 metadata，不是逐图像时间戳列。另在实际配置根检查中未找到 per-image timestamp arrays 或同步实际命令事件日志；`source_lineage_review.json` 也记录没有独立逐帧时间戳。旧记录仍是全迹线非因果处理值，且没有 raw channels/images 可重建新因果读出。**Raw 双通道不是 E6 的通用额外门槛**：经验证、可审计的 causal per-frame YFP/CFP ratio 可用，保存 raw channels 只是 RECOMMENDED；但这批旧记录没有可核验的因果逐帧读出/事件时钟，因此不能作 E6 训练或留出集。[^6] |
| Figshare 21968078 与 24623805 | 前者公开 whole-brain activity archive 清单（`normalize1_withoutremove.zip` 278,922,257 B、`20221118freezed.7z` 2,589,104,979 B）；后者为同一研究补充分析材料，`File7_Data.zip` 388,276,715 B。[^7] | 文件清单没有证明内部含 raw YFP/CFP、逐帧时间戳或控制器事件时钟；大档案未下载。补充材料不是独立新队列。 |
| OSF 36ny5 / Bokman | public 条目列出单个 `Sensory-encoding-main.zip`，23,949,701 B。[^4] | ZIP 未下载检查；不能对其内部时钟/变量作无数据断言。论文阶跃 protocol 不是 E6 多驻留对照。 |
| Xue et al. (2025) 官方 Source Data | 官方 workbook 已取回（1,108,053 B），只检查工作表名称；文章使用 GCaMP6s 与手动 25/75 mM 条件。[^8] | 不是 YC2.60/25–50 mM E6 原始输入—输出包；未读取或分析 workbook 结果值，也未验证 raw channels/events。 |

原始公开 API/文件响应、请求键、日期、HTTP 状态、字节数和 SHA-256 保存在 [`literature/retrieval_manifest.json`](literature/retrieval_manifest.json)；claim/source 定位见 [`literature/EVIDENCE.zh-CN.md`](literature/EVIDENCE.zh-CN.md)。另一个本地只读 inventory 记录了上述配置路径与逐记录字段，并明确没有读神经数组或运行 response analysis：[`local/DATA_READINESS.zh-CN.md`](local/DATA_READINESS.zh-CN.md) 与 [`local/configured_data_inventory.json`](local/configured_data_inventory.json)。这些范围都不是“全球没有数据”的证明。

## 冻结输入上的实际数学审计

父级 GO 后运行了 [command-only producer](identifiability/command_geometry.py)，结果 [`identifiability/command_geometry_result.json`](identifiability/command_geometry_result.json)（SHA-256 `533210035dd882e5b97ca8d38e8e92341fa14e38bfd439905e138b019710466a`）。独立第二实现 revision 4 仅把三个 target 的 direct-X phase-fold 恒等式改为 stdlib Decimal 80 位直接事件卷积；`T=Decimal.from_float(node_t)` 且右半点用精确 `T+60`，边界/命令/τ按整数，残差计算后才转 Float64 做外积；稳定 `v`/Gram 路径和全部阈值不变。计算前绑定 checker SHA `d63a30bfede23b37fe4b673fa41349be9a910c254e85b6c1fe0d606222a5d458`。结果 [`independent/command_geometry_independent_result_revision4.json`](independent/command_geometry_independent_result_revision4.json) SHA-256 `22f98fc9b8a97d9f8cac5695ae476665f69a5a859fdd1cebf3615694200227f3`，diagnostics/comparison receipt [`independent/command_geometry_independent_result_revision4.json.diagnostics.json`](independent/command_geometry_independent_result_revision4.json.diagnostics.json) SHA-256 `d208a1056f7f4d1fa489641bcd4bf8b9545b854328724ff3e1f873bf3a0883a3`。完整 CLI 为 `NUMERICAL_AGREEMENT`（exit 0）：self-audit 43/43、五 case 比较全通过、1685/1685 数值项有限。最大矩阵 Frobenius 差 `3.208633511439223×10⁻12`、最大相对 `G_R` 差 `8.252668718794927×10⁻15`、最大谱绝对差 `1.2356782264077992×10⁻13`；三 target phase-fold 相对残差 periodic `1.8339263819544281×10⁻16`、A `3.7910141895469204×10⁻17`、B `1.1331100862175846×10⁻16`。revision 4 删除了 `matrix_compare` 说明文字的精确字符串 pass/fail 判据；保留数值矩阵、谱、rank、PSD、单位与来源比较。τ=1 的极小平方尾仍由已有 analytic log bound 表述，不声称 Float64 外积捕获了其全部显著位。revision 3 mismatch 与失败轨迹仍在 changelog/独立结果文件中保留。

对 target 首 120 s，`G_R=½∫D Dᵀdt` 度量命令滤波形状落在任意固定 60 s 周期函数空间之外的能量，分母 `G_C` 是总中心化形状能量。数值广义谱与 `||G_R||F` 为：

| target | `||G_R||F` | `λ(G_R,G_C)` ascending |
|---|---:|---|
| periodic | `2.75295118×10⁻13` | `−9.06×10⁻28, −4.98×10⁻29, 2.45×10⁻31, 1.28×10⁻29, 1.31×10⁻11` |
| A | `32.08081870` | `0.214228, 0.249998, 0.251146, 0.484322, 0.864944` |
| B | `31.65835712` | `0.220734, 0.243650, 0.250415, 0.428522, 0.884520` |

A/B 的五个方向均有非零 clock-space 外几何分量，广义特征值在 `[0,1]` 内；因此预定的非周期 A/B 输入确实提供了一个有限窗口设计上的 clock 对照。periodic 也不是严格有限历史零残差：其广义谱的微小负值小于预定 `1.11×10⁻13` roundoff bound，`G_R` 范数非零；`G_R[f1,f1]` 的真实有限尾平方在 binary64 下溢，natural-log 绝对界为 `−901.38629436112`。不得把浮点零解读为精确 clock alias。

该点与独立符号推导及独立第二数值实现分开报告：解析预测 `rank(G_R,A)=5`、`rank(G_R,B)=5`、`rank(G_R,periodic)=4`，五个有限窗均 `rank(G_C)=5`、`rank(G_aug)=6`；这是冻结命令/零初态函数空间的条件性定理，不是数值矩阵秩或 plant claim。[解析 proof](independent/PRESCORE_RANK_PROOF_REVIEW.zh-CN.md)。revision 4 的五案例第二实现对 producer 的数值矩阵/谱/几何比较全部通过；这只是代理计算的数值一致性，不是外部人工审核或神经/动物实验结论。producer 的瞬态相对误差、有限窗 Gram 条件与多阈值 rank 见完整 JSON。

## 窄化的 H_transfer 与真实下一步

**可检验的 H_transfer（观测模型层面）**：在共同 420 s 历史、同一新的因果在线双通道测量契约下，由 source-training 动物冻结的有限输入模型（`[u,f1,f3,f10,f30]`）在动物完全不重叠的 held-out A/B 首 120 s 上，是否比冻结的 phase/clock 竞争器更好地预测 YFP/CFP 观测读出。`offset_only` 固定 `g=1` 且仍含输入，不是 no-input 模型。命令几何不是 primary win，也不预先给 A/B 选胜者。

- 若冻结 input predictor 在可评估的新记录上胜出，最多支持这个有限 predictor 的命令→可观测测量系统短时迁移；不能证明内在神经机制、固定共享核或输入必要性。
- 若可评估但没有优势，只削弱该冻结 predictor，不否定所有输入动力学。若 clocks/QC/读出不合格或对比不可估，不能按零增益、无迁移或等效处理。
- command-only rank/clock 几何不能区别固定共同核与随时间变化增益/适应、非线性、递送延迟/剂量差、报告器动力学、漂移、身份/通道错误或新旧预处理差异。没有噪声、动物间方差、统计功效、动物 N 或全局科学接受门槛结果。

### 仍缺少的 E6 执行前置条件

真实 E6 在当前仍为 `FUTURE_DESIGN_NOT_COLLECTION_READY`、`animal_N=null`。可开始的最小可执行路径需要先取得：

1. 同 assay、可审计的因果逐图像 YFP/CFP 测量 pilot/QC。经验证的 causal per-frame YFP/CFP ratio 可作为读出；保存 raw 双通道是推荐做法，只有在需从通道重建该读出时才需要，**不是普遍额外门槛**。旧的全迹线非因果处理值不能代替新因果观测。
2. 每张图像 acquisition timestamp 与每次实际命令浓度转变的同步事件时戳；名义 4 volumes/s、首帧或 row-clock 不能替代。
3. 可审计的 channel/identity、读出有效性规则、命令递送与时钟 QC，以及 day/batch/组间 assignment 可行性证据。对“命令→观测读出”黑箱预测，不要求 nose-tip 实测浓度或 reporter calibration；若主张 intrinsic neural dynamics/实际剂量，则这些将成为额外证据要求。
4. 人类确定主要比较所需的精度/最小效应与基于 pilot 的动物数依据，并解决适用 oversight；不得从本次数学结果臆造动物 N 或审批状态。

这些 prerequisite 满足后，才执行冻结 E6 的动物分离 source/held-out 与首 120 s primary；后 420 s 保持 secondary，既有 schedule、ridge、主要对比和纳入规则不因几何值而优化。本轮只计算冻结 command arrays 的几何，没有处理 neural response data，也没有执行硬件或动物采集。真实 E6 response-level 分析仍因缺少真实同 assay 因果 pilot/QC、per-image timestamps 与同步实际 command-event timestamps 等输入数据而受阻；适用 oversight 是实际采集的独立前置事项，本次 command-only GO 不代表动物/伦理/发表审批。

## 复现与来源

- 运行时间、实际 CLI、hash binding、代理静态字段核对（未运行 JSON-Schema validator）与变更记录：[`identifiability/REPRO_CHANGELOG.zh-CN.md`](identifiability/REPRO_CHANGELOG.zh-CN.md)。这是代理字段检查，不是外部人工审核；未安装或执行 jsonschema/check-jsonschema/ajv。
- 冻结数学卡：[`identifiability/PRESCORE_CARD.zh-CN.md`](identifiability/PRESCORE_CARD.zh-CN.md)；机器 schema：[`identifiability/result_schema.json`](identifiability/result_schema.json)；protocol 仍以 [`../toyoshima_state_recency_design/protocol.json`](../toyoshima_state_recency_design/protocol.json) 为准。
- 本次公开检索不是系统综述；证据只支持上述具体 assay/数据清单边界。公开引用见脚注，逐 claim 定位、响应摘要与限制见 `literature/EVIDENCE.zh-CN.md`。

[^1]: Toyoshima et al. (2024), “Ensemble dynamics and information flow deduction from whole-brain imaging data,” PLoS Computational Biology 20:e1011848. https://doi.org/10.1371/journal.pcbi.1011848 ; full text https://pmc.ncbi.nlm.nih.gov/articles/PMC10942262/.
[^2]: Suzuki et al. (2008), “Functional asymmetry in Caenorhabditis elegans taste neurons and its computational role in chemotaxis,” Nature 454:114–117. https://doi.org/10.1038/nature06927.
[^3]: Kato et al. (2014), “Temporal responses of C. elegans chemosensory neurons are preserved in behavioral dynamics,” Neuron 81:616–628. https://doi.org/10.1016/j.neuron.2013.11.020.
[^4]: Bokman et al. (2024), “Intricate response dynamics enhances stimulus discrimination in the resource-limited C. elegans chemosensory system,” BMC Biology. https://doi.org/10.1186/s12915-024-01977-z ; OSF record https://osf.io/36ny5/.
[^5]: Borghesi et al. (2025), “On Sufficient Richness for Linear Time-Invariant Systems,” arXiv:2502.04062. https://arxiv.org/abs/2502.04062.
[^6]: Parent-reviewed local inventory: [`local/DATA_READINESS.zh-CN.md`](local/DATA_READINESS.zh-CN.md) and [`local/configured_data_inventory.json`](local/configured_data_inventory.json); exact files/configuration scope is limited to current configured local roots.
[^7]: Figshare API records: https://doi.org/10.6084/m9.figshare.21968078 and https://doi.org/10.6084/m9.figshare.24623805.
[^8]: Xue et al. (2025), “Calcium levels in ASER neurons determine behavioral valence by engaging distinct neuronal circuits in C. elegans,” Nature Communications. https://doi.org/10.1038/s41467-025-57051-x.
