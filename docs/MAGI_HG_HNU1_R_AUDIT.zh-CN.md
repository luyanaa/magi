# MAGI-HG HNU1-R-Audit｜人脑外部确认管线的会话因果秩序与供体依赖审计（预注册方案）

`scored=false` · `promotion="none"` · `retrospective=true` —— 纯审计轨道，不产生任何分数裁决，不改写 [HNU1-R 冻结协议](../results/magi_hg/hnu1_r_v1_protocol.json)（sha256 `ff0aad87…9bc9af`）与其评分归档。

## 1. 审计对象与动机

[HNU1-R Score 管线](../experiments/magi_hg_round/hnu1_r_score.py) 的因果结构建立在两条**未经独立验证的假设**上：

1. **会话编号即时间序**：`history_sessions_ordered = [ses-1..ses-8]`、`target_sessions = [ses-9, ses-10]` 假定 ses-编号与采集时间严格同序。公开 S3 桶对象的 `LastModified` 已核实为批量上传（2016-12-07 全量齐、2017-01-12 补传），**不含采集时间信息**；BIDS 树无 `scans.tsv`/`acq_time`（404 实测）。编号-时序同序性在数据侧无直接证据。
2. **供体无关性**：`corr_swap` 臂以 LOO 方式借用其他被试的会话相关结构（25 供体平均）。裁决若对供体集合的构成敏感（个别供体主导、质量分层驱动），则"外部确认"结论的稳健性存疑。

本审计对两条假设做**可证伪的门禁检验**，并复核评分器内部的因果切分实现是否与冻结协议逐位一致。

## 2. 审计门（预注册判定标准）

### G1 会话秩序间接证据门
- **G1a 线性趋势检验**：对全部 30 被试 × 10 会话的 QC 指标（`fd_mean`、`tsnr_mriqc`、`causal_tsnr_median`、parcel 覆盖率）做会话序号（1..10）的跨被试 Spearman 相关与混合符号检验。判据：若存在显著单调趋势（`|ρ_s| > 0.3` 且置换检验 `p < 0.01`），则编号携带可检测的时间/状态漂移信息，间接支持（非证明）编号-时序同序；若无趋势，门判定为「不可判」（undetermined）而非违反。
- **G1b 会话间相关结构稳定性**：逐被试计算相邻会话（ses-k, ses-k+1）AR(1) 创新相关矩阵的 Frobenius 距离，对比非相邻对（距离 ≥ 2）。若编号同序，期望相邻对系统性更近。置换检验（会话标签重排 1000 次）给出 p 值。判据：`p < 0.05` → 编号序携带邻接结构信息（支持）；否则「不可判」。
- **G1c 文献锚点核查**：CoRR/HNU1 采集协议文档中关于会话间隔与采集顺序的记录摘录归档。此为旁证，不参与门判定。**已核实摘录（2026-12-16，冻结前填入）**：(i) Chen et al. 2015, *PLoS ONE* 10(12):e0144973「Individual Variability and Test-Retest Reliability Revealed by Ten Repeated Resting-State Brain Scans over One Month」（PMC4694646）明确描述 "each participant [underwent] an rfMRI scanning session every 2–3 days, resulting in ten repeated measurements" —— 一月纵向设计、会话间隔 2–3 天；(ii) CoRR 官方 HNU 数据描述（fcon_1000.projects.nitrc.org/indi/CoRR/html/hnu_1.html）同述 "ten scans across one month, one scan every [2–3 days]"。论文全文按 scan/session 编号 1..10 叙述并以编号序做重测信度分析（未见任何编号乱序提示）；BIDS 发布版扫描文件名 ses-1..ses-10 继承该编号。**结论**：文献旁证支持 ses-编号即采集时序（弱证据——协议级设计描述，非逐扫描时间戳），编号乱序需假设发布管线额外重排，无动机与证据。

### G2 评分器因果切分一致性门（静态代码审计 + 数值重放）
- **G2a**：`corr_own` 的 LOO-session 相关矩阵平均（K≥2）必须严格排除评测目标会话的同号历史会话——静态审查 `_fit_h1_student_t_causal` 的索引逻辑，并以合成数据重放验证：构造含泄露标记的输入，检查输出是否含标记成分。
- **G2b**：K=1 分支的标定窗口 `[60, 90, 120]` 与 `r_own_sub` 的 `ses-8[:120]` 前缀必须严格先于评测原点（最早 `o_t = 150`）——重放验证无未来信息泄漏。
- **G2c**：`_fit_local_prefix_window` 的预算窗口 `[o_t - b_tr, o_t)` 与上下文 27 TR 边界的索引算术复核（off-by-one 检查）。
- **G2d**：CRN 正态/卡方抽数的种子结构 `[seed_base(+500), s_idx, (t_idx,) k_hist, b_s, o_t]` 跨臂共享一致性——确保臂间差异不源于噪声实现差异。

### G3 供体依赖门
- **G3a 供体影响曲线**：对 `corr_swap` 的逐供体分数（评分器已逐供体计算后平均——重放提取），计算逐供体留一影响（leave-one-donor-out 对平均 joint_nll 的扰动），报告最大影响份额与影响分布的偏斜度。判据：单一供体最大影响 > 20% 总变异 → 「供体敏感」标记。
- **G3b 质量分层检验**：供体 FD/tSNR 与其影响份额的 Spearman 相关——若低质量供体系统性推高/拉低分数，「质量驱动」标记。
- **G3c 供体-受体相似度检验**：供体与受体会话相关矩阵的 Frobenius 距离 vs 该供体的分数贡献——若近邻供体贡献显著更好，`corr_swap` 结论部分归因于可匹配性而非结构普适性。

### G4 提取保真门
- **G4a**：30 被试 × 10 会话提取完整性（缓存 meta 与 manifest 对齐）、`npz_sha256` 校验、流式下载字节数与 SHA 回执。
- **G4b**：投影算子对齐质量（`epi0_dice_before/after` 分布）与 parcel 覆盖率（`covered_parcels_ge5vox`）的跨会话稳定性——若个别会话对齐崩塌，其数据进入评分池的合理性存疑，标记列出。
- **G4c**：dummy TRs 剔除与 causal tSNR 的计算口径静态审查。

## 3. 门判定汇总与报告纪律

| 门 | 通过 | 标记 | 不可判 |
|---|---|---|---|
| G1 | 间接证据支持同序 | — | 无单调/邻接信号（**非违反**：编号-时序同序既未被证伪也未被证实，评分结论的会话秩序假设降级为「合理假定」并在报告中明示） |
| G2 | 无泄漏、索引正确 | 任一子门失败 → 具体定位 | — |
| G3 | 影响分散、无质量驱动 | 供体敏感/质量驱动/可匹配性归因 | — |
| G4 | 完整性+对齐合格 | 列出问题会话 | — |

**纪律**：审计所有产出 `scored=false`；G2 若发现泄漏或索引错误，**不改写评分归档**——作为缺陷报告提交，由用户裁决是否走正式勘误流程。负结果（未发现任何违反）与正结果同等归档。

## 4. 归档

- `results/magi_hg/hnu1_r_audit_v1_results.json`（门禁逐条判定 + 统计量 + 置换检验细节）
- 运行器 `experiments/magi_hg_round/hnu1_r_audit.py`，协议 `results/magi_hg/hnu1_r_audit_v1_protocol.json`（SHA-256 冻结后方可执行）
- 报告 `docs/MAGI_HG_HNU1_R_AUDIT_RESULTS.zh-CN.md`

## 5. 范围边界

不做：HNU1 数据的重新预处理、fmriprep 管线本身审计、会话采集顺序的直接证明（数据侧不可得，已实测确认）、评分协议的任何修改建议之执行。审计的运行时预算 ≤ 2 小时 CPU；置换检验规模预冻结（1000 次）。
