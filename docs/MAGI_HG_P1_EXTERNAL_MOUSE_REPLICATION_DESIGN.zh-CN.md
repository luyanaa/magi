# MAGI-HG P1 External Mouse Replication — 冻结设计稿

状态：冻结后执行；`scored=false`，`promotion="none"`。
本文件冻结的是**独立动物复现的最小模型与最小评价协议**，不是对既有 P1/P2/M3 归档的重打分，也不是新实验室队列声明。

## 1. 目标与四项预注册检验

在新协议下，对一组与既有 7 只 panel 动物**无重叠**的 6 只 IBL Brain-Wide Map 小鼠，统一使用 250 ms 计数面板（`dt=0.25 s`）、`k=4` Poisson 潜态 LDS 与相同冻结评价几何，检验：

- **T1 250 ms 共享潜态跨单元预测收益**：完整非探针池（28 单元）拟合的 PLDS，对 12 个探针单元在 1 s 视界的预测 NLL，是否低于仅用该探针自身计数的匹配拟合历史基线 C2（direct multi-step log1p count GLM，lags=4）。
- **T2 动态潜态相对匹配历史基线的优势**：同一潜态模型相对匹配 EWMA 基线 C1 的 1 s NLL 差；另报 `min(C1,C2)` 作为敏感性只读对照。
- **T3 小预算观测饱和与任务导向选择收益**：非探针池预算 `k in {8, 16, 28}`；`k=28` 为全池参考；`k=8,16` 比较基于冻结全池冻结探针解码器的 task-Riccati 贪心顺序与 `RANDOM_REPS=2` 个嵌套随机子集（同种子规则）的探针 1 s NLL，并报告 8→16→28 的边际改善（饱和读数）。
- **T4 多神经元联合预测分布、协方差和自由生成路径统计**：在 1 s 视界上比较预测与经验的 12 探针联合协方差/相关结构、energy score 与独立边缘重排对照；对全池 PLDS 做 128 条独立平稳自由生成路径（280 bins），比较均值率、Fano 因子、lag-1 自相关和跨探针相关矩阵。

## 2. 队列、独立性与披露边界

### 2.1 冻结队列

来源：`results/magi_hg/m3_ibl_short_replication_v1_split.json`（SHA 冻结于协议）中已由 M3 协议完成工程筛查的 6 只 eligible 动物，顺序与 M3 `subjects` 完全一致：

| animal | 第一相位半开窗 `[s0,s1)` s | 用于本协议的 720-bin 窗 |
|---|---:|---:|
| `ZM_2240` | `[30,210)` | `[30,210)` |
| `ZFM-02373` | `[60,240)` | `[60,240)` |
| `UCLA034` | `[30,210)` | `[30,210)` |
| `ZM_2241` | `[30,210)` | `[30,210)` |
| `CSH_ZAD_029` | `[90,270)` | `[90,270)` |
| `KS094` | `[180,360)` | `[180,360)` |

每个冻结窗长度为 180 s；在 250 ms 分箱下恰为 720 bins：前 440 bins 为 fit 窗，后 280 bins 为 eval 窗。只使用**第一相位窗**；M3 的另外两个相位不进入本协议。窗口起点与 M3 `windows_s_half_open[0]` 精确一致，不额外打开事件字节之外的数据。

### 2.2 独立性核对

- 6 只动物集合 `{ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094}` 与既有 7 只 panel `{CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048}` **交集为空**；M3 协议已排除旧 6 只与 `CSHL052`（`behavior_or_anchor_gate_fail`），本协议再次机械核对。
- 6 只动物来自同一公开 IBL Brain-Wide Map release，不是新实验室或新采集实验；该披露与 M3 协议 scope 一致。M3 冻结协议原文明确：
  > "Independent-animal repeat of the secondary short-time contrast in the same IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no online release-clock, cross-animal fit, behavioral predictor, generation, H0 or Blind-6 access, or changes to existing artifacts or strategies."
- 因此本协议只声称“**同一公开 release 内与 7-panel 无重叠的独立动物上重新冻结端点的复现检验**”，不声称跨实验室独立队列或 M3 外部队列；不引用 M3 结果作为本协议证据。
- `m4_ibl_source_audit_v1_results.json` 的 `certified_source_side_partitions=0` 针对“源侧隔离 fit/outcome partition”的审计要求；本协议与既有 P1/P2 一样使用同一会话时间切分（fit 440 bins / eval 280 bins），不要求源侧分区，但披露这一边界，不把同会话时间切分称为源侧隔离。
- 既有 M3 scope 限定其 assay 为 1000/250 ms 区域率对比、k=2 与 3 相位结构；本协议重新冻结 250 ms、k=4、跨单元/历史基线/观测缩放/联合分布端点，不复用 M3 评分结果或 M3 assay 端点。

### 2.3 单元面板与探针池

- 面板由 M3 已冻结的 `panel`（每鼠 20 Isocortex + 20 TH，共 40 单元）固定；runner 从新读取的第一相位事件重放 `fit_panel`，并逐单元 ID、每区域 fit 事件数和守恒关系核对必须与 `m3_ibl_short_replication_v1_results.json` 逐项一致。
- 探针/池划分继承 P1/P2 冻结规则：`default_rng(4242).permutation(40)[:12]`（单位顺序为 Isocortex 20 个随后 TH 20 个），得到探针索引 `[12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8]`，其余 28 个为拟合池。
- 探针单元永不进入 PLDS 拟合；探针解码器在 fit 窗后验均值上以 ridge=`1e-6` 拟合，仅为评价适配器（G-NLB 检查其不泄漏进 PLDS 参数）。

## 3. 数据读取、缓存与取数预算

- sidecar（`ap_meta, sync, trial, bpod, wheel_t, wheel_x`）只从既有只读缓存 `~/Library/Caches/magi-hg/ibl-m3-short-replication-v1` 读取；逐文件 SHA 必须与 M3 split 收据一致，离线 client 必须 `GETs=0`。
- 事件 payload（`passingSpikes.table.pqt` 的精确字节范围）不在既有缓存中；本协议使用新建最小范围客户端，允许的 URL 与 Range **仅限** `m3.range_plan` 由冻结 M3 split row 生成的 `range_plan` 白名单；只允许访问官方 bucket（`https`）且 URL/字节范围必须精确命中白名单。
- 新事件缓存目录：`~/Library/Caches/magi-hg/p1-external-mouse-replication-v1`；不修改既有 M3 缓存与任何归档。每鼠记录 `GETs/bytes/offline_GETs`；每鼠 `GETs <= len(allowed)+4`、`bytes == selected.projected_bytes`，总预算等于 6 鼠 `projected_bytes` 之和（`113,434,412` 字节）。超出预算或任何范围失败即 G-DATA 失败，不静默降级。
- M3 冻结 split 的 `projected_bytes` 与 `planned_ranges` 是唯一取数依据；本协议不新增 metadata 筛查、不打开其他 subject/window、不读取行为预测器、不访问 H0/Blind-6。

## 4. 最小模型与评价几何

- 时钟/分箱：`bin_ms=250`，`dt=0.25 s`；`fit_bins=440`（`[0,110) s`），`eval_bins=280`（`[110,180) s`），总计 720 bins；与既有 P1 的 720-bin 长度对齐但窗口绝对时间由每鼠 M3 第一相位决定。
- 模型：Poisson PLDS，`k=4`，`m6_plds.fit_plds(Yfit[:, subset], d=4, dt=0.25, arm="poisson", EMCFG, rng)`；固定 `EMCFG={"max_iterations":150,"rel_tol":1e-5,"spectral_cap":0.995}`。拟合只使用 fit 窗 440 bins 与对应池子集计数；eval 窗不参与任何参数/基线拟合。
- 冻结评价几何：`lags=4`, `horizon_bins=8`（2 s），1 s 汇报视界 `H1s=4` bins；`n_origins=48`，绝对 origins `r0 = 480, 484, ..., 668`（步长 4，位于 eval 窗且 `r0+8 <= 720`），48 段 1 s 视界窗恰为不重叠的 4-bin 段。
- PMF 评价：起点状态为 `r0-1` 的后验；调用冻结 `p2_obs_scaling.score_cell_e_real` 的 `N_GRID=200`, `MC_DRAWS=256`, `MC_SEED_BASE=90601`, `MC_SEED_STRIDE=7919`，按钉住的原点循环种子规则；每个探针 1 s NLL 为 48 origins × 前 4 bins 的平均。风险均以 nats/bin 计，差值定义为 `baseline - PLDS`（正值表示 PLDS 更好）。
- 匹配历史基线：C1（逐单元 EWMA，halflife 网格由 `m6_1a_machinery_v3.ewma_select_halflife` 仅在 fit 窗探针计数上选择，因果状态在完整 720 bins 上推进，预测用 `p2_cosmoothing._ewma_predict_nll_safe`）与 C2（逐单元 direct multi-step log1p count GLM，`mach.fit_direct_multistep(Yfit[:,probes], dt=0.25, lags=4, horizon=8)`，特征为 `log1p(y(t-l-1))`）。C0 齐次 Poisson 仅报告为参考。
- 随机种子规则：所有种子由 `sha256("magi_hg.p1_external_mouse_replication.v1|" + "|".join(parts))` 前 12 hex 取模 `2**31` 生成；全池拟合 `("fit","full",animal)`；小预算子集 `("fit",animal,strategy,rep,k)`；随机嵌套顺序 `("rand",animal,rep)`；联合预测/自由生成各自钉住 `("joint",animal)`/`("gen",animal)`。种子规则与全部几何写入冻结协议。

## 5. 四项检验的具体端点与分支规则

### T1 跨单元共享潜态收益

- 动物主端点：`delta_cross_1s = mean_{probe∈12}(risk_C2_probe - risk_PLDS_full_probe)`。
- 分支规则：若 6 只动物中 `>=5` 只 `delta_cross_1s > 0` 且队列均值 `> 0`，标签 `cross_unit_supported`；否则 `cross_unit_not_supported`。
- 同时报告 2 s 端点、探针分布与每鼠 per-probe 明细；不做事后显著性声称。

### T2 动态潜态 vs 匹配历史基线

- 动物主端点：`delta_dyn_ewma_1s = mean_{probe}(risk_C1_probe - risk_PLDS_full_probe)`。
- 分支规则：同 T1（`>=5/6` 正且均值正）：`dynamic_vs_ewma_supported` / `dynamic_vs_ewma_not_supported`。
- 只读敏感性：`delta_dyn_cbest_1s = mean_probe(min(risk_C1,risk_C2) - risk_PLDS_full)`；不参与分支判定。

### T3 小预算观测饱和与任务导向选择

- 池大小网格固定 `k_grid=[8,16,28]`；`k=28` 的全池拟合与 T1/T2 是同一个冻结 `full` 拟合。
- 对 `k=8,16`：task 顺序来自冻结全池 `full` 拟合的 `p2_obs_scaling.riccati_greedy_order`（以 `build_w_task(A, W_probe_full, h1s=4)` 和 `effective_noise` 构造任务权重），取前 `k` 个（排序后作为子集列索引）；随机嵌套顺序用 `p2_obs_scaling.random_nested_order(pool, seed)` 的 2 个独立重复取前 `k`。每个子集重拟合 `k=4` PLDS（相同 EMCFG）并重新拟合探针解码器、在同一 origins 评分。
- 动物终点：
  - `delta_task_vs_random_1s = mean_{k∈{8,16}} mean_{probe}(mean_{rep} risk_random(rep,k,probe) - risk_task(k,probe))`；正值表示 task 选择更优。分支规则：`>=5/6` 正且均值正 → `task_selection_supported`，否则 `task_selection_not_supported`。
  - 饱和读数：`task_risk(k)` 为探针平均 1 s 风险；`rel_gain_8_16=(risk8-risk16)/risk8`，`rel_gain_16_28=(risk16-risk28)/risk16`。描述性标签：若 `rel_gain_8_16>0` 且 `rel_gain_16_28 < 0.5*rel_gain_8_16` 且 `rel_gain_16_28 < 0.01` 则 `saturated_at_16`；若 `rel_gain_16_28 <= 0` 则 `no_gain_16_to_full`；否则 `not_saturated_at_16`。同样报告随机策略曲线均值与各 k 明细。

### T4 联合预测分布、协方差与自由生成路径统计

- 联合预测采样：从冻结全池 PLDS 与探针解码器出发，在每个 origin 从 `r0-1` 后验 `(ms[r0-1], Ps[r0-1])` 抽样 `S=2048` 条未来 4-bin 潜态/计数路径（`A z + eps`，`eps~N(0,Q)`，`y~Poisson(dt*exp(z W^T+a))`），累积 1 s 计数向量。预测协方差为 48 个 origin 的样本协方差均值；经验协方差为 48 个不重叠 4-bin 段的实际探针累积计数协方差。
- 报告指标：`cov_rel_frob = ||Σ_pred-Σ_emp||_F / ||Σ_emp||_F`；相关矩阵同式 `corr_rel_frob`；`trace_ratio = trace(Σ_pred)/trace(Σ_emp)`；`offdiag_abs_mean_pred/emp`；`energy_score_1s`（用前 256 抽样与 48 个实际向量，2× 能量得分公式）、独立列重排对照 `energy_score_ind_1s` 与 `energy_dependence_skill = ES_ind - ES_joint`（正表示预测中的跨探针依赖改善了多元评分）。
- 自由生成路径：用冻结 `m6_plds._simulate_counts`，参数 `A,Q`、`mu0=0`、`V0=solve_discrete_lyapunov(A,Q)`、`C=W_probe_full`、`b=a_probe_full`，固定 `("gen",animal)` 种子生成 `R=128` 条长度 `T=280` 的独立平稳路径。比较生成与 eval 窗实际探针计数的：均值相对误差 `freegen_mean_rel_mae`、Fano 因子平均绝对差 `freegen_fano_mae`、lag-1 自相关平均绝对差 `freegen_lag1_mae`、跨探针相关矩阵相对 Frobenius 误差 `freegen_corr_rel_frob`，另报生成/经验的均值、Fano 与 lag1 汇总。T4 为描述性终点，不设二值成功门；不声称生成样本可替代真实数据或用于决策。

## 6. 工程门与验证门

每鼠 cell 与聚合结果必须满足以下门；任一失败则 `all_gates_pass=false`，不进入结果稿声称：

- **G-PROTO**：协议 SHA 常量等于重算值；schema、设计稿 SHA、常量、几何、分支规则、flags（`scored=false`,`promotion="none"`）与参考 SHA 全部通过。
- **G-DATA**：M3 split/results/protocol SHA 通过；6 只 subject 顺序与 M3 一致；每鼠 `engineering_pass=true`、窗口/预算/计划范围与 split 一致；sidecar SHA 与离线读取通过；事件范围白名单与 GET/字节预算精确对账；`fit_panel` 重放面板/支持 ID/事件数逐项等于 M3 results；分箱守恒通过；该鼠不在 7-panel 且与旧候选无交集。
- **G-FIN**：所有风险、熵、协方差、energy score 与自由生成标量有限；全池及子集 PLDS `spectral_radius_A <= 0.995+1e-9`。
- **G-CAUSAL**：全池完整计数 causal filter 在采样原点 `[480, 576, 668]` 的状态（`ms` 与 `Ps`）与“起点后计数置零”的因果检查最大绝对差为 `0.0`。
- **G-NLB**：对 12 个探针的 fit 窗计数逐列独立重排后重拟合全池 PLDS，`A,Q,C,b,mu0,V0` 逐元素最大绝对差为 `0.0`。

**聚合与验证**：`aggregate` 只从 6 个冻结 cell 重建 per-animal/cohort，`validate` 重新计算并与落盘 score 比较（排除 `created_utc`、`aggregate_seconds`），要求所有重算最大绝对差 `0.0`、门一致、分支标签一致、参考 artifact mismatch=0、`all_pass=true`。所有输出到新文件，不修改既有归档，不提交 `.npz`/`.tmp`。

## 7. 统计与声明边界

- 6 只动物是同一公开 release 的独立动物（相对 7-panel 不重叠），不是 7-panel 的重复端点读数；但 n=6，所有区间/符号检验仅描述性，不能替代大样本显著性推断。
- 所有分支标签严格按冻结阈值从 6 只动物读出；阴性/混合/边界结果同等归档，不做事后调参或选择性报告。
- 不声称 M3 外部队列、不声称新实验室队列、不声称源侧隔离 partition、不声称临床/决策用途；`scored=false`、`promotion="none"`。
