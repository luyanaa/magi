# MAGI-HG P1 Joint Stochastic Realization — 冻结设计稿

状态：冻结后执行；`scored=false`，`promotion="none"`。
本文件冻结的是**在同一 6 只独立动物上的新协议、联合随机实现端点与参数化仿真校准门**；不是对既有 P1/P2/M3/外部复现归档的重打分，也不是新实验室或新独立队列声明。

## 1. 目标与四项预注册端点

在同一 6 只与既有 7 只 panel 无重叠的 IBL Brain-Wide Map 小鼠上，沿用 250 ms 计数面板（`dt=0.25 s`）、`k=4` Poisson 潜态 LDS 与相同冻结评价几何，预先冻结以下联合随机实现端点：

- **J1 联合二值依赖增益**：在 12 个探针上对 48 个 1 s eval 起点做联合二值预测。以 fit 窗每探针 110 个不重叠 1 s 块的计数 0.75 分位 `thr_j = quantile(blocks, 0.75)` 定义激活；从每个起点的后验抽样 4096 条 4-bin 预测路径，计算逐原点逐探针对 `(i,j)` 的联合二值概率 `q_ab` 与边缘概率 `p_i,p_j`；比较联合 PMF NLL 与独立边缘乘积 NLL，主端点为 `joint_pmf_dependency_gain = ind_pmf_nll - joint_pmf_nll`（正表示联合分布改善预测）。同时报告 `joint_pmf_nll`、`ind_pmf_nll`、`joint_pmf_brier`。
- **J2 条件成对协方差与相关结构**：比较 1 s 预测条件协方差均值 `Σ_pred` 与**条件经验协方差** `Σ_cond = cov(emp_vectors - mean_preds, ddof=0)`（其中 `mean_preds[oi]` 是同一原点的预测均值）；主端点为 `cond_cov_rel_frob = ||Σ_pred-Σ_cond||_F / ||Σ_cond||_F`，另报 `cond_corr_rel_frob`、`cond_trace_ratio`、`cond_offdiag_abs_mean_pred/emp`。**禁止**把外部复现 T4 的无条件 `cov_emp` 口径当作本协议主端点；无条件 `raw_cov_rel_frob`/`raw_corr_rel_frob`/`raw_trace_ratio` 仅作描述性背景。
- **J3 联合激活率与同步事件率**：在同一 12 探针、48 原点、1 s 二值激活定义上比较预测与经验的成对同步率 `sync_rate = mean_{oi,i<j} P(a_i=1,a_j=1)` 与单探针激活率 `active_rate = mean_{oi,i} P(a_i=1)`；端点 `sync_rate_pred/emp`、`sync_rate_rel_err = |pred-emp|/max(emp,1e-12)`，`active_rate_pred/emp`、`active_rate_rel_err` 同式。
- **J4 自由生成路径统计**：用冻结全池 PLDS 与探针解码器做 128 条长度 280 bins 的独立平稳自由生成路径（`m6_plds._simulate_counts`，`Pstat=solve_discrete_lyapunov(A,Q)`），比较生成与 eval 窗实际探针计数的：均值相对误差 `freegen_mean_rel_mae`、Fano 因子绝对差 `freegen_fano_mae`、**新增相对 Fano 误差** `freegen_fano_rel_mae = mean_j |fano_gen_j-fano_emp_j|/max(fano_emp_j,1e-12)`、lag-1 自相关绝对差 `freegen_lag1_mae`、跨探针相关矩阵相对 Frobenius 误差 `freegen_corr_rel_frob`。
- **J0（背景，不设门）**：外部复现 T4 定义的能量得分 `energy_score_1s`、独立列随机重排对照 `energy_score_ind_1s`（重排 RNG 为 `(joint_seed+104729) mod 2**31`）与 `energy_dependence_skill = ES_ind - ES_joint`，以及外部无条件协方差背景读数。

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

每鼠冻结窗 180 s，250 ms 分箱恰为 720 bins：前 440 bins 为 fit 窗，后 280 bins 为 eval 窗。只使用第一相位窗；M3 另两个相位不进入本协议。窗口起点与 M3 `windows_s_half_open[0]` 精确一致。

### 2.2 独立性、同队列披露与来源边界

- 6 只动物 `{ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094}` 与既有 7 只 panel `{CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048}` 交集为空；M3 协议已排除旧 6 只与 `CSHL052`，本协议再次机械核对。
- **同队列披露**：本协议的 6 只动物与已归档的 **P1 External Mouse Replication** 是完全相同的 6 只动物。本协议是**新协议、新端点、新仿真校准门**，不是独立队列复现，也不构成对既有外部复现结果的独立验证；本协议**不复用**外部复现的 T4 或其他评分结果作为证据，外部读数仅可在结果稿中作为背景对照并明确标注。
- 6 只动物来自同一公开 IBL Brain-Wide Map release，不是新实验室或新采集实验；M3 冻结协议原文明确：
  > "Independent-animal repeat of the secondary short-time contrast in the same IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no online release-clock, cross-animal fit, behavioral predictor, generation, H0 or Blind-6 access, or changes to existing artifacts or strategies."
- 因此本协议只声称“**同一公开 release 内、与 7-panel 无重叠的 6 只动物上的新联合随机实现协议读数**”，不声称跨实验室独立队列、M3 外部队列或与外部复现队列独立；不引用 M3 或外部复现评分作为本协议证据。
- `m4_ibl_source_audit_v1_results.json` 的 `certified_source_side_partitions=0` 针对“源侧隔离 fit/outcome partition”的审计要求；本协议使用同一会话时间切分（fit 440 / eval 280 bins），不要求源侧分区，但披露这一边界，不把同会话时间切分称为源侧隔离。

### 2.3 单元面板与探针池

- 面板由 M3 已冻结的 `panel`（每鼠 20 Isocortex + 20 TH，共 40 单元）固定；runner 从新读取的第一相位事件重放 `fit_panel`，并逐单元 ID、每区域 fit 事件数和守恒关系核对必须与 `m3_ibl_short_replication_v1_results.json` 逐项一致。
- 探针/池划分继承 P1/P2 冻结规则：`default_rng(4242).permutation(40)[:12]`，取 `PROBES=(12,30,26,4,35,22,0,10,11,19,6,8)`，其余 28 个为拟合池 `POOL`。探针单元永不进入 PLDS 拟合；探针解码器在 fit 窗后验均值上以 ridge=`1e-6` 拟合，仅为评价适配器（G-NLB 检查其不泄漏进 PLDS 参数）。

## 3. 数据读取、缓存与取数预算

- sidecar（`ap_meta, sync, trial, bpod, wheel_t, wheel_x`）只从既有只读缓存 `~/Library/Caches/magi-hg/ibl-m3-short-replication-v1` 读取；逐文件 SHA 必须与 M3 split 收据一致，离线 client 必须 `GETs=0`。
- 事件 payload 不在既有缓存中；使用新建最小范围客户端，允许的 URL 与 Range **仅限** `m3.range_plan` 由冻结 M3 split row 生成的 `range_plan` 白名单；只允许访问官方 bucket（`https`）且 URL/字节范围必须精确命中白名单。
- 新事件缓存目录：`~/Library/Caches/magi-hg/p1-joint-stochastic-realization-v1`；首次运行前为空目录，不修改既有 M3/外部复现缓存与任何归档。每鼠记录 `GETs/bytes/offline_GETs`；每鼠 `GETs <= n_allowed_requests = 3 + len(planned_ranges)`、`bytes == projected_bytes`，总预算等于 6 鼠 `projected_bytes` 之和（`113,434,412` 字节，`42` GETs）。超出预算或任何范围失败即 G-DATA 失败，不静默降级。
- M3 冻结 split 的 `projected_bytes` 与 `planned_ranges` 是唯一取数依据；不新增 metadata 筛查、不打开其他 subject/window、不读取行为预测器、不访问 H0/Blind-6。

## 4. 最小模型与评价几何

- 时钟/分箱：`bin_ms=250`，`dt=0.25 s`；`fit_bins=440`（`[0,110) s`），`eval_bins=280`（`[110,180) s`），总计 720 bins。
- 模型：Poisson PLDS，`k=4`，`m6_plds.fit_plds(Yfit[:, POOL], d=4, dt=0.25, arm="poisson", EMCFG, rng)`；固定 `EMCFG={"max_iterations":150,"rel_tol":1e-5,"spectral_cap":0.995}`。拟合只使用 fit 窗 440 bins 与 28 单元池；eval 窗不参与任何参数/解码器拟合。
- 冻结评价几何：`lags=4`, `horizon_bins=8`（2 s），`h1s_bins=4`；`n_origins=48`，origins `r0=480,484,...,668`（步长 4，位于 eval 窗且 `r0+8<=720`；48 段 1 s 视界窗恰为不重叠的 4-bin 段）。调用冻结 `p2_obs_scaling.score_cell_e_real`：`N_GRID=200`, `MC_DRAWS=256`, `MC_SEED_BASE=90601`, `MC_SEED_STRIDE=7919`，按钉住原点循环种子规则。
- 联合预测采样（J1/J2/J3/J0）：`S_PRED_DRAWS=4096`，`JOINT_H=4`，`S_ENERGY_DRAWS=256`。每个 origin 从 `(ms[r0-1], Ps[r0-1])` 抽样：`P0=0.5*(Ps+Ps.T)`，`E,V=eigh(P0)`，`E=max(E,1e-12)`，`LP=V*sqrt(E)`；`z=ms[r0-1]+N(0,I)@LP.T`；对 4 个 bin 依次 `z=z@A.T+N(0,I)@LQ.T`（`LQ=_safe_chol(Q)`，`Q=_sym_floor(Q,1e-12)`），`eta=z@C.T+b`，`mu=dt*exp(clip(eta,-30,30))`，`cum+=Poisson(mu)`。`C,b` 为 `score_cell_e_real` 输出的探针解码器。随机流：`rng=default_rng(joint_seed)` 按 origins 升序、每个 origin 先 initial `standard_normal((4096,k))`、随后每 bin 先 `standard_normal((4096,k))` 再 `poisson(mu)`；独立能量重排使用独立 `perm_rng=default_rng((joint_seed+104729) mod 2**31)`。
- 联合二值阈值：fit 窗探针计数 reshape 为 `(110,4,12)` 后沿 4 bins 求和，`thr_j = np.quantile(blocks, 0.75, axis=0)`（NumPy 默认线性分位，逐探针）；eval 实际 1 s 向量为 48 个 origin 对应 4-bin 探针求和；激活 `a=1{count>=thr_j}`。
- 联合 PMF：对每 origin、每探针对 `i<j`（66 对），`p_i=mean(bin_draws_i)`，`q11=mean(bin_draws_i*bin_draws_j)`，`q10=p_i-q11`，`q01=p_j-q11`，`q00=1-p_i-p_j+q11`；按观测 `(a_i,a_j)` 选取 `q_ab`，`joint_nll=-log(max(q_ab,1e-6))`，`ind_nll=-log(max((p_i if a_i else 1-p_i)*(p_j if a_j else 1-p_j),1e-12))`，分母 `48*66`。`brier=mean((q11-a_i*a_j)^2)`；`sync_rate_pred=mean(q11)`，`sync_rate_emp=mean(a_i*a_j)`；`active_rate_pred=mean_{oi,i}(p_i)`，`active_rate_emp=mean(a_i)`。
- 条件协方差：`mean_preds[oi]=cum.mean(0)`；`cov_pred = mean_{oi} cov(cum_oi, ddof=0)`；`resid = emp_vectors - mean_preds`；`cov_emp_cond = cov(resid, ddof=0)`；`corr` 由 `_corr_from_cov`（对角 floor 1e-12）；`cond_cov_rel_frob`、`cond_corr_rel_frob` 分母为对应经验矩阵 Frobenius 范数；`cond_trace_ratio=trace(cov_pred)/trace(cov_emp_cond)`；`cond_offdiag_abs_mean_*` 为相关矩阵非对角绝对均值。背景无条件经验 `cov_emp_raw=cov(emp_vectors,ddof=0)`，同式计算 `raw_*`。
- 自由生成：`FREEGEN_PATHS=128`, `FREEGEN_LEN=280`，`Pstat=solve_discrete_lyapunov(A,Q)`（对称化并 floor 1e-12），`mu0=0`，`V0=Pstat`，`C=W_probe_full`，`b=a_probe_full`，`rng=default_rng(gen_seed)`，顺序 128 次调用 `m6_plds._simulate_counts(gen_params,280,dt,rng,arm="poisson")`；生成数组 `(128,280,12)`；经验为 eval 窗 `Yev[:,probes]`（280×12）；`gen_fano=gen_var/gen_mean`、`emp_fano=emp_var/emp_mean`（分母 floor 1e-12），lag-1 自相关按 `free_generation_metrics` 的 `_lag1_per_probe` 定义；相关矩阵由 `np.corrcoef` 按样本展平计算。
- 种子规则：新前缀 `magi_hg.p1_joint_stochastic_realization.v1|`；`sha256(prefix + "|".join(parts))[:12] mod 2**31`。真实数据：全池拟合 `("fit","full",animal)`、联合预测 `("joint",animal)`、自由生成 `("gen",animal)`；仿真：拟合 `default_rng(seed+13)`、联合预测 `default_rng(31337)`、自由生成 `("simgen",truth,seed)`。能量独立重排固定 `(joint_seed+104729) mod 2**31`。NLB 仍用 `np.random.default_rng(991)` 对每个 probe 列独立重排。

## 5. 参数化仿真校准（先于真实数据）

在接触真实 6 鼠计数前，运行 9 个参数化仿真 cell：`SIM_TRUTHS=("S_PLDS","S_IND","S_GLM")` × `SIM_SEEDS=(101,202,303)`，每 cell 40 单元、720 bins、250 ms，使用与真实完全相同的 `PROBES/POOL/ORIGINS/EMCFG/score_e_real/joint/freegen`。

### 5.1 冻结生成器（逐字常数）

- **S_PLDS**：`rng=default_rng(seed)`；`A=I*0.95 + N(0,1)(4,4)*0.03`，按最大特征根绝对值缩放使谱半径精确等于 `0.95`；`Q=I*0.025`；`C=N(0,1)(40,4)*0.45`；`rates=exp(U(log 0.5, log 30, 40))`；`b=log(rates)`；`mu0=0`；`V0=I*0.05`；`Y,_=m6_count_lds_v3.simulate_plds(params,720,0.25,seed+7)`，转 int64。随机顺序：`A` → `C` → `rates`。
- **S_IND**（40 单元独立 AR(1) log-rate，无共享潜态）：`rng=default_rng(seed)`；`rates=exp(U(log 0.5,log 30,40))`；`phi=0.9`，`sigma=0.3`，`sd=sigma/sqrt(1-phi^2)`；`x[0]=rng.normal(0,sd,40)`；`eps=rng.normal(0,sigma,(719,40))`；`x[t+1]=phi*x[t]+eps[t]`；`lam=0.25*exp(x+log(rates)-0.5*sd^2)`；`Y=rng.poisson(maximum(lam,1e-12)).astype(int64)`。
- **S_GLM**（40 单元稀疏历史 GLM，无跨单元耦合/共享潜态）：`rng=default_rng(seed)`；`W=zeros(40,4)`；对每单元 i：`n_terms=int(rng.integers(1,4))`，每项依次 `lag=int(rng.integers(0,4))`、`mag=float(rng.uniform(0.1,0.5))`、`sign=-1 if rng.random()<0.7 else +1`、`W[i,lag]+=mag*sign`；若 `sum(W[i][W[i]>0])>0.6`，将该单元正权重乘以 `0.6/pos_sum`。之后 `rates=exp(U(log 0.5,log 30,40))`；`a=log(rates)-log(0.25)`；`Y=zeros(720,40)`、`Xh=zeros(40,4)`；对 t=0..719：`eta=a+sum_l log1p(Xh[:,l])*W[:,l]`（`einsum('nl,nl->n', log1p(Xh), W)`），`Y[t]=rng.poisson(0.25*exp(clip(eta,-30,30)))`，随后 `Xh[:,1:]=Xh[:,:-1]`、`Xh[:,0]=Y[t]`；结果 int64。

### 5.2 仿真校准门（`sim_gate_pass`）

每个 sim cell 的拟合使用 `default_rng(seed+13)`，联合预测抽样使用 `default_rng(31337)`，自由生成使用 `("simgen",truth,seed)` 的 seed 规则，其余评价几何与真实相同（`PROBES/POOL/ORIGINS/EMCFG/score_cell_e_real/joint/freegen`）；所有 sim cell 必须先写盘且全部标量有限、拟合 `spectral_radius_A <= 0.995+1e-9`。`sim-aggregate` 计算以下门，任一失败则 `sim_gate_pass=false`，真实 `animal-cell` 拒绝运行（G-SIM 也失败）：

1. **SIM-COMPLETE**：9 个 sim cell（3 truth × 3 seed）齐全、schema/协议 SHA/flags 正确、全有限、谱半径合格。
2. **SIM-J1-GAIN**：S_PLDS 3/3 `joint_pmf_dependency_gain > 0` 且 seed 均值 `> 0.0005`；S_IND 和 S_GLM 各自正增益个数 `<=2/3` 且各自 seed 均值 `< mean(S_PLDS) - 0.0005`。
3. **SIM-J2-COV**：S_PLDS 3/3 `cond_cov_rel_frob <= 0.50`；且 `mean(S_PLDS) + 0.05 < mean(S_IND)` 与 `mean(S_PLDS) + 0.05 < mean(S_GLM)`。
4. **SIM-J3-RATES**：S_PLDS 3/3 `sync_rate_rel_err <= 0.35` 且 `active_rate_rel_err <= 0.15`。
5. **SIM-J4-FREEGEN**：S_PLDS 3/3 `freegen_mean_rel_mae <= 0.60`、`freegen_fano_rel_mae <= 0.35`、`freegen_lag1_mae <= 0.18`、`freegen_corr_rel_frob <= 0.35`。

仿真校准只验证“评估管线对模型类真值有合理校准、对两个无共享潜态对照有可辨识的联合增益/协方差分离”，不用于调真实数据阈值或声称真实结果；所有仿真数字均明确标注为仿真。

## 6. 真实数据的端点分支规则、工程门与验证门

### 6.1 J1–J4 分支规则（6 只动物，预先冻结）

- **J1 联合 PMF 依赖增益**：每鼠 `joint_pmf_dependency_gain`；若 `>=5/6` 只 `>0` 且队列均值 `>0` → `joint_pmf_dependency_supported`；否则 `joint_pmf_dependency_not_supported`。这是核心判别端点；预试显示量级小（约 `1e-3`），无论强弱/阴性均同等归档。
- **J2 条件协方差/相关**：
  - 协方差：若 `>=5/6` 只 `cond_cov_rel_frob <= 0.80` 且队列均值 `<=0.70` → `cond_cov_calibrated`；否则 `cond_cov_not_calibrated`。
  - 相关：若 `>=5/6` 只 `cond_corr_rel_frob <= 0.65` 且队列均值 `<=0.55` → `cond_corr_calibrated`；否则 `cond_corr_not_calibrated`。
  - 总体：两者都通过 → `conditional_covariance_calibrated`；否则 `conditional_covariance_not_calibrated`。`cond_trace_ratio` 与 raw 背景指标仅报告，不设二值门。
- **J3 联合激活率与同步率**：
  - 同步：若 `>=5/6` 只 `sync_rate_rel_err <= 0.35` 且队列均值 `<=0.30` → `sync_rate_calibrated`；否则 `sync_rate_not_calibrated`。
  - 激活：若 `>=5/6` 只 `active_rate_rel_err <= 0.15` 且队列均值 `<=0.12` → `active_rate_calibrated`；否则 `active_rate_not_calibrated`。
  - 总体：两者都通过 → `joint_activation_rates_calibrated`；否则 `joint_activation_rates_not_calibrated`。
- **J4 自由生成**：四项同时满足时 → `free_generation_calibrated`，否则 `free_generation_not_calibrated`：
  - `>=5/6` 只 `freegen_mean_rel_mae <= 0.80` 且均值 `<=0.65`；
  - `>=5/6` 只 `freegen_fano_rel_mae <= 0.60` 且均值 `<=0.45`；
  - `>=5/6` 只 `freegen_lag1_mae <= 0.30` 且均值 `<=0.25`；
  - `>=5/6` 只 `freegen_corr_rel_frob <= 0.60` 且均值 `<=0.50`。
- 所有队列统计（均值/中位数/极值/正负个数/描述性单侧符号检验 p 值）在结果稿中报告；不做事后阈值修改；n=6，不作显著性声称。

### 6.2 工程门与验证门

每鼠 cell、聚合结果与仿真 score 必须满足以下门；任一失败则 `all_gates_pass=false`，不进入结果稿声称：

- **G-PROTO**：协议 SHA 常量等于重算值；schema、设计稿 SHA、常量、几何、端点/分支规则、仿真门、flags（`scored=false`,`promotion="none"`）与参考 SHA 全部通过。
- **G-DATA**：M3 split/results/protocol SHA 通过；6 只 subject 顺序与 M3 一致；每鼠 `engineering_pass=true`、窗口/预算/计划范围与 split 一致；sidecar SHA 与离线读取通过；事件范围白名单与 GET/字节预算精确对账；`fit_panel` 重放面板/支持 ID/事件数逐项等于 M3 results；分箱守恒通过；该鼠不在 7-panel 且与旧候选无交集。
- **G-FIN**：所有风险、熵、联合预测/协方差/二值 PMF/同步率/自由生成标量与矩阵有限；全池 PLDS `spectral_radius_A <= 0.995+1e-9`。
- **G-CAUSAL**：全池完整计数 causal filter 在采样原点 `[480, 576, 668]` 的状态（`ms` 与 `Ps`）与“起点后计数置零”的因果检查最大绝对差为 `0.0`。
- **G-NLB**：对 12 个探针的 fit 窗计数逐列独立重排后重拟合全池 PLDS，`A,Q,C,b,mu0,V0` 逐元素最大绝对差为 `0.0`。
- **G-SIM**：`results/magi_hg/p1_joint_stochastic_realization_sim_score.json` 存在、协议 SHA 匹配、`sim_gate_pass=true`；`animal-cell` 开始前与 `aggregate` 中均检查。

**聚合与验证**：`aggregate` 只从 6 个冻结 cell 与 sim score 重建 per-animal/cohort/branch；`validate` 重新计算并与落盘 score 比较（排除 `created_utc`、`aggregate_seconds`），要求所有重算最大绝对差 `0.0`、门一致、分支标签一致、参考 artifact mismatch=0、`all_pass=true`。所有输出到新文件，不修改既有归档，不提交 `.npz`/`.tmp`。

## 7. 统计与声明边界

- 6 只动物是同一公开 release 的动物，与 7-panel 无重叠；但与本任务之前的外部复现使用同一 6 只动物，因此本协议**不是独立队列复现**，也不对外部复现结论作独立验证。
- 仿真校准结果是参数化仿真，不是真实动物队列；仿真门用于锁定评估管线行为，不作为真实生物学证据。
- 所有分支标签严格按冻结阈值从 6 只动物读出；阴性/混合/边界结果同等归档，不做事后调参或选择性报告。
- 不声称 M3 外部队列、不声称新实验室队列、不声称与外部复现队列独立、不声称源侧隔离 partition、不声称临床/决策用途；`scored=false`、`promotion="none"`。
