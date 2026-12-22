# MAGI-HG P0 Stochastic Consistency — 冻结设计稿

状态：协议先行冻结；`scored=false`，`promotion="none"`。
本文件冻结下一轮概率一致性实验的完整口径：**P0-A Poisson-lognormal Moment Audit（优先执行）**、**P0-B 同均值预测分布消融 S0–S4**、**P0-C 高维 PLDS 优化修复**、**P1 共享状态与独立漂移联合模型（仿真先行）**。本文件不是结果稿，不改写任何既有协议、原稿、勘误或 `results/magi_hg/*` 归档，也不重打分既有 P2 Observation Scaling。

## 0. 优先级与范围

1. **P0-A（最高优先级）**：对 P1 6 鼠冻结全池 PLDS 的 Poisson-lognormal 预测矩做逐动物、逐探针、逐时域审计，定位解析矩、Monte Carlo 矩、经验矩与网格尾部之间的差异来源。
2. **P0-B**：固定同一 PLDS 预测均值，比较 S0 固定均值 Poisson、S1 方差匹配 Negative Binomial、S2 原 Poisson-lognormal 混合、S3 训练窗校准 Poisson-lognormal、S4 保持边际分布但移除共享依赖。
3. **P0-C**：通过 d=4→d=8 嵌套初始化、多种子训练似然选择与坐标不变量重查高维 PLDS 优化与观测饱和关系。
4. **P1**：共享状态 `z` 与独立单元漂移 `u_i` 的联合模型；先在四类仿真真值上通过辨识门，再考虑真实面板拟合。

暂停方向：本轮不扩大潜态维数优先于 P0-A，不新增观测选择策略库，不引入非线性发射，不回改既有阈值。

## 1. 队列、几何、模型与披露边界

### 1.1 冻结队列与数据来源

- 全部 6 只动物采用 P1 外部复现队列，顺序固定：
  `("ZM_2240", "ZFM-02373", "UCLA034", "ZM_2241", "CSH_ZAD_029", "KS094")`。
- 该队列与既有 7-panel `{CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048}` 无交集；不是 P2 Observation Scaling 的 7-panel。
- 6 鼠与既有 P1 外部复现是**同一批动物**，因此 P0-A/P0-B/P0-C 的 6 鼠结果不是独立队列复现，只声称在同一 6 鼠上对既有冻结模型进行概率一致性与诊断性重分析；与 P2 7-panel 是“同一公开 IBL Brain-Wide Map release 内不同动物子集”，也不是新实验室队列。
- 数据读取只读复用 P1 外部复现冻结的 M3 sidecar 缓存、事件缓存与 `load_animal_counts` 逻辑；不新增取数、不访问行为预测器、不访问 H0/Blind-6、不修改缓存。
- 所有动物窗口固定为 P1 外部复现第一相位窗：`ZM_2240 [30,210)`、`ZFM-02373 [60,240)`、`UCLA034 [30,210)`、`ZM_2241 [30,210)`、`CSH_ZAD_029 [90,270)`、`KS094 [180,360)`。

### 1.2 固定几何与面板

| 常量 | 冻结值 |
|---|---|
| `BIN_MS / DT` | 250 ms / 0.25 s |
| `FIT_BINS / EVAL_BINS / TOTAL_BINS` | 440 / 280 / 720 |
| `HORIZON / H1S / H2S` | 8 / 4 / 8 bins |
| `ORIGINS` | `480, 484, ..., 668`（48 个，步长 4） |
| `PROBES` | `(12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8)` |
| `POOL` | 其余 28 个单元（0–39 中排除 PROBES） |
| `N_GRID` | 200 |
| `MC_DRAWS` | 256 |
| `MC_SEED_BASE / MC_SEED_STRIDE` | 90601 / 7919 |
| `DECODER_RIDGE` | 1e-6 |
| `K_LAT` | 4 |
| `EMCFG` | `{"max_iterations":150,"rel_tol":1e-5,"spectral_cap":0.995}` |

### 1.3 被审计/使用的冻结模型

- 全池 PLDS：`m6_plds.fit_plds(Yfit[:, POOL], d=4, dt=0.25, arm="poisson", EMCFG, rng)`。
- 随机种子完全复用 P1 外部复现前缀：
  `seed(parts) = int(sha256("magi_hg.p1_external_mouse_replication.v1|" + "|".join(parts))[:12], 16) mod 2**31`；
  全池拟合用 `("fit", "full", animal)`。
- 滤状态：用池列计数调用 `p2.filter_history_masked(..., n_steps=max(ORIGINS)=668)`，在 origin `r0` 使用 `r0-1` 的后验 `(m, P)`。
- 探针解码器：沿用 `p2_obs_scaling.fit_probe_decoders(ms[:440], hist_full[:440], PROBES, dt)`，即逐探针 Poisson ridge（`a=intercept, W=loading`，观测率 `dt*exp(a + W·m)`），仅作为评价适配器。
- **G-REPRO 门**要求重算的 `model_full` 摘要（`seed`, `em_iterations`, `converged`, `fit_loglik_laplace`, `spectral_radius_A`）与归档 `results/magi_hg/p1_external_mouse_replication_cells/<animal>_external_mouse_replication_cell.json` 逐项一致（整数/布尔精确，浮点绝对差 `<= 1e-8`），且重算 `risk.full` 的 `risk1_mean/risk2_mean/entropy1_mean` 与归档同容差一致；不一致则停止，不使用审计结果。

## 2. P0-A Poisson-lognormal Moment Audit

### 2.1 审计目标与公式

- 潜态传播：`m_h = A^h m_o`，`P_h = A^h P_o (A^h)^T + Q_h`，其中
  `Q_0 = 0`，`Q_h = A Q_{h-1} A^T + Q`，`P_inf = solve_discrete_lyapunov(A,Q)`。
- 投影方差：`v_{o,h,i} = c_i^T P_h c_i`；其中 `c_i = W_i`。
- 解析 Poisson-lognormal 矩（零均值高斯 `z ~ N(m_h, P_h)`，`eta = b_i + c_i^T z`，`lam = dt*exp(eta)`）：
  - `E[Y] = dt * exp(b_i + c_i^T m_h + 0.5 * v_{o,h,i})`
  - `Var[Y] = E[Y] + dt^2 * exp(2*(b_i + c_i^T m_h) + 2*v_{o,h,i}) * (exp(v_{o,h,i}) - 1)`
  - 分解：`Poisson 项 = E[Y]`，`lognormal 方差项 = E[Y]^2 * (exp(v)-1)`，线性化近似 `E[Y]^2 * v`。
- 平稳自由生成初始条件：`mu0=0, V0=P_inf`；逐探针 `v_inf = c_i^T P_inf c_i`，解析平稳矩同式代入 `m_h=0, P_h=P_inf`。
- 滤波后验初始条件：按上式逐 origin 计算条件解析矩，并在 origin 之间汇总条件均值均值、条件方差均值与合并矩（`pooled_var = mean_o(Var_o) + var_o(E_o, ddof=1)`）。
- 经验矩：eval 窗 origins 的未来观测计数 `Y[r0:r0+8, probe]`（origins 48 个；各 h 对应 48 个值）；另对平稳自由生成口径使用 eval 窗 280 bins 的逐探针计数。

### 2.2 Monte Carlo 与网格口径

- **基线 MC**：完全复刻 P1 评分绘制纪律：每个 origin 的基线种子 `MC_SEED_BASE + oi*MC_SEED_STRIDE`；每 probe 调用冻结 `p2.single_unit_predictive_pmf` 同一 `(N_GRID=200, MC_DRAWS=256)`，并与解析矩共享同一 `m_h,P_h`。基线 MC 条件矩由 `S=256` 高斯潜态抽样 `lam_s = dt*exp(eta_s)`（其中 `eta_s` 的指数截断沿用 `m6_plds._ETA_CLIP=40`）计算：`E_mc[Y|o,h]=mean_s lam_s`，`Var_mc[Y|o,h]=mean_s(lam_s + lam_s^2) - E_mc^2`。
- **收敛性**：对每个动物、每个 origin、5 个独立种子重复（种子前缀 `magi_hg.p0a_moment_audit.v1|`，parts `("mc_conv", animal, rep, origin_index)`，`rep=0..4`），生成 `S_max=4096` 个标准正态四维向量并取前缀 `S in {64,128,256,512,1024,4096}`；记录逐 probe/h 的均值/方差/Fano 相对解析矩的 mean absolute relative error（跨 origins 与 reps）。
- **多 MC 种子变异性**：基线规则之外的 4 个额外种子（同 P0-A 前缀，parts `("mc_seed", animal, rep, origin_index)`，`rep=0..3`，`S=256`）报告逐 probe/h 的均值/方差/Fano 最大与平均相对误差。
- **尾部分析**：
  - 参考尾部：每个 origin 用独立种子（parts `("mc_tail", animal, origin_index)`）抽 `S=8192` 个四维高斯样本，按 Poisson 尾概率 `P(Poisson(lam)>=k)=gammainc(k, lam)`（`k in {10,20,50,100,200}`）计算精确未截断模型尾概率。
  - 基线尾部：`S=256` 同法；另用实际网格 PMF（`single_unit_predictive_pmf`, `N_GRID=200`）计算 `P_grid(Y>=k)` 与落在 `Y=200` 的尾部质量 `p[200]`。记录解析/模型/网格/经验尾概率（经验为未来观测 `Y>=k` 比例）与相对误差。
  - 极端计数：记录每 probe 在 eval 窗与全部 720 bins 的最大观测计数、`>= N_GRID` 与 `> N_GRID` 的观测数，以及每个 origin/h 的未来最大观测。
- **自由生成平稳初始化 MC**：每 probe 用独立种子（parts `("mc_freegen", animal, probe_ordinal)`）抽 `S=8192` 个平稳高斯状态 `z ~ N(0,P_inf)` 并计算 `lam` 的矩，与解析平稳矩比较。

### 2.3 四类差异来源审计与后验积分解码器

逐项归档以下来源的量化对比，不做事后阈值判定：

1. **潜态后验协方差 / MC 积分**：`cPc` 按 origin 数组、`posterior_proj_var` 与 `q_finite_proj_var` 的加和恒等式残差，以及原始 MC 投影方差（`eta_s` 样本方差 vs `c^T P_h c`）和条件矩相对误差。
2. **过程噪声 Q**：逐 probe/h 的 `cQc`、`cQh`（`c^T Q_h c`）、`cPinf_c`、`cQh/cPc_mean` 与 `cQh/cPinf_c`，以及 Lyapunov 残差。
3. **自由生成初始条件**：平稳初始化解析/MC 与 eval 经验矩对比；滤波后验初始化解析/MC 与实际未来观测对比。
4. **探针解码器（plug-in vs 后验积分）**：
   - **plug-in**：冻结 `fit_probe_decoders` 的 `(a,W)`（P0-A 主口径）。
   - **后验积分**：在 fit 窗 440 个后验 `(m_t,P_t)` 上，用四维张量 Gauss-Hermite 求积（`order=5`，625 节点，概率论 Hermite 节点，权重归一化）最大化逐探针 Poisson-lognormal 边际对数似然加同一 ridge 惩罚：
     `l(a,w) = sum_t log sum_s omega_s * Poisson(y_t | dt*exp(a + w^T z_{t,s})) - 0.5*1e-6*||w||^2`，
     以 plug-in `(a,W)` 为初值用 L-BFGS-B 优化（`maxiter=300`）。记录收敛、迭代数、目标值、积分对数似然与系数差；在相同 origins/h 上重算解析条件矩并比较 pooled 均值/方差、标准化残差平方均值与 plug-in 的差异。若任探针数值失败则 G-NUM 失败，不静默替换。
5. **指数发射函数**：逐 probe/h 记录 `Poisson 项 / 总方差`、`lognormal 方差项 / 总方差`、精确 `E^2*(exp(v)-1)` 与线性化 `E^2*v` 的相对差、预测 Fano 与经验 Fano 差。
6. **MC 尾部与网格截断**：上述收敛性、多 seed 变异性、尾概率与网格尾部质量字段。

### 2.4 P0-A 输出、门与验证

- Cell：`results/magi_hg/p0a_moment_audit_cells/<animal>_p0a_moment_audit_cell.json`，schema `magi_hg.p0a_moment_audit.cell.v1`；score：`results/magi_hg/p0a_moment_audit_score.json`，schema `magi_hg.p0a_moment_audit.score.v1`；validation：`results/magi_hg/p0a_moment_audit_validation.json`。
- 所有 JSON 顶层必须含 `"scored": false`, `"promotion": "none"`，并逐级写入 `protocol_sha256`。
- Cell 必须归档：来源与传输核对摘要、`model_full` 摘要、审计模型参数（`A,Q,mu0,V0,C_pool,b_pool,decoder_a,decoder_W`）与参数 SHA-256、`gdata_checks`、`stationary`、逐 probe/h 的全部上述指标、解码器积分结果、所有门与门细节、耗时。
- **门**：
  - `G-PROTO`：协议 SHA 重算一致、设计稿 SHA/参考 SHA/schema/常量/flags 全一致。
  - `G-DATA`：`load_animal_counts` 的全部 `gdata_checks` 通过，且计数 SHA/形状与归档 P1 外部复现 cell 一致。
  - `G-REPRO`：如 §1.3 所述逐项复现归档 P1 外部复现 `model_full` 与 `risk.full` 标量（容差 `1e-8`）。
  - `G-CAUSAL`：调用冻结 `p2_obs_scaling.causality_check` 于 `[480,576,668]`，最大绝对差 `0.0`。
  - `G-NLB`：探针计数逐列 fit 窗重排后同种子重拟合，`A,Q,C,b,mu0,V0` 最大绝对差 `0.0`。
  - `G-FIN`：所有标量有限、`spectral_radius_A <= 0.995+1e-9`、所有解析/MC/网格矩为有限实数，PMF 行和与 1 的最大偏差 `<=1e-8`，所有 `P_h` 最小特征值 `>=-1e-9`，Lyapunov 与协方差分解残差满足相对容差，后验积分解码器全部收敛且目标值不劣于初值（差值 `<=1e-8`）。
- `aggregate` 仅从 6 个 cell 重建汇总，不对任何诊断结果做事后阈值二值化；输出 CSH_ZAD_029 与 KS094 优先摘要以及全部 6 鼠主表。`validate` 重算 score 与落盘一致（排除时间戳/耗时），门和 flags 一致，参考 SHA mismatch=0，`all_pass=true`。

## 3. P0-B 同均值预测分布消融 S0–S4（冻结设计；P0-A 后执行）

### 3.1 共同预测均值与评估范围

- 队列/几何/模型与 §1 完全相同；使用 eval 窗 48 origins 与 h=1..8，主汇报 1 s（h=4）与 2 s（h=8）。
- 对每个 origin/h/probe 固定模型解析预测均值 `mu_{o,h,i}=dt*exp(b_i+c_i^T m_h+0.5*v_{o,h,i})`（P0-A 同式），同时报告原 S2 MC 均值相对该 `mu` 的偏差，不把 S2 有限 MC 偏差解释为分布差异。
- 全部臂只使用 fit 窗 440 bins 做参数/校准；eval 窗只评分。

### 3.2 五个分布臂

- **S0 固定均值 Poisson**：`Y ~ Poisson(mu)`；跨 probe 独立。
- **S1 方差匹配 NB**：均值 `mu`，方差 `v = mu + mu^2*(exp(v_p)-1)`（`v_p=c_i^T P_h c_i`），若 `v_p<=0` 退化为 Poisson；跨 probe 独立。
- **S2 原 Poisson-lognormal 混合**：冻结 PLDS 原生成/评价口径（`P_h` 高斯潜态 + 指数发射 + Poisson；`N_GRID=200, S=256`，原 origin 种子规则与跨 probe 共享潜态抽样）；不做均值重中心化。
- **S3 训练窗校准 Poisson-lognormal**：训练窗内固定 origins `r0=200,204,...,436`（60 个，h=1..4，位于 fit 窗内），对其条件预测分布使用同样的解析均值结构与 `v_p=s*kappa` 校准；在冻结网格 `s in {0,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.75,1.0,1.5,2.0,3.0}` 上选使训练窗平均 NLL 最小的 `s`（并列取最小 `s`；`s=0` 即 Poisson 极限）。校准粒度冻结为每鼠每 probe 独立 `s_i`，只由训练窗决定；eval 时对 `P_h` 缩放到 `s_i P_h` 并做均值校正 `b_i' = b_i - 0.5*(s_i-1)*v_p`，保持 `E[Y]=mu`、边际 log-variance `s_i v_p`，同时按相同比例保留跨 probe 协方差结构。S3 **仅修改预测分布**，不修改状态转移 `A,Q` 或生成律，因此不宣称完成统一随机实现，也不能替代 P0-C/P1。
- **S4 保持边际分布移除共享依赖**：边际分布取 S3 的每 probe 校准 Poisson-lognormal 边际（同时报告以 S2 边际为参考的敏感性版本 S4_uncal），但在每个 origin/h 对 probe 之间独立抽样/独立潜态（打破共享潜态跨 probe 依赖），保持每个 probe 的边缘 pmf 与均值方差不变。

### 3.3 评分端点与分支规则

统一在 eval 窗评分：每 probe/h 的 NLL、熵、50%/90% 中心区间经验覆盖率、随机化 PIT（`u = F(y-1) + U*p(y)`，`U` 使用固定冻结随机种子，全部臂共用同一 `U`）、条件方差/Fano、尾概率校准（阈值 `{10,20,50,100,200}`），以及跨 probe 联合指标（1 s 累积计数的 energy score、预测/经验协方差 Frobenius 相对误差、相关矩阵 Frobenius 相对误差、共超出率）。

预注册描述性分支（不做事后改阈值）：
- `latent_uncertainty_marginal_supported`：`>=5/6` 动物 `mean_probe(NLL_S0_1s - NLL_S2_1s) > 0` 且队列均值 `> 0`；否则 `..._not_supported`。同时报告 S3 vs S0、S2 vs S1。
- `shared_dependence_joint_supported`：`>=5/6` 动物 `energy_skill_S2_vs_S4_1s = ES(S4)-ES(S2) > 0` 且队列均值 `> 0`；否则 `..._not_supported`。同时报告 S3 vs S4。
- P0-B 明确回答三问：条件均值是否主导（S0 vs S2/S3）、潜态不确定性是否改善边际概率预测（S2/S3 vs S0/S1）、共享潜态是否改善联合概率预测（S2/S3 vs S4）；所有阴性/混合结果同等归档。

## 4. P0-C 高维 PLDS 优化修复（冻结设计；P0-B 后执行）

- 队列/几何/池/探针/评分与 §1 相同；比较 d=4 与 d=8 全池 Poisson PLDS。
- **嵌套初始化**：先用 P0-A/P1 冻结 d=4 全池拟合；构造 d=8 初值 `A8=blockdiag(A4, 0*I4)`、`Q8=blockdiag(Q4, 0*I4)`（按冻结 floor 处理）、`C8=[C4, 0]`、`b8=b4`、`mu0_8=[mu0_4,0]`、`V0_8=blockdiag(V0_4, 0)`；该初值的滤波对数似然必须复现 d=4 拟合（G-NEST 容差 `1e-6`）。
- **多种子与选择**：每鼠冻结 5 个 d=8 分支（1 个嵌套初始化分支 + 4 个 P0-C 前缀随机初始化分支，种子由 `sha256("magi_hg.p0c_high_dim_repair.v1|" + parts)` 生成，parts `("init", animal, rep)`，`rep=0..3`）；全部以相同 EMCFG 拟合并归档所有分支摘要（初值/终值 loglik、迭代、收敛、谱半径、有效秩、评价指标仅作记录）。最终模型**只按 fit 窗 `fit_loglik_laplace` 最大选择**（并列取较小 rep / 较少迭代），不按 eval 风险选种子。
- **验收门（通过前不得把 d=8 负面结果解释为高维神经动力学无用）**：
  - `G-NEST`：嵌入初值对数似然与 d=4 拟合差 `<=1e-6`；嵌套分支终值 loglik 不低于 d=4 拟合减 `1e-6`。
  - `G-EM-MONO`：所有分支 `final_loglik >= initial_loglik - 1e-6`，无异常似然下降；所有分支谱半径 `<=0.995+1e-9` 且数值有限。
  - `G-BRANCH-COMPLETE`：5 个分支全部归档且选择规则可机械验证。
  - 诊断（不设二值门）：报告谱半径退化（`spectral_radius_A < 0.1` 标记为退化，参照既有 4 只动物 d=8 的 0.0074–0.0844）与坐标不变量有效动态秩：`stable_rank_A = ||A||_F^2/||A||_2^2`、`stable_rank_C = ||C||_F^2/||C||_2^2`、`effective_state_rank = tr(P_inf)^2/tr(P_inf^2)`。
- **坐标不变量重评维数与观测饱和**：在相同 eval 评分下比较 d=4/d=8 的 per-probe NLL/熵/覆盖率、探针预测协方差谱、以及 P1 同款小预算 `k_grid=[8,16,28]` task-vs-random（task 顺序由训练窗全池冻结解码器构造，随机重复与种子规则同 P1 外部复现）；不以潜态坐标逐个解释。

## 5. P1 共享状态与独立漂移联合模型（冻结设计；仿真先行）

- 模型：
  `z_{t+1} = A z_t + w_t, w_t~N(0,Q)`；
  `u_{i,t+1} = phi_i u_{i,t} + eta_{i,t}, eta_{i,t}~N(0,sigma_i^2)`；
  `Y_{i,t} ~ Poisson(dt * exp(b_i + c_i^T z_t + u_{i,t}))`。
- 先做四类仿真真值辨识（每类每鼠规模 720×40，6 只动物同规模、同一 fit/eval 几何与探针/池划分）：
  1. `T_SHARED`：纯共享 k=4 PLDS，无独立漂移；
  2. `T_IND_OU`：纯独立 OU（无共享潜态，`phi_i<1`）；
  3. `T_SHARED_OU`：共享 PLDS + 独立 OU；
  4. `T_SHARED_RW`：共享 PLDS + 独立随机游走漂移（`phi_i=1` 极限，非平稳边界）。
- 仿真生成参数以 P1 6 鼠冻结拟合为共享组件模板，独立漂移参数使用冻结先验网格；共享/漂移真值、优化器初值、过滤/EM 口径在单独 P1 协议中冻结。四类辨识门（阈值在该协议冻结时定义）至少检查：纯共享真值不产生虚假独立漂移；纯独立 OU/RW 真值不产生虚假共享潜态；共享+OU 真值能分离共享与独立方差来源并恢复漂移相关；共享+RW 真值报告非平稳辨识边界而不高估分离。
- **四类仿真辨识全部通过前，不直接在当前真实面板增加大量独立漂移参数，不拟合真实数据联合模型。** 该 P1 与既有 `p1_joint_stochastic_realization`（truths `S_PLDS/S_IND/S_GLM`）是不同模型、不同协议、不同仿真真值，不复用其分数作为证据。

## 6. 工程门、持久化与提交纪律

- 新建文件才可写；冻结协议、既有 `results/magi_hg/*`、既有文档/归档 JSON 全部只读导入。
- 所有输出 JSON 顶层 `"scored": false`, `"promotion": "none"`；协议 JSON 还须含 `design_doc_sha256`、全部参考 SHA、常量与分支阈值。
- 不提交 `.npz`、`*.tmp`、`__pycache__`；新增 JSON 逐项提交；提交后工作区必须干净。
- 运行命令从仓库根并显式设置线程环境变量与 `PYTHONPATH="$(pwd)"`；先 `check`，再优先跑 `CSH_ZAD_029` 与 `KS094` 的 `animal-cell`，再跑全部 6 鼠、`aggregate`、`validate`。
- 结果稿必须逐项列出精确数字、正面/阴性/混合结果同等归档，并重复披露同队列不同端点/维度非独立复现、P2 二次勘误后的 entropy gap 解释边界、无外部验证、阈值不得事后调整。

## 7. 修订记录

- v1（本文件）：首次冻结 P0-A/P0-B/P0-C/P1 口径；P0-A 作为本轮唯一立即执行者，其余三者在各自协议 JSON 冻结后执行。
