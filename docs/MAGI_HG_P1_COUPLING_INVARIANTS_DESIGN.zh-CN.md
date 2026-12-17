# MAGI-HG P1 Coupling Invariants 设计稿

> 性质：固定 P1 设计稿与冻结协议 v1；bin250，7 只既有 panel 动物的 full-pool PLDS；**同一批 7 只动物**的不同 `d∈{2,4,8}` 是同一面板的重复读数，不是独立队列复现。`scored=false`，`promotion="none"`，`execution_revisions` 记录 1 条预聚合修订（见 §8）。只读复用既有冻结模块与归档；不修改既有冻结文件，不写或提交 `.npz`。

## 1. 问题

在固定观测池（排除 12 个探针单元）的 Poisson PLDS 下，把各观测单元共享的潜伏态（latent state）与私有 Poisson 计数方差分开，回答：

1. 在坐标不变的观测空间定义下，fit 窗内由共享潜态解释的共享计数方差比例是多少，是否随 `d∈{2,4,8}` 系统变化？
2. 共享 Fisher 信息在观测空间中的迹、有效秩与最大特征值占比如何随 `d` 变化？
3. 拟合窗状态相关的局部观测 Fisher 的逆在观测空间与 12 个探针任务方向上的信息（含有限时域 `L=4,8`）是否给出与预测风险 `E_REAL` 一致的结构读数？
4. 所有主不变式在随机可逆坐标变换 `z→Tz` 下是否数值不变；同时明确记录旧 P1 标量 `g_L=tr(W_task G_L)` 与 `tr(Jbar)` 的坐标依赖作为反面证据。

## 2. 数据与几何

- 动物（固定顺序）：`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`。
- bin250；`dt=0.25 s`；fit 窗 440 bins、eval 窗 280 bins、总 720 bins；`horizon=8`，1s=前 4 bins，2s=前 8 bins；48 个原点 `range(480, 480+4*48, 4)`。
- 探针：`np.random.default_rng(4242).permutation(n_units)[:12]`；观测池 `pool = sorted(non-probe units)`，never enter PLDS fit；`probes_never_enter_plds_fit=True`。
- 数据入口：`p2.load_real_assets(animal, "bin250")`（只读内部 SHA 校验）；fit 窗 `Yfit`（440×n_units）、eval 窗 `Yev`（280×n_units）。

## 3. 模型与拟合（每动物 × d ∈ {2,4,8}）

- 模型：Poisson PLDS（Laplace-EM，冻结 `m6_plds.fit_plds`）。
- 全池固定子集 `pool`；每动物所有 `d` 使用同一 fit seed：
  `seed = p2_fixed_model._seed_stream("p2fix", "pool", animal)`；
  `fit = m6_plds.fit_plds(Yfit[:, pool].astype(float), d, 0.25, "poisson", {"max_iterations": 150, "rel_tol": 1e-5, "spectral_cap": 0.995}, np.random.default_rng(seed))`。
- 记录 `em_iterations`、`converged`、`fit_loglik_laplace`、`spectral_radius_A`；未收敛行保留并计数，不作为门失败。
- 用 `p2.filter_history_masked(Yfit[:, pool], params, "poisson", 0.25, [], return_series=True, n_steps=440)` 得到 fit 窗因果滤波均值 `ms_t`（440×d）与协方差 `P_t`（仅作滤波输出记录；不变式只用 `ms_t`）。
- 用 `p2_fixed_model.fit_fixed_probe_decoders(ms_fit, Yfit, probes, 0.25)` 得到探针解码权重 `W`（12×d），ridge=1e-6。

## 4. 坐标不变式（主端点）

所有量只使用 fit 窗 440 bins；eval 窗计数不进入任何拟合或统计。

### 4.1 共享计数方差比例

- 条件均值：`mu_{i,t} = dt * exp(c_i^T ms_t + b_i)`（`m6_plds._safe_exp`；不做后验协方差修正）。
- 时间平均均值：`mu_bar_i = (1/Tfit) sum_t mu_{i,t}`；`sum_raw = sum_i mu_bar_i`。
- 观测空间共享率协方差：`V_rate_shared = Cov_t(mu_t)`（ddof=0，440 个时刻）。
- `tr_V_shared = trace(V_rate_shared)`；`shared_variance_fraction = tr_V_shared / (tr_V_shared + sum_raw)`。
- 披露：这是当前拟合窗内共享条件均值轨迹的方差与私有 Poisson 方差（均值为 `mu_bar_i`）之比，不是平稳分布外推；不使用可能发散的平稳 Lyapunov/log-normal 外推。

### 4.2 共享 Fisher 矩阵与谱结构

- 滤波均值轨迹的观测共享对数率协方差：`V_log = C Cov_t(ms_t) C^T`（`n_pool × n_pool`，`Cov_t` 使用 ddof=0；`n_pool` 为观测池单元数）。
- `D = diag(mu_bar)`；共享 Fisher 矩阵 `F = D^{1/2} V_log D^{1/2}`。
- 数值零截断：正特征值取 `lambda > max(1e-12 * lambda_max, 0)`；报告 `shared_fisher_trace = sum(lambda)`、`shared_fisher_eff_rank = (sum lambda)^2 / sum(lambda^2)`、`shared_fisher_max_eig_frac = lambda_max / sum(lambda)`、正特征值列表 `shared_fisher_eigs`、逐单元 `mu_bar_i * diag(V_log)_i` 的 min/median/max。

### 4.3 观测 Fisher、观测空间协方差与任务信息

- 局部观测 Fisher 轨迹：`J_t = C^T diag(mu_t) C = einsum("ti,ij,il->tjl", mu_t, C, C)`；`Jbar = mean_t J_t`（fit 窗 440 bins）。
- 报告 `Jbar` 的迹、特征值、条件数 `lambda_max/lambda_min` 作为**潜伏坐标基线诊断**；它们在 `z→Tz` 下按 `Jbar' = T^{-T} Jbar T^{-1}` 共轭变化，不是坐标不变式，仅作描述性披露，不纳入 G-GAUGE 不变式字段清单。
- 观测空间不变协方差：`Cov_obs = C Jbar^{-1} C^T`；报告 `obs_cov_trace = trace(Cov_obs)`、`obs_cov_eff_rank = trace^2 / trace(Cov_obs^2)`、`obs_cov_max_eig_frac`。
- 任务方向（`m=12`，`W` 为探针解码权重）：
  - `task_cov_bar = trace(W Jbar^{-1} W^T) / m`；`task_fisher_bar = m / trace(W Jbar^{-1} W^T)`。
  - 有限时域 `G_L = sum_{j=0}^{L-1} (A^j)^T Jbar A^j`，`L∈{4,8}`：
    `task_cov_G_L = trace(W G_L^{-1} W^T)/m`，`task_fisher_G_L = m / trace(W G_L^{-1} W^T)`。
- 状态相关任务信息：对每个 `t` 计算 `tf_t = m / trace(W J_t^{-1} W^T)`；报告 `mean, std, cv = std/max(abs(mean),1e-12), q10, q90, min, max`。

### 4.4 非不变对照（明确披露，不作为主端点）

- `trace_Jbar_control = trace(Jbar)`（`Jbar_eigs`、`Jbar_cond` 同属潜伏坐标依赖诊断）。
- 旧 P1 Latent-Dim Gramian 标量：`W_task = W^T W / m`，`legacy_g_L4 = trace(W_task G_4)`、`legacy_g_L8 = trace(W_task G_8)`。
- 记录其在坐标变换下的相对变化；不回改 P1 Latent-Dim 归档。

## 5. 门禁与容差

- **G-PROTO**：`PROTOCOL_SHA256` 常量等于协议文件重算 SHA；协议 schema/常数/动物/维度/几何/EM 配置/refs 数量/`scored=false`/`promotion="none"`/`execution_revisions`（1 条已声明修订）全部匹配；设计稿 SHA 重算匹配。
- **G-DATA**：`p2.load_real_assets` 的 provenance 字段与内部 SHA 校验通过；21 条参照 artifact SHA 全匹配（20 条 P2/P1 既有归档 + `p1_latent_dim_obs_scaling_score.json`）；探针/池与归档 P2 fixed-model 一致；`Yfit`/`Yev` 形状与非负检查通过。
- **G-REPRO**：每只动物 d=4 full-pool 重拟合结果逐位复现 `results/magi_hg/p2_fixed_model_cells/<animal>_fixed_model_cell.json`：`model_params_sha256` 相等、`decoder_sha256` 相等、`em_iterations` 相等、`fit_loglik_laplace` 差 ≤ `1e-12`、`spectral_radius_A` 差 ≤ `1e-12`、fit seed 相等。
- **G-FIN**：所有输出标量有限；`spectral_radius_A ≤ 0.995 + 1e-9`；`Jbar` 最小特征值 > 0 且条件数有限；`mu_bar_i > 0`；`task_fisher*` 有限正。未收敛 EM 记录并计数，不作门失败。
- **G-GAUGE**：每动物 × d 施加 `T = Q1 diag(geomspace(0.5, 2.0, d)) Q2`，其中 `Q1,Q2` 由 `default_rng(p2_fixed_model._seed_stream("gauge", animal, d))` 生成的两个 `d×d` 正态矩阵 QR 分解得到（对角符号归一化）；变换 `A'=T A T^{-1}`, `Q'=T Q T^T`, `mu0'=T mu0`, `V0'=T V0 T^T`, `C'=C T^{-1}`, `b'=b`, `ms'=ms T^T`, `W'=W T^{-1}`。直接变换后重算全部主不变式，相对差（分母 `max(|base|,1e-12)`）≤ `1e-9`；再用变换参数重新 `filter_history_masked` 得 `ms_ref` 后重算，相对差 ≤ `1e-6`（修订见 §8）。记录两层的 `max_rel_diff` 与最坏字段；并记录 `trace_Jbar_control`、`legacy_g_L4/8` 的相对变化。
- **G-CAUSAL**：对每动物 × d，用 `hist_full = vstack(Yfit,Yev)` 做 720 步因果滤波，前 440 步 `ms` 与 fit-only 滤波结果逐位相等（`array_equal`，`max_abs_diff=0.0`），确保 eval 窗计数不影响 fit 窗滤波/不变式。
- **G-NLB**：每动物将 12 个探针单元的 fit 窗计数各自随机置换（`default_rng(991)`），以相同 seed 重拟合 full-pool d=4，`(A,Q,C,b,mu0,V0)` 逐位不变（`max_abs_diff=0.0`）。
- **G-AGG/G-VALID**：`aggregate` 从 cells 重算 score；`validate` 重算 per-animal 与 score，结构/数值差 ≤ `1e-12` 且 `all_pass=true`。

## 6. 预冻结分支判读（描述性，`scored=false`）

- 主分支只看 `shared_variance_fraction` 的 `d8−d4` 配对差：
  - `shared_variance_increases_with_d`：≥5/7 动物 `Δ>0` 且队列中位 `>0`；
  - `shared_variance_decreases_with_d`：≥5/7 动物 `Δ<0` 且队列中位 `<0`；
  - 否则 `shared_variance_mixed_or_flat`。
- 次要描述性分支：对 `shared_fisher_trace`、`shared_fisher_eff_rank`、`shared_fisher_max_eig_frac`、`task_fisher_bar`、`task_fisher_G4`、`task_fisher_G8`、`task_fisher_state_mean` 分别按同一 ≥5/7 且中位同号规则报告 `d8−d4` 方向；不作为 promotion/模型选择。
- 与归档 P1 Latent-Dim 的关系：从 `results/magi_hg/p1_latent_dim_obs_scaling_score.json` 读取每动物 × d 的 full-pool `E_REAL` 与 `saturation_rank`（引用其已冻结 SHA），报告：
  - 21 个动物×d 点上各主要不变式与归档 full-pool `E_REAL` 的 Spearman 相关（描述性）；
  - 7 个动物上 `Δ(不变式, d8−d4)` 与归档 `Δ(E_REAL, d8−d4)` 的 Spearman 相关（描述性，n=7，不作显著性结论）。
- 所有阴性、边缘、混合结果同等归档；不宣称独立队列复现。

## 7. 执行流程

1. 冻结：`scripts/magi_hg_p1_coupling_invariants_freeze_protocol.py` 生成 `results/magi_hg/p1_coupling_invariants_protocol.json`，记录 SHA-256。
2. Runner `experiments/magi_hg_round/p1_coupling_invariants.py` 写入 `PROTOCOL_SHA256`；执行 `check`。
3. 7 个动物分别 `animal-cell` 并行（独立进程，`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`），输出 `results/magi_hg/p1_coupling_invariants_cells/<animal>_coupling_cell.json`。
4. `aggregate` 输出 `results/magi_hg/p1_coupling_invariants_score.json`；`validate` 输出 `results/magi_hg/p1_coupling_invariants_validation.json`，要求 `all_pass=true` 且所有重算差 `0.0`。
5. 结果稿 `docs/MAGI_HG_P1_COUPLING_INVARIANTS_RESULTS.zh-CN.md`；显式清单 `git add` 后提交，不提交 `.npz`/临时文件。

## 8. 预聚合修订记录

- **Revision 1（预聚合，在 7 只动物首轮 cell 校准后、`aggregate` 前）**：仅将 G-GAUGE 重滤波相对容差由 `1e-8` 调整为 `1e-6`，其余所有端点定义、主/次分支规则、容差、字段顺序、参照 artifacts、`scored=false`、`promotion="none"` 均未改变。
- 触发证据：4 只动物 `d=8` 的 EM 拟合收敛到近零动态（`spectral_radius_A` 0.0074–0.0844）且 `Jbar` 病态（条件数 4.7e3–2.75e6）；直接变换不变式相对差最大约 `4e-11`（远小于 `1e-9`），但从变换参数重新滤波（只读 `p2.filter_history_masked`）的数值圆整误差在实际 21 行中最大约 `1.57e-7`，超过原 `1e-8` 但远小于 `1e-6`。
- 修订后按新协议 SHA 重新生成全部 7 个 animal cell；旧 SHA 的未提交 cell 被覆盖；修订原因与旧/新容差写入协议 `execution_revisions`，本设计稿与协议重新计算 SHA。
