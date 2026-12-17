# P1-Latent-Dim × Observation Scaling 设计:潜态维数 × 可观测单元数格点、任务加权有限时域 Gramian 与 Poisson 局部 Fisher

状态:设计稿(2026-12-17),冻结协议前置;`scored=false`,`promotion="none"`。  
动机:P2-Fixed-Model 与 P2-Observation Scaling 均在固定潜态维数 `k_lat=4` 下观察到探针 12 单元 1s 端点预测 NLL(`E_REAL`)在 `k≤8` 附近早饱和,但该读数不能区分"潜态维数上限"与"任务相关有效秩/发放率信息量/观测噪声受限"。本轮直接改变潜态维数 `d` 与可观测单元数 `k`,并在同一批拟合上计算任务加权的有限时域可观测性 Gramian 与 Poisson 状态依赖局部 Fisher 信息。

## 1. 问题

1. 在观测预算 `k` 的二维格点 `d × k` 上,将潜态维数从当前 `d=4` 扩到 `d=8`(同时设 `d=2` 下界对照)后,探针 12 单元的观测饱和位置是否系统性右移?
2. `d=8` 相对 `d=4` 的预测 NLL 收益是否随 `k` 增大(即维数 × 观测预算交互为正)?
3. 在 Poisson 观测模型下,以任务加权有限时域 Gramian
   $$G_L=\sum_{j=0}^{L-1}(A^j)^\top J_S A^j$$
   (固定高斯 `H^\top R^{-1}H` 由局部 Fisher 矩阵 `J_S` 替代)测得的任务可观测信息量、任务有效秩、状态依赖性与发放率/噪声代理,是否解释经验饱和位置?
4. 若饱和位置不随 `d` 右移,则任务相关有效秩、发放率局部 Fisher 信息量与观测噪声代理是否已在小 `k` 饱和(用于区分机制,不作 promotion)。

## 2. 数据、几何与冻结配对

- 7 只小鼠 bin250 panel:CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048;fit 窗 440 箱、eval 窗 280 箱、总 720 箱、`dt=0.25`、`lags=4`、`horizon=8` 箱(2s;主端点 1s = 前 4 箱);原点 `origins_r0_abs` 48 个,与 P2 co-smoothing/Observation Scaling 逐位相同(`480..668` 步长 4)。
- 探针 12 单元由 `numpy.random.default_rng(4242).permutation(n_units)[:12]` 固定;观测池为全部非探针单元。池大小 PL033 19、PL050 22、KS043 31、UCLA048 31、CSH_ZAD_025 44、DY_009 58、DY_016 101。探针单元**永不进入** PLDS 拟合;探针解码器是评估时适配器(ridge=1e-6, intercept, offset=`log dt`,与 P2 `fit_probe_decoders` 同纪律,披露 D1)。
- **严格 NLB / 固定子集配对**:本轮不重新设计选区排序器。对 `task_riccati_probe`(rep=0)、`loading_norm_desc`(rep=0)与 `random_nested`(rep=0..4),直接读取 P2-Observation Scaling 冻结 cell 中同一 `(animal, strategy, rep, k)` 的 `subset` 与 `fit_seed`,在 `d=2/4/8` 三个维数上使用**同一子集、同一 fit_seed、同一 fit 窗**分别重拟合 PLDS。这样 `d` 的效应与子集选择/随机种子完全配对;G-PAIR 逐行核验子集与归档 P2 cell 逐位一致。
- **k 格点**:为兼容 `d=8`(`fit_plds` 要求 `d≤k`),本轮不包含 `k=4`;每只动物使用 `k_base={8,16}`,若池≥32 加 `k=32`,再加全池 `full`(若尚未包含)。得到 PL033 `{8,16,19}`、PL050 `{8,16,22}`、KS043/UCLA048 `{8,16,31}`、CSH_ZAD_025 `{8,16,32,44}`、DY_009 `{8,16,32,58}`、DY_016 `{8,16,32,101}`。所有 k 行均来自归档 P2 cell 已有行。
- **dimension 格点**:`d ∈ {2,4,8}`;所有 `(d,strategy,rep,k)` 均满足 `d≤k`。

## 3. 模型与拟合

- 模型:Poisson PLDS(状态 `z_t ∈ R^d`,计数 `y_{i,t} ~ Poisson(dt · exp(c_i^\top z_t + b_i))`),对每只动物、每个 `(d, strategy, rep, k)` 仅用 fit 窗 440 箱的观测子集 `S` 列做 Laplace-EM 拟合;探针列不进入拟合。
- 统一 EM 配置:`max_iterations=150, rel_tol=1e-5, spectral_cap=0.995`(= P2-Fixed-Model 的 F-CAP 数值稳定配置)。所有 d 使用同一配置,避免 50 迭代上限系统性惩罚高维模型;逐行记录 `em_iterations/converged/fit_loglik_laplace/spectral_radius_A` 与 `converged_false` 计数,不把未收敛当作门禁失败,但完整披露。初始化与 P2 一致:调用冻结 `m6_plds.fit_plds(..., rng_init=np.random.default_rng(fit_seed))`,默认 jitter 初始化。
- `fit_seed`:逐行复用归档 P2-Observation Scaling cell 的 `fit_seed`(其生成规则与 P2 相同:sha256 前 12 hex 对 `2**31` 取模);同一子集在三个 d 上使用同一 seed。
- **归档重放校准(G-REPRO)**:每只动物取 `task_riccati_probe, rep=0, k=16` 与 `random_nested, rep=0, k=16` 两行,用 P2 归档配置 `max_iterations=50, rel_tol=1e-5`、同 `subset`、同 `fit_seed` 重放 `fit_plds` 与评分,要求 `risk1_per_probe`、`E_REAL`、`E_BAYES_H` 与归档 P2 cell 的差异 `≤1e-12`。主 fit 使用 150 迭代配置,故主 `d=4` 行与归档 P2 50 迭代行不要求相等;该差异披露而非混用。

## 4. 端点

### 4.1 经验预测端点

对每个 `(animal, d, strategy, rep, k)`:
- 用该子集拟合参数与 S 列因果滤波(filter_history_masked 空 mask 等价路径);探针解码器在 fit 窗滤波均值上拟合;用冻结 MC 预测 pmf 纪律(256 draws,n_grid=200,截断尾箱,种子 `90601 + oi*7919`,`origins_r0_abs` 48 个)评分。
- `E_REAL`:探针 12 单元 1s 端点(前 4 个 250ms 箱)预测 NLL 均值,nats/bin(主端点)。
- `E_REAL_2s`:同一 nll 数组在 8 个 250ms 箱上的均值(2s 次端点)。
- `E_BAYES_H`:模型自身预测 pmf 的 1s 熵均值(nats/bin);`E_MISMATCH_H = E_REAL − E_BAYES_H`(描述性;沿用 P2-Obs-Scaling 勘误,不称 KL/Bayes 风险失配)。
- 记录 `risk1_per_probe`(12 个探针的 1s NLL 均值)、`ent1_per_probe`、`risk2_per_probe`、`ent2_per_probe`、每行 `finite`。

### 4.2 饱和位置与维数右移主分支

- 每只动物/策略/d 的曲线用同一 k 下 rep 均值(先逐探针平均 rep,再对探针平均)。
- 饱和检验只在**倍增阶梯转换**上做:若 k 网格含 32,则 transitions = `[(8,16),(16,32)]` 加 `(32,full)`(若 full>32);否则 transitions = `[(8,16)]` 加 `(16,full)`(若 full>16)。这样与 P2 的倍增饱和判据一致,且每个动物至少有一次 transition。
- 对每条 transition `a→b`:用 12 个探针的 rep 均值风险向量 `r_a,r_b`,逐探针相对改善 `rel=(r_a-r_b)/max(r_a,1e-12)`;bootstrap 12 探针 2000 次,种子 `sha256("boot|animal|strategy|d|from|to")[:12] mod 2**31`;饱和判据同 P2:`mean(rel)<0.01` 且 95% CI 上限 `<0.02`;`mean(rel)<0` 也记为饱和相关(风险恶化)。
- `saturation_onset_k` = 第一个饱和/风险恶化 transition 的 `from`;`saturation_rank` = 该 transition 在列表中的下标(0,1,2...);若没有任何饱和 transition 则 `saturation_onset_k=None`,`saturation_rank=len(transitions)`(右删失,表示到全池仍在改善/未饱和)。同时记录 `k_star=argmin E_REAL` 与 U 型标记(风险在最小值后回升且末端高于最小值)。
- **主分支(仅 `task_riccati_probe`,7 只动物配对)**:
  - `shift_rank(a) = saturation_rank(a,d=8) − saturation_rank(a,d=4)`;正值表示 d=8 饱和位置比 d=4 右移。
  - `dimension_shift_right`:≥5/7 动物 `shift_rank>0` 且队列 median `shift_rank>0`;
  - `dimension_shift_left`:≥5/7 动物 `shift_rank<0` 且队列 median `shift_rank<0`;
  - 否则 `saturation_location_unchanged_or_mixed`。
  - 同一判据分别在 `random_nested`(5 rep 均值曲线)与 `loading_norm_desc` 上计算,作为次级/敏感性分支,不替代主分支。
  - 报告 d=8 vs d=2、d=4 vs d=2 的配对 `shift_rank` 与 exact Wilcoxon(单侧 greater + 双侧),仅描述。

### 4.3 任务加权有限时域可观测性 Gramian 与局部 Fisher

对每个拟合行,取 fit 窗 440 箱的因果滤波后验均值序列 `\hat z_t`(与探针解码器同一序列,不使用 eval 窗数据),观测子集行 `C_S ∈ R^{k×d}`、偏置 `b_S`、动力学 `A`、期望计数 `\hat μ_{i,t}=dt·exp(c_i^\top \hat z_t+b_i)`:
- **Poisson 局部 Fisher 信息(状态依赖)**:
  $$J_S(z_t)=\sum_{i\in S}\hat μ_{i,t}\,c_i c_i^\top=C_S^\top \mathrm{diag}(\hat μ_t) C_S.$$
  这是 Poisson 观测似然在状态 `z_t` 处对潜态的局部观测 Fisher/Hessian 线性化;明确它是**状态依赖的局部量**,不是全局精确 Bayes 风险或后验协方差。
- 状态平均:`\bar J_S = (1/T_f)\sum_{t=0}^{T_f-1} J_S(z_t)`(仅 fit 窗);状态依赖诊断:
  - 任务标量 `j_t=tr(W_task J_S(z_t))` 的均值/标准差/变异系数 `local_fisher_cv=std(j_t)/max(|mean(j_t)|,1e-12)` 与 q10/q90;
  - 逐时刻矩阵相对波动 `mean_t ||J_S(z_t)-\bar J_S||_F / max(||\bar J_S||_F,1e-12)`。
- **任务加权**:
  $$W_{\text{task}}=\frac{1}{m}W_p^\top W_p,\quad m=12,$$
  其中 `W_p` 是探针 12 行解码器权重(在 fit 窗滤波均值上拟合的评估时适配器);任务加权标量
  $$g_L=\mathrm{tr}(W_{\text{task}}G_L),$$
  `G_L` 定义如下。任务空间矩阵 `M_task = W_p G_L W_p^T / m`(12×12),`trace(M_task)=g_L`;任务有效秩 `task_eff_rank=(tr M)^2/tr(M^2)`;状态 Gramian 有效秩 `gram_eff_rank=(tr G_L)^2/tr(G_L^2)`。
- **有限时域 Gramian**:
  $$G_L=\sum_{j=0}^{L-1}(A^j)^\top \bar J_S A^j,\quad L=4\ (\text{1s 主}) \quad\text{与}\quad L=8\ (\text{2s 次}).$$
  这里观测矩阵 `H=C_S`,Poisson 状态依赖的实际观测精度 `R_t^{-1}=\mathrm{diag}(\hat μ_t)` 取代固定高斯 `R^{-1}`;`j=0` 使用 `A^0=I`。归档 `G_L4/G_L8` 矩阵(对称化)与标量 `g_L`、有效秩、特征值。
- **固定高斯代理对照**:为明确状态依赖与噪声近似的影响,同时计算 `\tilde J_S=C_S^\top \mathrm{diag}(\max(\bar y_{fit,i},10^{-6}))C_S`(用 fit 窗观测均值作为固定精度代理,对应 P2 `effective_noise` 的倒数),`\tilde G_L=\sum_j (A^j)^\top \tilde J_S A^j`, `\tilde g_L=tr(W_task \tilde G_L)`, `gauss_fisher_ratio=g_L/max(\tilde g_L,1e-300)`;并记录 `trace_J=tr(\bar J_S)`、`mean_mu_sum=\sum_i \overline{\hat μ_i}`(发放率信息量代理)。
- **Gramian/Fisher 诊断性汇总**:每动物/策略/d/k 报告 `g_L`、任务有效秩、状态依赖 CV、`trace_J`、`gauss_fisher_ratio` 随 k 的曲线;跨动物/d 汇总;并计算 primary 策略下 `8→16` 转换的经验风险改善与 `g_L4` 改善的 Spearman 相关(描述性,不作因果或 promotion)。

### 4.4 固定 k 的维数效应与交互(次级)

- 对每个共同 k(`8,16` 全动物有;`32` 仅大池动物;`full` 每动物自己的全池),定义 `ΔE(d8−d4;k)=E_REAL(d8,k)−E_REAL(d4,k)`(负值=d8 更好),同样报告 `d8−d2` 与 `d4−d2`;队列统计 median/mean/min/max/正负动物数/exact Wilcoxon。
- 观测预算交互:`interaction_8_16 = [E_REAL(d=8,8)−E_REAL(d=8,16)] − [E_REAL(d=4,8)−E_REAL(d=4,16)]`;正值表示 `d=8` 从 `k=8→16` 获得的 NLL 改善大于 `d=4`(支持维数限制随观测预算释放)。报告每动物值、队列 median/mean/正负计数/精确 Wilcoxon;若 k=16→32 存在,同样报告 `interaction_16_32` 于有大池动物。
- 同样计算 `Δg_L4(d8−d4;k)`、`g_L4` 从 8→16 的相对增益与 `gramian_risk_gain_spearman`(描述性)。

## 5. 统计口径与分支

- 队列统计:7 只动物(同批 panel,不同端点/不同 d/k 不是独立动物队列;不宣称独立队列复现)。配对差异用逐动物值;报告 median、mean、min、max、正/负/零计数与 exact Wilcoxon(单侧 `greater` 与双侧;使用冻结 `p2._wilcoxon_one_sided_greater` 同纪律,零差剔除并在 n_nonzero 记录)。
- bootstrap:仅用于各动物饱和判据;`N_BOOT=2000`;种子由上述 sha256 规则派生;不用于跨动物显著性。
- **主分支只由 `task_riccati_probe` 的 `shift_rank(d8−d4)` 按 §4.2 规则决定**;`random_nested` 与 `loading_norm_desc` 的分支仅作为敏感性标签。次级 `interaction_8_16`、Gramian/Fisher 曲线与相关均描述性;若主分支为 unchanged/mixed,以任务有效秩、`trace_J`、`gauss_fisher_ratio`、`local_fisher_cv` 解释机制,不改变主标签。
- 所有端点与分支不用于模型选择/promotion;`scored=false`,`promotion="none"`。

## 6. 门禁

| 门 | 判据 |
|---|---|
| G-PROTO | 协议 SHA 执行时重算一致;cell/score/validation 记录协议 SHA;协议字段与 runner 常量一致 |
| G-DATA | `p2.load_real_assets` 内部 SHA 校验;协议冻结的 P2 参考 artifact SHA 逐项重算一致;heldout/origins/几何逐位一致 |
| G-PAIR | 每行动物/策略/rep/k 的 subset 与归档 P2-Observation Scaling cell 同位置逐位一致;k_grid/probes/pool 一致 |
| G-REPRO | 每动物 2 个归档配置重放行(50 迭代)与归档 P2 cell 的 `risk1_per_probe/E_REAL/E_BAYES_H` 最大绝对差 ≤1e-12 |
| G-FIN | 所有 NLL/熵/Gramian/参数有限;`spectral_radius_A≤0.995+1e-9`;记录 `converged_false` 计数 |
| G-GRAM | 每行 Gramian 对称、PSD(相对容差 1e-8)、`G_L8−G_L4` PSD、`tr(W_task G_L)=tr(M_task)` 一致;记录最大残差 |
| G-CAUSAL | 冻结抽样行(`task_riccati_probe` d∈{2,4,8} k=16;`random_nested` rep0 d=4 k=16;`loading_norm_desc` d=4 k=16)在原点抹除起点及以后计数后,滤波态与协方差逐位不变(max_abs_diff=0.0) |
| G-NLB | 打乱探针 fit 窗计数后同种子重拟合(d=4,k=16 task 子集,150 迭代配置),PLDS 参数 `(A,Q,C,b,mu0,V0)` 逐位不变(max_abs_diff=0.0) |

## 7. 边界、披露与非目标

- **只新增本任务文件**;不编辑、不重跑、不覆盖任何既有冻结文件(`m6_plds.py`、`m6_1a_*`、`p2_cosmoothing.py`、`p2_obs_scaling_*`、`p2_fixed_model_*`、`wave1_*`、`p2_long_history_*` 等);只读导入纯函数;不写 `.npz`。
- 7 只动物是同一队列面板;不同 d、策略、k、1s/2s 端点是同一批动物的不同读数,不是独立队列复现;不做外部小鼠复现(另列 P1 方向)。
- 探针解码器为评估时适配器 D1;主 fit 150 迭代与归档 P2 50 迭代不同(G-REPRO 另行以 50 迭代校准);`d=8,k=8` 为方阵设置(潜态维数=观测单元数),保留并披露;EM 未收敛行保留并计入 `converged_false`。
- 局部 Fisher 是 fit 窗滤波轨迹上对潜态的局部线性化,不是全局精确后验/Bayes 风险;Gramian 使用 `\bar J_S` 状态平均并单独报告状态变异;高斯代理 `\tilde J_S` 仅作固定精度对照;探索性是诊断而非因果证明。
- 不跑 bin50、不做外部动物队列、不做联合随机实现/自由生成、不做多维漂移;这些是后续 P1/P2 任务。阴性/边界结果同等归档。

## 8. 产出文件(全部新增)

- `docs/MAGI_HG_P1_LATENT_DIM_OBS_SCALING_DESIGN.zh-CN.md`(本设计稿)
- `scripts/magi_hg_p1_latent_dim_obs_scaling_freeze_protocol.py`
- `results/magi_hg/p1_latent_dim_obs_scaling_protocol.json`
- `experiments/magi_hg_round/p1_latent_dim_obs_scaling.py`
- `results/magi_hg/p1_latent_dim_obs_scaling_cells/{animal}_latent_dim_cell.json`(7 个)
- `results/magi_hg/p1_latent_dim_obs_scaling_score.json`
- `results/magi_hg/p1_latent_dim_obs_scaling_validation.json`
- `docs/MAGI_HG_P1_LATENT_DIM_OBS_SCALING_RESULTS.zh-CN.md`
