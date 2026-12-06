# B1 状态闭合区分：数学实验卡

_状态：`DESIGN_ONLY_NOT_RUN`；执行发布为 `false`。两卡依序：先 B1-CAL-1 闭合正对照，再 B1-CAL-2 隐藏旧滞后负对照。_

---

## 📋 共用执行契约

### 目标与范围

问题是：当 composed 与直接 `2h` 预测器表现不同，如何区分固定有限估计/正则化/校准/选择流程造成的评分差，与目标过程确有指定局部状态闭合或缺失历史？两卡都是**完全指定的合成方法校准**，不是生物机制模型。只有显式的 `state_h`、派生 `state_composed_2h`、`state_direct_2h` 三个 law 进入拟合比较；该命名的 main-pair subprocedure 不是完整七头 B1，也不保留或替代 full-current-channel、state-plus-current-channel、full-Y Ridge、clock 参考。

既有 B1 的 composed 与 direct law 都用相同 `S_t=(x_t,x_(t−29))`。既有负的 composed−direct 平均风险差不是历史消融；较低 held-out NLL 不证明两 law 相等、CK 等式、真实状态闭合或生物机制。[既有结果](../toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md)与[不可变模型协议](../toyoshima_state_kernel_b1_design/model_protocol.json)。

### 不可变来源与 DGM 模板

四个只读模板一一对应 record × outer fold。DGM 参数从保存的 final `state_h` K1 affine-Gaussian 头、其 final native temperature 和同文件 PCA chart 派生；不得拿 fold 1 模板生成 fold 2 数据，反之亦然。四个保存的 `state_h` 和 `state_direct_2h` 均为 K1、`η=0.05`；它们是已拟合模型的受控模板，**不是**真实生物过程真值。每个对应的一步状态 companion 谱半径已报告约为 `0.88–0.92` 且 `<1`；执行时仍须按下式从所指向量重算并记录，不做稳定化修补。

| record / fold | 只读参数 JSON | SHA-256 | 参数 JSON pointer |
|---|---|---|---|
| `6 / 1` | [`record_6_outer_1_parameters.json`](../toyoshima_state_kernel_b1_round/training_run_current_readiness/record_6_outer_1_parameters.json) | `c1cfbbea2d508d2edea4e113ac2bb241dafdb93766f427435ed1fd3c1f6ce022` | `/fit_heads/state_h/model`, `/fit_heads/state_h/temperature`, `/pca_chart` |
| `6 / 2` | [`record_6_outer_2_parameters.json`](../toyoshima_state_kernel_b1_round/training_run_current_readiness/record_6_outer_2_parameters.json) | `29fc0cd2a9c6bec18d64039811d74493a89525d8de4737c6ba3053c1a6def282` | 同上 |
| `4 / 1` | [`record_4_outer_1_parameters.json`](../toyoshima_state_kernel_b1_round/training_run_current_readiness/record_4_outer_1_parameters.json) | `5442d13a4457186fcf5ae88a489c2d09607c5dd419c08b658136060afb01ac61` | 同上 |
| `4 / 2` | [`record_4_outer_2_parameters.json`](../toyoshima_state_kernel_b1_round/training_run_current_readiness/record_4_outer_2_parameters.json) | `4cf79516b4f2df087df331813db490f101bf41d1890a660928920e1979d3b74b` | 同上 |
| B1 model specification | [`model_protocol.json`](../toyoshima_state_kernel_b1_design/model_protocol.json) | `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620` | immutable preprocessing, grids, splits, scoring and sampling contract |

SHA-256 values above were obtained from the referenced files; all source files remain read-only. The protocol JSON file holds the same hashes/pointers and complete machine-readable parameters.

### Record clock, inputs and split geometry

Use 6000 float64 latent/output frames per synthetic dataset and native channel counts `C=83` (record `6`) or `C=58` (record `4`). Keep records independent. Use `h=29` and `2h=58`; no horizon search. Reuse exact cycle edge arrays, phase fields, intervals, and common-support counts in the immutable protocol. For each frame-block `[a,b)`, origins are every integer `t` with `t∈[a,b)`, `t≥max(a,29)`, and `t+58<b`; stride is one. The endpoints `x1=x_(t+29)` and `x2=x_(t+58)` must both lie in the same designated block; past context may precede its block. Attribute origin to its start cycle, including when an endpoint crosses an edge.

Per record, the two outer folds retain the original cycle splits:

| Fold | Inner fit / calibration / validation | Final fit / calibration / test |
|---|---|---|
| 1 | cycles `[0,6)` / `[6,8)` / `[8,10)` | `[0,8)` / `[8,10)` / `[10,12)` |
| 2 | `[0,8)` / `[8,10)` / `[10,12)` | `[0,10)` / `[10,12)` / `[12,17)` |

相位只用于既有 phase harmonics：`φ(t)=2π frac((t−f_round)/(2p_round))`，`frac(z)=z−floor(z)`；`(f_round,p_round)=(171.256,171.256)` 对 record `6`，`(171.409,171.409)` 对 record `4`。两卡对同一 record 共用 **原 B1 存储 nominal stimulus** `u_nom(t)`；唯一身份来源为 `experiments/toyoshima_state_kernel_b1_round/metadata_preflight.json` 的 `record_preflights["4"|"6"].source_identity.inputs.stimulus`，按既有 project-root 相对路径/`DATA_ROOT/"stimulus"/f"{record_id}.npy"` 契约解析：
| record | 原路径 | bytes | SHA-256 |
|---|---|---:|---|
| `4` | `data_ladder/c_elegans_salt/stimulus/4.npy` | 24128 | `8a5d6a0209de54a68eb893081f8f29d306dae19787ec2491f75739fa9e75565e` |
| `6` | `data_ladder/c_elegans_salt/stimulus/6.npy` | 24128 | `7ae700eb63aece6b8d872a3e49b71d582bbc5ada38d226486f1c3d0937a43210` |
本设计只读上述元数据，不加载数组 payload。只有另行授权执行时，才读取既存小型 NPY（`allow_pickle=False`），取原 `(1,6000)` 数组第一行并按帧序使用；计算时允许 float32 到 float64 的无损数值提升，不可修改原值、重建、从相位生成、插值、重采样或换序。C1 使用这一 `u_nom`；C2 的真均值仍为既定谐波 `m_t=C_m h_4(φ_t)`，但其拟合器同样获得完整原始 `u_nom` 输入路径。每个一 `h` 特征路径是 `[u_nom(t),…,u_nom(t+28)]` 加 origin `t` 的八个谐波 `(sin φ,cos φ,…,sin 4φ,cos 4φ)`；later segment 从 `t+29` 开始，direct `2h` 为 `[u_nom(t),…,u_nom(t+57)]` 加 origin-`t` 谐波。绝不重复 origin 或 endpoint 输入；composed 第二核使用 later segment phase origin。

The DGM operates on **29 interleaved macro-index chains**, not a native-frame VAR(2): for `r=0,…,28`, chain coordinates are `x_(r+29k)`. Dense stride-1 B1 origins overlap; 6000 native frames are not 6000 independent macrosteps. The `K=I_29` and `K_rr′=0.95^|r−r′|` settings are only macro-index residual stationarity/correlation brackets. They do not assert native-one-frame stationarity or equivalence to real calcium correlation.

### Observer and refit chart

For each template, read its saved PCA chart `(μ_src, s_src, V3, λ3)` and define

`L = diag(s_src) V3 diag(sqrt(λ3))`, `Y_t = μ_src + L x_t`.

Here `V3` is stored as `C×3`; thus `L` is `C×3` and full column rank. `Y_t` is noiseless and has the original record's channel count. This is a synthetic observer, not decoded real `Y`. Do not add smoothing, detrending, temporal sensor mixing/diffusion, float32 quantization, or hidden observer memory. In each inner/final stage refit channel standardization and PCA3 **only on that stage's fit-prefix frames**, under the exact B1 rules. Since `L` has rank 3 and the fit-prefix latent covariance has rank 3, the standardized observation still has rank 3; its retained PCA3 spans the latent signal subspace and the induced map `x↦x_stage` is invertible. If the frozen rank/eigenvalue guard fails, preserve that failure; never reduce dimensions or add jitter. Synthetic arrays use new synthetic provenance and must never be presented as old readiness or real-data hashes.

### Main-pair fitting, calibration and scoring

Each finite-data realization independently runs the same frozen B1 main-pair subprocedure. Fit-prefix PCA, GMM input scaler, conditional model, and weights are stage-specific. Fit origins use cycle-equal weights `w_t=1/(C_fit n_c)` for an origin in fit cycle `c`, where `n_c` is its common-support count. Output coordinates are stage-whitened PCA `x`, identity-scaled, in dimension 3 for `state_h` and ordered `(x2,x1)` dimension 6 for `state_direct_2h`.

- For both GMM heads fit every `K∈{1,2}` × `η∈{0.05,0.10,0.25,0.50,1.00}` candidate. Shrink each standardized joint covariance as `C_η=(1−η)C+ηI`; use Cholesky only, never jitter, pseudo-inverse, clipping, feature deletion or diagonal fallback. K1 is the weighted joint-moment Gaussian anchor. K2 uses the frozen weighted shrinkage EM: PCG64 seeds `0,…,7`, unchanged and identically reused in every fit; `card/template/replicate/arm` are audit labels only and MUST NOT rehash or change these fit seeds. Use weighted k-means++ initialization; at most 500 iterations; convergence after a complete update when maximum absolute change is `≤1e−8`; a finite valid cap iterate remains valid; within a configuration choose the valid start with greatest cycle-weighted training joint log likelihood, exact tie to lower seed. Independent dataset realizations come from independent DGM-noise streams; reusing the fixed B1 fitter seeds does not induce replicate dependence conditional on each dataset. Invalid starts/configurations and numerical failures retain the original explicit statuses and no fallback.
- For each candidate select native covariance temperature from `T_j=10^(−1+0.025j)`, `j=0,…,80` (`0.1…10`). Temperature selection minimizes cycle-equal native calibration NLL; exact ties choose minimum `|log T|`, then lower `T`. Multiply each native conditional covariance by `T`; do not change means or conditional weights. No calibration mean correction.
- Inner selection is unchanged: select `state_h` K/η by validation **composed 2h joint NLL after native 3D calibration**; select `state_direct_2h` K/η by its own validation native 6D joint NLL. Exact GMM configuration ties choose smaller K then larger η. Refit each selected configuration and transforms on final fit; refit its temperature on final calibration; score final test once. Use no composed 6D Gaussian moment match, extra composed temperature, CK penalty, rollout pseudo-label, or validation/test tuning.
- 精确联合 `NLL_comp=−log k_h(x1|S_t,D_first)−log k_h(x2|x1,x_t,D_later)`，direct 精确 `NLL_direct=−log q_2h(x2,x1|S_t,D_2h)`。观测 `x1` 只用于此 joint-density 评价；自由生成必须先采样 `x1` 再转移。统一主估计量是 `ΔNLL_comp_minus_direct=NLL_comp−NLL_direct`，每个六维目标的 nats。另报告每个 law 的 `NLL_law−NLL_true`、绝对 exact NLL、energy score (ES) 和 model-disagreement energy distance (ED)。有限样本的 `NLL_law−NLL_true`/`ΔNLL` 是随机评分差，可为负；它们不是逐 origin/replicate 必须非负的 KL gate。无 iid frame/cycle 检验、bootstrap、跨记录合并、统一阈值或全局科学 pass。
- Use a dedicated SHA-256 `Generator(PCG64(seed))` stream for each dataset DGM noise, with namespace `card={card_id}|template={record}_{outer_fold}|replicate={zero_based_replicate}|arm={arm_id}|stream=trajectory`; use the first eight digest bytes as an unsigned big-endian integer. Exact arm IDs are declared in `protocol.json`; C2 lambda arms have distinct IDs and independent generation streams (no paired-generation common random numbers). Forecast Monte Carlo has separate streams for each `card|template|replicate|arm|forecast_id|record|fold|stage|origin|batch`; it is intentionally extended to prevent reusing old B1 draws across replicates, but does not change the fixed K2 fit seeds. Preserve B1 per-sample law draw order, independent forecast-law streams, no ES common random numbers, and sequential first-step then second-step composition draws. Use 8 independent batches ×16 draws per origin/law (128 total), reuse each law's draws for ES/ED, and report cycle MCSE as sample SD of eight batch cycle-means divided by `sqrt(8)`. NLL is exact, not Monte Carlo.

绝对 NLL 按 fold/cycle 保留在各自 stage-specific PCA chart 中。每个同目标 `ΔNLL_comp_minus_direct` 及 `NLL_law−NLL_true` 的同臂 Jacobian 相消；chart 可逆时这些差值可在匹配 template/fold 的跨臂比较中使用，但绝对 NLL 不可跨 chart 池化。ES/ED 非 affine invariant：只保留 B1-chart 值作臂内诊断，不跨臂比较或池化绝对 ES/ED；不增加 latent-coordinate 重评分或采样。

### Replication, failure and inference boundary

独立单位是一个完整的合成 6000-frame 数据集，不是 frame、origin、cycle 或 residue chain。每个预声明 template × correlation block × arm 恰运行 `R=100` 个独立复制；不 repeat-until-favorable。Card 1 先抽初始堆叠状态再按宏步递增抽创新块；Card 2 依次抽 `k=−2,−1,0` 初始 residual block，再按宏步递增抽创新块。二元方法属性频率的最坏单臂 Monte Carlo SE 为 `sqrt(0.25/100)=0.05`；只适用于单臂频率，不适用于跨臂频率差或 `g`，也不是生物学 80% power 或尾部精度承诺。报告 replicate 分布（mean、SD、median、IQR、经验 2.5/97.5% 分位数）；若给二项区间，须标为模拟方法频率的 Monte Carlo 区间。记录/模板和 fold 分开；不把 cycle 数当作动物重复。

Preserve B1 statuses such as `unsupported_no_origins`, `comparison_not_estimable`, invalid candidate/start, selected-final-fit failure, Cholesky/numerical failure and unexpected exception. Do not delete rows or valid subsets silently, retry failed fits, rerun failed replicates, or tune on results. A failed release/oracle gate blocks the next card; no scientific outcome is an automatic pass/fail gate. No all-metric-wins rule.

---

## 🧪 B1-CAL-1：闭合正对照

### 假设、估计量与区分性预测

**DGM 条件真值**是由对应 record/fold 已保存 `state_h` K1 参数诱导出的稳定仿射 Gaussian h 核，不主张它代表生物真值。其 direct `2h` truth 由同一核的两步解析组成定义。比较三个互不替代层次：

1. **Oracle 层：** 真 composed law 与解析 direct `p_2h` 的精确 KL、`ΔNLL` 与总体 ED 均为 0；这是数学实现门。
2. **Population moment 层：** 每个 template 的 K1、固定 `η=0.05` 总体矩估计分别使用 expected temperature-grid calibration 与固定 `T=1` 对照。正的期望 excess 是固定收缩/温度规则的非消失总体偏差；样本数趋于无穷时也不会消失。
3. **Finite selected 层：** 从完整 DGM 采样后运行上述原主配对 inner-selection/final-refit 管线；估计其每折/周期配对评分差及独立 dataset replicate 分布。这里不是“总体 K1 偏差 + 有限 N 方差”的严格可加分解，也不是用 K1 population 结果代替完整 K1/K2 选择流程。

| 候选解释 | 预先预测 | 可反驳/失败模式 | 解释上限 |
|---|---|---|---|
| 真局部 closure | oracle `p_comp=p_2h`，oracle excess 与 oracle `ΔNLL` 为 0 | 独立实现的解析 joint 高斯与 composed 密度不一致，阻断后续执行 | 只验证所声明数学 DGM/程序，不证明真实记录闭合 |
| 固定 shrinkage/calibration 偏差 | K1 `η=.05` population moment law 与 truth 可有严格正 excess；expected `T` 可能改变宽度，但不提供均值校正 | `T=1` 和 expected-grid `T` 结果均须照实给出；若 moment/解析 score 实现不匹配则是实现失败 | 不能把非零总体 excess 归为纯有限样本方差；温度只缩放协方差 |
| 有限估计与选择 | 真实闭合下 finite selected `ΔNLL`、ES、ED 可偏离 oracle 零并在 replicate 间变动 | 若 valid support/fit 不足或失败率高，标 indeterminate/failure，不以有利 subset 代替 | 某一方向的 finite gap 与 estimator/选择相容，不证伪真 closure，也不证明它是现实 B1 的唯一原因 |
| DGM 模板边界 | 四个模板只表示保存的四个 `state_h` 拟合核 | 任一 `ρ(F)≥1`、参数非有限或协方差非正定，模板不释放、不临时稳定化 | 不把 fitted-template calibration 外推为生物机制或真实历史结论 |

### DGM 参数抽取与真值构造

对每个只读参数文件的 `/fit_heads/state_h/model`，使用单一 component 的 `joint_means[0]=μ_J`、`joint_covariances[0]=Σ_J`、`input_scaler.mean=a`、`input_scaler.scale=s`、final `/fit_heads/state_h/temperature=T_f`。令 `Σ_XX=Σ_J[0:43,0:43]`、`Σ_ZX=Σ_J[43:46,0:43]`、`Σ_XZ=Σ_ZXᵀ`、`μ_X=μ_J[0:43]`、`μ_Z=μ_J[43:46]`。严格按 Cholesky solve 定义

`H = Σ_ZX Σ_XX^(−1)`, `β = H diag(s)^(−1)`, `b = μ_Z − H(μ_X + diag(s)^(−1)a)`.

`X_raw=[x_t(3),x_(t−29)(3),u_nom(t:t+29)(29),h_4(φ_t)(8)]`，按模型协议的原 feature order；于是 `β=[A | B | G]`，其中 `A,B∈R^(3×3)`，`G∈R^(3×37)`。条件创新协方差

`Q = T_f [Σ_ZZ − Σ_ZX solve(Σ_XX,Σ_XZ)]`, `Σ_ZZ=Σ_J[43:46,43:46]`.

这里 `T_f` 是保存的 final native output variance temperature；`Q` 是**已校准 h 核**协方差。受驱动宏步 truth 为

`x_(t+h)=b+A x_t+B x_(t−h)+G D_h(t)+ε_(t+h)`, `ε_(t+h)~N(0,Q)`.

在 macro-index `k` 令 `ξ_(r,k)=(x_(r+29k),x_(r+29(k−1)))`、`F=[[A,B],[I_3,0]]`、`W=[[Q,0],[0,0]]`。每模板须验证 `ρ(F)<1`，再解唯一稳定离散 Lyapunov 方程 `P=F P Fᵀ+W`。初始化各 residue 堆叠状态为高斯，`E ξ_(r,0)=0_6`，`Cov((ξ_(0,0),…,ξ_(28,0)))=K⊗P`。创新在每个宏步满足 `Cov((ε_(0,k),…,ε_(28,k)))=K⊗Q`，各宏步创新块相互独立且独立于初始状态。此为稳定残差协方差和声明有限初始均值；已知输入只从记录内 `t≥0` 的首次递推起作用，不外推未知的记录前输入。生成所有落在 `0…5999` 的帧值。

对任一 `t` 和已知全路径，令 `d_1=D_h(t)`、`d_2=D_h(t+29)`（第二步必须用 later segment，不得重复 `D_h(t)`），`m_1=b+A x_0+B x_-+Gd_1`、`m_2=A m_1+B x_0+Gd_2+b`。真 `p_h` 是 `N(m_1,Q)`；有序 direct target `(x2,x1)` 的真值为

`p_2h = N(([m_2,m_1]), [[Q+AQAᵀ, A Q],[Q Aᵀ,Q]])`.

相同链各宏步 innovations 独立，所以真两步 joint density 精确分解为 `k_h(x1|x0,x_-,D_first) × k_h(x2|x1,x0,D_later)`，其中 `D_later=D_h(t+29)`，第二因子才用 joint-density query `x1`；自由生成时第二因子必须输入采样得到的第一步 `x1`。跨 residue 同步相关不改变只条件于同 residue `S_t,D` 的边际 h/double-h 真律。

### Population moment 与 expected calibration 子分析

在每个模板/匹配 fold 的**最终** fit/calibration/test 几何上做一次确定性 population 分析；不构造一条模拟轨迹。Population chart 也和 finite sampled train-prefix PCA 区分：按已知 DGM 递推的逐帧 `E[Y_t]`、`Cov(Y_t)`，对最终 fit-frame 行分布用解析 total mean/covariance 完整计算 B1 channel mean/SD 与 standardized covariance，再按 B1 eigh/orientation 规则得 population PCA3。要求其 map 对源三维潜变量可逆；否则适用原 rank failure status。由已知有限 origin/phase/输入路径和每个 origin 的解析状态/目标高斯矩，按 B1 cycle-equal weights 计算加权均值/方差/协方差：

`Cov_w(V)=Σ_t w_t{Cov(V_t)+(E[V_t]−E_w[V])(E[V_t]−E_w[V])ᵀ}`.

严格使用 B1 input variance scaler、K1 shrinkage joint moments、`η=.05` 与解析 conditional Gaussian，分别拟合 `state_h` 和独立 direct `(x2,x1)` K1。`state_h` expected temperature 只在其最终 calibration origin 上最小化真 h 条件分布下的 expected native 3D NLL；direct expected temperature最小化真 direct 条件分布下的 expected native 6D NLL。另将两 law 各自 `T=1` 的 population 结果作为固定对照；`T=1` 不是额外挑选自由度。期望 Gaussian NLL 对每个 origin 用

`E_p[−log N(Y;μ_q(X),TΣ_q)] = 0.5[d log(2π)+log|TΣ_q|+tr((TΣ_q)^(−1){Σ_p+E_p[(μ_p(X)−μ_q(X))(…)ᵀ]})]`.

对组成 law，分别对真实首步与真实第二步条件 law 求期望并相加；不另拟合 composed 温度。输出 test-cycle exact `ΔNLL`、两个 law 各自 `KL(p_truth||q)` 的 exact excess，以及在 K1 两 law 均 Gaussian 时的 mean/covariance KL 分量。此分解只适用于确为高斯的 law；finite K2 mixture/composition 不作 Gaussian 分解。Population shrinkage偏差与 finite procedure不是严格可加 bias–variance decomposition；population K1分析也不是完整 K1/K2 候选选择流程。跨 residue `K` 只改跨链依赖，不改每个单 origin 边际；此 population 分析每 template 计算一次，不重复当独立 block。

### Finite-data 原主配对流程与输出

每个 `record×fold template×K bracket` 预先固定 `R=100` 个**独立全数据集**复制；每复制完整 6000 帧。按匹配的同编号 record/fold 切分 fit/calibration/validation/test，inner 选择后 final refit，完整执行前述冻结 main-pair subprocedure。每复制最终输出如下，不把帧/cycle 当独立 replicate：

- `oracle`：analytic `p_h` composed、analytic `p_2h` direct 的逐 origin joint NLL；oracle `ΔNLL=0`、各自 excess `=0`、population `ED=0`，数值误差仅作数学实现 gate。
- `population_moment`：K1 `η=.05` 的 expected-grid temperature 及固定 `T=1` 两组结果，分开输出 `ΔNLL`、各 law excess、Gaussian mean/covariance excess 分量和每个 test cycle/fold 汇总。
- `finite_selected`：实采样 fitted law 的精确 `ΔNLL_comp_minus_direct`、`NLL_law−NLL_oracle`、每 cycle/fold support、cycle-equal mean/median/sign count、ES/ED 与 MCSE，以及每 template × bracket 的 100-replicate 分布和失败状态。有限的 excess log-score 是样本分数差，可为负；不以总体 KL 非负性逐条筛除 replicate。

数学实现 gate：解析 composed density 与独立直接 6D Gaussian log density逐项比较，固定 `abs(log p_comp−log p_direct)≤1e−10` nats（float64 log-density 数值容差）；该数值容差只用于实现检查，不是科学等价界或跨模型接受阈值。`F` 稳定、`Q` 正定、观测映射可逆也必须成立。任一 gate 不通过即停止，不运行 Card 2；通过只表示 DGM/评分数学实现正确，不是 B1 closure pass。

---

## 🧪 B1-CAL-2：隐藏旧滞后负对照

### 假设、估计量与判别预测

此卡不改扩实验架构，而是给同一 observer、输入路径、residue correlation bracket、记录/折几何和 main-pair candidate procedure 一个解析旧滞后控制。使用同一 phase basis 下的确定谐波均值。定义 `h_4(φ_t)=(sinφ_t,cosφ_t,…,sin4φ_t,cos4φ_t)ᵀ`、`m_t=C_m h_4(φ_t)`，固定

`C_m=[[0.25,0,0.10,0,0,0,0,0],[0,0.25,0,0.10,0,0,0,0],[0,0,0,0,0.25,0,0.10,0]]`.

对每条 `r+29k` 链设 residual `r_(r,k)`（每 coordinate 3D），

`r_(r,k+1)=λ r_(r,k−2)+sqrt(1−λ²) ε_(r,k+1)`, `λ∈{0,0.5}`.

令各初始 macro-index block `k=−2,−1,0` 相互独立、每个 residue coordinate 边际 `N(0,I_3)`；在每个固定 k 的 29 residue 堆叠向量，其跨 residue 协方差为 `K⊗I_3`。之后每步创新跨 residue covariance 同为 `K⊗I_3`，不同 k 创新块独立并与初值独立。输出 `x_t=m_t+r_t`，观测仍为 `Y_t=μ_src+Lx_t`，驱动路径仍按本卡共用契约完整提供给拟合器，但真状态均值只由所写有限谐波给定。

在每个单独 residue chain 的平稳 macro-index 分布下，`r_t,r_(t−h),r_(t−2h)` 为相邻三个 macro-index；由于递推只接 lag 3，它们相互独立 `N(0,I_3)`。因此在已知 `S_t=(x_t,x_(t−h))` 和 `D` 条件下，`r_(t+h)` 的旧项 `r_(t−2h)` 独立，故两个 λ 臂的一步真律相同：`p_h(x_(t+h)|S_t,D)=N(m_(t+h),I_3)`。两个臂的每个时间点 residual 边际也是 `N(0,I_3)`，所以 phase-indexed `S_t` 静态边际相同。此处“相同”仅针对 one-h 预测的条件集 `(S_t,D)`；**不**表示给定完整原始时间历史时两臂相同。完整历史可揭示被省略 lag。

在有序直接 target `(x_(t+2h),x_(t+h))` 上，真律为

`p_2h(λ)=N(([m_2+λ(x_(t−h)−m_(t−h)),m_1]), diag((1−λ²)I_3,I_3))`,

其中 `m_1=m_(t+h)`、`m_2=m_(t+2h)`，`diag` 的块顺序是 `(x2,x1)`。composition oracle 只按相同 `p_h` 递推，故其均值为 `(m_2,m_1)`、协方差为 `I_6`。在真实 stationary `S_t` 上

令 `ρ=x_(t−h)−m_(t−h)`，并对从 direct truth 抽到的目标 `y=(x2,x1)` 定义点态随机分数差 `ℓ(y;S_t,D)=NLL_comp(y|S_t,D)−NLL_direct(y|S_t,D)`。固定 `S_t,D` 时

`E_p[ℓ | S_t,D]=KL(p_2h(·|S_t,D)||p_comp(·|S_t,D))=½[λ²(||ρ||²−3)−3 log(1−λ²)]`.

因此 `ℓ` 是单次观测的随机 log-score 差；条件 KL 才是给定状态后的期望，不能把状态依赖项省略。再对 stationary `S_t` 平均（`ρ~N(0,I_3)`），才得到

`E_S E_p[ℓ | S_t,D]=−(3/2)log(1−λ²)`.

`λ=0` 时 oracle 两密度相同、点态 gap 为零；`λ=.5` 的 state-averaged expected gap 为 `0.43152310867767135` nats。其 state-averaged mean/covariance KL 分量分别为 `0.375` 与 `0.05652310867767135`；不是每个 origin、cycle、replicate 或目标固定的分数差。oracle `p_h` 的输入与温度不由 outer test 调整；标量 `T` 只能改方差，不能恢复缺失的 `λ(x_(t−h)−m_(t−h))` 条件均值项。
### 解析增广状态恢复检查

这只是 oracle 数学一致性检查，不新增实验臂、轨迹、训练、拟合或 9D 学习器。将真状态增广为 `Z_t=(x_t,x_(t−h),r_(t−2h))∈R^9`。给定 `Z_t` 和 `D_first`，第一步为 `x_(t+h)∼N(m_(t+h)+λr_(t−2h),(1−λ²)I_3)`；移至 `t+h` 时 memory 坐标确定性更新为 `r_(t−h)=x_(t−h)−m_(t−h)`。给定更新后的 `Z_(t+h)` 和 `D_later=D(t+29)`，第二步为 `x_(t+2h)∼N(m_(t+2h)+λr_(t−h),(1−λ²)I_3)`。

将这两个 augmented oracle h kernels 组成后，只比较随机六维 `(x2,x1)` joint density：在固定 `Z_t` 下，它必须等于直接按同一 `Z_t` 写出的随机六维真律。最终 augmented state 的剩余 lag 块 `r_t=x_t−m_t` 在固定初态下是确定性 Dirac copy，不进入 9D Lebesgue 密度。再对初态中 `r_(t−2h)|S_t∼N(0,I_3)` 边缘化，必须精确恢复前述 reduced-state `p_2h` 的均值和协方差。该检查把负对照中的不组合定位为丢掉指定旧 lag；不声称给定完整历史时两臂的一步 law 相同。

### 条件信息、observer 与相关 bracket 的解释

即使使用 `K_rr′=0.95^|r−r′|`，判别 oracle 仍只条件于本 residue 的 `S_t,D`；`Y_t=Lx_t` 是逐帧 noiseless 映射，无时间混合。拟合程序不得偷读其它 residue 的过去、额外 lag、filter state 或原始历史，也不得给模型加回遗漏状态。跨 residue 同步相关只用于 finite-N 相关性 bracket，维持每 residue 的 macro-index stationarity 和一/两步边际律，不是 native one-frame stationary 模型，也不宣称等效真实 calcium correlation。历史解释只限此明示条件集；完整 full past 能揭示 `r_(t−2h)`，所以不声称真实 full-history 条件独立。

### 设计、比较与输出

每个 `record×fold template×K bracket×λ arm` 固定 `R=100` 个完整 6000-frame replicate。Arm IDs 分别为 Card 1 的 `closed_K_I` / `closed_K_AR095`，以及 Card 2 的 `lambda_0_K_I` / `lambda_0_K_AR095` / `lambda_0p5_K_I` / `lambda_0p5_K_AR095`。`λ=0` 与 `.5` 使用 arm-specific 独立 DGM 噪声流，不做跨臂生成噪声配对；这样每个 seed namespace 都明确包含 arm，跨臂推断仍基于预先定义的不变 NLL 差和 excess oracle score。不同 forecast law 的 ES/ED draws 也用独立模型流，不用 common random numbers。每 arm 的 PCA 都在本臂 synthetic fit-prefix 重新拟合；这可能产生有限样本 chart 差异，按上一节的 Jacobian 与 ES/ED 规则处理。

| 预测层 | `λ=0` | `λ=.5` | 预先允许的判读 |
|---|---|---|---|
| Oracle one-h law / `S_t` 边际 | 相同 | 与 `λ=0` 相同 | 结构核查；不比较给定完整历史的 conditional law |
| Oracle `ΔNLL_comp_minus_direct` | `0` | state-averaged expected `0.43152310867767135` nats | 解析值是条件对照/实现门，不是单次分数或生物效应阈值 |
| Finite selected `ΔNLL`、oracle excess | 实际估计、选择与有限支持分布 | 相同 pipeline 下对旧 lag 的预定 sensitivity | 分开看效应方向、replicate spread、失败和 MCSE；不要求样本值等于 oracle 数值 |
| ES / ED | 每臂本 chart 内报告 | 每臂本 chart 内报告 | 非 affine invariant，不作跨 λ 绝对数比较或 pooling；只描述各臂内模型分歧/评分 |

对每个 `template×fold×K bracket`，预先固定唯一跨臂标量汇总：每个 replicate 先按测试周期等权汇总 `ΔNLL_comp_minus_direct`，再计算

`g=mean_R(ΔNLL_{λ=.5})−mean_R(ΔNLL_{λ=0})`

和独立臂 Monte Carlo 标准误

`MCSE(g)=sqrt(s²_.5/R+s²_0/R)`, `R=100`,

其中 `s²_λ` 是该臂完整数据集 replicate-level cycle-equal `ΔNLL` 的样本方差。两臂 DGM 流独立，不可使用配对 MCSE；须报告两臂完整 replicate 分布，不能静默删除失败复制。任一完整预定 contrast 不成立即标 `not_estimable`；局部可用子集仅作 descriptive。`R=100` 单臂频率的最坏 `0.05` MCSE 不适用于跨臂频率差或 `g`。`g` 是描述性敏感度量，不设统一赢家阈值、不保证拟合值为 `0.43152310867767135`，也不是纯生物状态效应（`λ` 同时改变高阶时间依赖）。绝对 NLL 不跨 chart 合并；ES/ED 仅作臂内诊断，不额外把 draw/真值逆映射后重算 latent ES/ED。

| 竞争解释 | 预先预测 | 失败/indeterminate | 结论边界 |
|---|---|---|---|
| one-h 局部 closure (`λ=0`) | oracle composing p_h 与 direct p2 一致；有限选择可能仍出现 gap | finite gap 可因 K1 shrink、temperature grid、PCA/拟合噪声或选择产生 | 与指定 null 相容不证明真实记录 closure |
| one-h law相同但旧 lag 对2h仍重要 (`λ=.5`) | oracle p_h 不变，direct p2 含初始较早 lag 均值项，oracle gap有解析正值 | 若 fitted pipeline 未在有限 replicate 里清楚分开，报告敏感度不足/有限估计遮蔽，不改模型、不调T、不补lag | 检出仅说明在所声明设置的诊断能力；未检出不证明真实记忆不存在 |
| chart / MC / 模型 misspecification | 适配候选模型的 finite paired scores 可以偏离 oracle | chart rank、numerical、MCSE 或 support guard失败按状态保留 | 不把辅助流程差异写成历史效应；不以 ES/ED 跨臂绝对数重判 |

### 释放顺序与停止规则

只有 B1-CAL-1 独立解析 oracle gate、稳定性和 observer 可逆性检查通过后，且获得另行的明确 execution release，才可以开始 B1-CAL-2。该依赖只为先验证校准器能识别已知 closure，不以 Card 1 finite score 符号决定是否执行 Card 2。每张卡固定跑完预声明的 100 replicate，不重跑到 favorable；失败 replicate 保留状态和分母。没有全局指标门槛、无科学验收 pass/fail，也不把一张卡的合成结果当作真实数据解码或状态 closure 证据。