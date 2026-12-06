# H_shape：共同 persistence 均值下的 centered-error shape

_状态：FROZEN_DESIGN_NOT_RUN（仅科学设计冻结；未读取新真实 cohort 响应值、未做真实 cohort 拟合/预测/评分，也未授权这些操作。Main 单独授权的 shared `Ppolicy(Q)` synthetic checks 允许进行，但不构成真实 cohort 结果。两卡已在任何新 held-target score 前共同冻结。执行门严格串行：先 H_mean implementation/numeric、H_mean 全量结果和独立结果审计，再允许 H_shape implementation/numeric 与全量 run；H_shape 结果还须单独审计后再结论。）_

## 问题、观测与共同均值

**问题：**所有对比是否共享同一个预先固定的 source-fitted persistence 条件均值，并共同控制仅用 `0..j` prefix 构造的二阶/volatility context；在此之上，额外 current deviation `d` 是否改善 held physical animal 的 centered prediction-error proper log score？

新评分仍使用旧 Toyoshima YC2.60 processed ratio 的 ordered `[RIMR,RMED]`、旧 10 秒窗均值/target 几何与 source-only `G`。`B=[g_2,sin(phi_target),cos(phi_target),elapsed_cycle]`，`d=Z_j-g_j` 含当前状态。`Vprefix` 是每个被预测 record/origin 自己已观察的 `Z_0,…,Z_j` 样本协方差（`ddof=1`、`n=j+1>=6`），只留 `[S11,S12,S22]` 三项；该 prefix input 对训练/held-validation target 均可用，但不使用其 `Y` 或 future target/suffix；不加 lag/embedding/search。

对每个 outer held animal `h`，两种 shape 密度都使用旧 registered round 中该 held animal 对应的**原 full-P conditional mixture mean** `m_P`。不使用 H_mean 的残差校正、lambda、held-score、预测或 outcome 选择 H_shape 均值/模型。`m_P=g+rho*d+E_P[e|B]` 是旧 selected P 的解析混合均值，不是 `g+rho*d`。必须依 old result/cache identity 精确复用；不匹配则 unsupported、无 fallback。

固定支持 17 animals / 19 `animal×AN` units / 19 eligible same-record joint-panel records / 1,176 target rows；AN0 11、AN1 8；physical animal 从所有 source records/两个 AN 排除，单模型仍 same-AN only。20 个 input slots 中 record 24 缺 RIMR，预定 unsupported；record 23 保留且为 AN0/R1/T54。Primary 行权重严格 `1/(17 U_a R_u T_r)`；任何 required pair 缺失令 full registered contrast unavailable，不可删/重归一。新数据输入前校验每个完整 `.npy` 文件（header+body）SHA。仅解释为同一已暴露队列中的 processed-observable 分数；未知 upstream whole-trace detrend/normalize/filter/fill 支持、nominal phase 非真实 delivery。不得提出 causal/online/intrinsic neural/Markov/physical-noise/population/fresh-confirmation 结论；无 p/CI/bootstrap/permutation/equivalence/效果阈值/global PASS/动物或分层效果 veto。

## 两个唯一对照：均值相同，shape 上下文相同

- **Prefix-control `X0`：**`[B, Vprefix]`，8 维。
- **Current-deviation `X1`：**`[B, Vprefix, d]`，10 维；除追加两个当前 `d` 坐标外完全同构。

在 raw feature pool 内分别按 source OOF feature weighted population mean/SD 标准化；精确零 SD 设 1 并保留维度。训练 residual rows 使用 `w_i=1/(D_s R_a T_r)`（donor animal→该动物记录→窗口等权、总和归一 1）。两 arm 使用**同一 source OOF centered-error rows**，共享每通道相同的输出尺度：

`e = Y - m_P`, `s_e,k = sqrt(sum_i w_i e_i,k^2)`，若精确 0 则 `s_e,k=1`; `e_z=e/s_e`。

输出不减去任何非零误差均值；尺度不依赖 arm。raw-coordinate 密度必须满足 `log q_raw(e|x)=log q_std(e/s_e|x_z)-sum_k log(s_e,k)`；`Y` 到 centered error 的平移 Jacobian 为 1。

## 硬约束的零均值 K=2 shape family

每个分量在联合 `(X,e)` 参数化为：

- `mu_k=[mu_X,k, 0_2]`，error component mean **固定为严格零**；
- `Sigma_XE,k=0`，无 X-error cross-covariance；
- `Sigma_XX,k` 是 full SPD input covariance；`Sigma_EE,k` 是 full 2×2 SPD output covariance；
- 权重 `pi_k`；给定 X 的 gate 为 `omega_k(x) ∝ pi_k N(x;mu_X,k,Sigma_XX,k)`。

因此 `q(e|x)=Σ_k omega_k(x) N_2(e;0,Sigma_EE,k)`，每个 `x` 的误差条件均值严格 0，两个 arm 的最终 `Y` 均值都严格等于同一个 `m_P`。此族关于零误差中心对称，不能表达残差偏斜；`X` 只能经 gate 改变两张固定分量协方差的凸组合，不能表达任意连续 covariance function。`d` 不能通过组件均值变化悄悄改变预测均值。残差总体若有非零均值，也**不**允许将其先减掉再以 arm-specific offset 加回。
用约束 weighted EM 拟合 source standardized `(X,e)` product-mixture likelihood；responsibility 含 `pi*N(X)*N(e;0,Sigma_EE)`。`mu_X` 按 component weighted mean 更新；`Sigma_XX` 用关于 `mu_X` 的加权中心协方差；`Sigma_EE` 用**关于强制零**的加权二阶矩 `Σ w r e eᵀ / mass`，不减 source residual mean。两 covariance 都按固定 eta 向 identity shrink `(1-eta)S+eta I`；将 `pi_1` clip 到 `[0.05,0.95]` 并令 `pi_2=1-pi_1`。8 个 weighted k-means++ `PCG64` starts 使用 seed `0..7`，仅在标准化 X 上初始化（output mean 一直为零）；nearest-feature exact tie 到 component 0；empty cluster / all-zero distances 使 start invalid。每个候选最多 500 次 complete eta-regularized fixed-point update，参数最大绝对差 `<=1e-8` 收敛；finite SPD capped iterates 仍有效。此固定 shrinkage policy 不是 ordinary monotone ML-EM，也不声称 global likelihood maximum。按 source-weighted constrained joint log likelihood 取最高有效 start，精确平局取小 seed。所有 8 start 无 finite SPD 才是 `gmm_no_valid_start`；无 K/协方差/点预测/jitter fallback。

每 arm 的 `eta∈{0.05,0.10,0.25,0.50,1.00}` 由 source-only physical-animal LOAO 的 centered raw `NLL_2=-0.5 log q_raw(e|X)` 选择，验证动物等权、exact tie 取较大 eta；候选任一预定 validation cell failure 即 `+∞`，不能漏掉。Control/variant 可选自己的 eta，但两者共同 residual rows、共同 `m_P`、同一个 `s_e` 和完全相同预先固定 eta grid/tie/failure policy。

## 必需的 P nested source isolation

令 outer held `h` 的 source `S=AN_group\\{h}`。每个训练动物 `a∈S` 的 source OOF error 只能是

`e_a = Y_a - m_P^{S\\{a}}(a)`，

其中 `Ppolicy(S\\{a})` 的 rho/eta 必须在 `S\\{a}` 内部重新 LOAO 选择；拟合其 `G` moments/hypers 时 a 完全不在 donor pool。之后可将 donor-only fitted `G` 应用于 a 自己已观察 prefix `Z_a,0..j` 来算其预测特征 `g,d,B`；`Vprefix` 则直接从同一个 a 的 `Z_0..j` 算出。a 的 own-prefix input 可用于构造预测行，但 a 不得进入为自身 `e_a` 选择/拟合 baseline、G、hyperparameters 或 shared nuisance parameters；不能拿 outer `S` 的 OOF residuals / `mu_P` 当内层 stack，也不能用外层 S 选的 rho/eta 给每个 a 做 own residual。
内层验证动物 `v∈S` 时，必须从零重建整个算法于 `Q=S\\{v}`：验证中心 `m_P^Q(v)` 来自 `Ppolicy(Q)`；Q 内每个训练动物 `a` 的中心来自 `Ppolicy(Q\\{a})`，该策略自己的 rho/eta 又只在 `Q\\{a}` 内选。拟合 G moments/hypers 的 donor pool 同样排除 a；随后把对应 donor-only G 应用于 a 自己已观察 prefix 算 `g,d,B`，`Vprefix` 用 a 自己的 `Z_0..j` 直接计算。Q 的 scaler/output RMS/shape fit 仅用 Q 的 OOF training rows。验证 v 可将 source-fitted `Ppolicy(Q)`/`G^Q` 应用于 v 自己已经观察的 prefix，并直接从该 prefix 算 `Vprefix`；这是允许的预测输入，不得读取 `Y_v`/target/future suffix 或将其带入任何 fitted parameter/scaler/hyperselection。不可复用 outer-S OOF residuals/mean/hypers。留出动物 OOF residual 与旧 full-P held mean 的 donor数差异是有限样本 transport limitation，不是 true conditional noise。

## Primary proper score 和解释

`NLL_2(q,e|X)=-0.5*log q_raw(e|X)`，raw 两通道 centered error 单位、log-domain/logsumexp 计算。唯一 primary contrast：

`Δ_shape_d_vs_prefix = weighted_mean_17[NLL_2(X1,e)-NLL_2(X0,e)]`

使用全 1,176 rows 的固定 primary weights；负值仅说明本套 d-enabled K=2 zero-mean covariance-mixture shape policy 在这套 prefix context、共同 original full-P mean 下对 held-target centered errors 具有较低描述性 log loss。不得混成 H_mean 证据、不得说找到了 physical noise 或 variance mechanism。非负表示该有限 policy 未显示改善；unavailable 要列完整 status，不可 renormalize/缩支持。

## 选择理由与未选 shape 族

选 K=2、X-gated full covariance mixture：两个组件都强制 error mean=0，仍可通过 `X` 后验 gate 改变对称二阶 covariance shape，并保留完整两个通道协方差；模型不能表达 skewness，条件 covariance 只能是两张固定分量协方差的 gate 加权凸组合，不把组件解释成 biological modes。Eta 用固定旧 grid 的 source LOAO，而不是凭 held-target/H_mean outcome 选；代价是更深 source nesting。单 Gaussian、输出非零组件均值、X-E cross-covariance、任意连续 covariance regression、其他 K、lag/embedding 都不属于本卡。

## donor 数、jobs 与 cache

AN0/AN1 group 为 11/8，outer donors 10/7。Source-CV 中最深 P candidate fit 排除完整 roster `{h,v,a,w}`：AN0 7 donors、AN1 4 donors；该模型内 cross-fit G 留 6/3 donors，均高于旧 G 至少 2 donor。总计有 704 个唯一 P pools：83 pair-held old pools、221 triple-held pools（H_mean 后可复用）、400 quad-held pools（仅 H_shape gate 后新增）。对应 17,600 P grid cells，其中 2,075 个旧缓存、5,525 triple-held 由 H_mean 新建、10,000 quad-held 留待 H_shape；新建累计 15,525 cells / 124,200 starts，H_shape 新增 10,000 P cells / 最多 80,000 starts。H_shape 内层有 166 个 directed validation contexts（AN0 110、AN1 56），但交换 h/v 后 Q=A\\{h,v} 相同，只有 83 个 unique inner Q fit pools；每个 Q × 2 arms × 5 eta 拟合一次，共 830 unique shape fits / 6,640 starts。对应 1,660 directed validation scoring cells 仍按 166 contexts 分开评分。再加 19 outer units ×2=38 shape fits /304 starts；总计 868 unique shape fits /6,944 starts。此处仅去重完全相同的 Q fits；反向 validation 仍分别评分，estimand 不变。
只读复用旧 83 pair-held pool 的 25 P grid 和 19 selected old full-P models，必须重算旧 `_fit_job` exact key，核对有序实际 `source_records`/input/code/model/hyperparameters。旧 `FitCache.__init__/load` 只读，不调用旧 `store`；pure P fit key 保持旧 immutable code/input/model/hyperparameter identity。新 Ppolicy selector/组合算法 hash 另存 selection/receipt artifact identity，不得塞进 pure-fit key。serialized payload 顶层 `model` 已被覆盖，family 从重算 job key 判定，不能由路径猜。H_mean 只生成 triple pools；H_shape audit gate 后再生成 quad pools。运行 receipt 只记录实际 argv/env/UTC/exit/wall time，不作耗时或工作量估计。资源约束：默认单进程/native threads=1；host 6 CPU/8 GiB total、available RAM unknown、disk free 19.2 GB，detector stdout 无 fingerprint；不声称可用 RAM。

## 必须先通过的数值证明

在任何 H_shape real fit / held-target score 前：

1. **均值不变：**多组 B/V/d 行上 control 与 variant 的条件 error mean 精确 0，最终 Y means 与 common `m_P` 一致，数值误差 `<=1e-12`；固定组件 error means 不能被 scaler/反变换引入偏移。
2. **Pure-variance oracle：**构造可解析 K=2 零均值 mixture，两个 SPD full error covariance 尺度不同、component gates 随 d 改变。数值展示 d 能改变条件 covariance/`q` 与 log score而均值不变；核对 raw mixture 积分为 1（解析归一化与确定性数值积分误差 `<=1e-8`），另以 seeded synthetic fit 检查约束训练代码返回有限 SPD params 与严格零 mean。该 oracle 是实现验证，不是生物证据或结果阈值。
3. **future isolation：**固定 `Z_0..Z_j`、任意改写 `Z_(j+1:)`，`g,d,Vprefix,B,X0,X1` 与固定参数预测必须逐位不变；只有 `Y` 变化时 error/logscore 可变。
4. **raw density/numerics：**验证 raw Jacobian、unit translation、稳定 log-tail 不 exponentiate whole density。
5. **source isolation：**以 synthetic donor keys 证明每个 inner validation v 不在 `Ppolicy(Q)` / `Ppolicy(Q\\{a})` 任何 fit、G、hyper-selection、OOF residual/scaler/shape fit；没有 outer-S residual reuse。

以上属于 Gate 3（H_mean 实际结果及其独立审计完成后、H_shape full run 前）。Gate 4 是 H_shape 实际 1,176-row 分数/mean/weights/eta/cache lineage/status 的独立复算；之后才能各自下结论。H_mean 和 H_shape 的结果分开报告。

## 实现接口与 cache 身份

获准实现阶段用 `python -B`、`sys.dont_write_bytecode=True` 与 fully-qualified package import 调用旧 `runner.load_dataset()`（只返回 verified dataset，不写 receipt）。每个缺失 P source pool 调旧 `runner._fit_pool(dataset, anesthesia, pool_animals, backend, cells=P_ONLY_25_CELLS, kind="inner", cache=new_root_cache)`，保留原 G cross-fit/weighting；P raw-NLL LOAO 选择复用旧 `_validation_scores`/`_select_candidate` exact semantics。Shape eta 按 centered-error conditional NLL2 独立选择，并对每个 `Q=S\\\\{v}` 从源 Ppolicy 开始重建 stack。旧 `FitCache.__init__/load` 只读、不调用旧 store；纯 P fit key 精确重算旧 `_fit_job` key并保持旧 fit-code/input/model/hyperparameter identity；新 Ppolicy selector/组合代码 hash 另记 selection/receipt artifact identity，不加进 pure-fit key。family 从重算 key 识别，不看被覆盖的 serialized 顶层 `model` 或 filename。新缺失 fit 写 new root；每条 receipt绑定有序实际 `source_records`、输入/full-file SHA、旧 pure-fit key/code、分离的新 selector artifact/code identity 与超参数。
