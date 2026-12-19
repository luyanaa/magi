# MAGI NRC-to-Production Bridge v1 设计与预注册协议

状态：新协议设计，只新增 Bridge 文件；不改写任何旧 FAIL、旧协议、旧设计、旧结果或旧报告。
本文件冻结后不得修改；执行参数以 `results/magi_hg/nrc_bridge_v1_protocol.json` 为准。

## 0. 范围、只读边界与 HOLD

- 分支：`exp/magi-v2-sync-objective`；本协议只在 `experiments/magi_hg_round/`、`scripts/`、`results/magi_hg/`、`docs/` 新增 Bridge 文件。
- NRC v1 冻结边界：以下三项 SHA-256 必须保持不变，并在冻结脚本、各模块与 validation 中复核：
  - `results/magi_hg/nrc_v1_protocol.json`：`dfc42c73c5d08998927f65391340aa887031cf7c8c8a6081b12ac85df9180ce8`
  - `docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md`：`026aa8fd5e0fbbea16b639bed9600680b2b12f13a8eb1c866f8c60155e702760`
  - `scripts/magi_hg_nrc_v1_freeze_protocol.py`：`d5caa04a05491e48fb51507e2564a4d485b6abe87cf5dca23fafe2e1f622ee49`
- 旧冻结文件：`nrc_v1_common.EXPECTED_FROZEN` 的 27 项与 `OLD_READONLY` 的 20 项保持原 SHA，由 `nrc_bridge_common.frozen_checks()` 逐项复核；任何不匹配即停止。
- 新增只读输入（SHA 固定在协议内）：ZM_2241 P0-I/P0-O cells、6 只小鼠 P0-B cells 与 score/validation、6 只小鼠 P0-D v2 cells 与 score/validation、P0-B/P0-D v2 旧协议（只读引用）、`p0klmnop_protocol.json`、`sim_d2` P0-I/P0-O cells、UCLA034 E3_frozen P0-N cell、`/tmp/magi_p0_counts_cache.npz`。以上只读，Bridge 不修改、不覆盖。
- 真实 6 只小鼠联合漂移拟合继续 HOLD：所有新 JSON 顶层固定 `real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`。
- 严格区分“同一 6 只小鼠、不同端点/维度”与“独立队列复制”；本轮一切真实数据诊断均为同一批 6 只小鼠的不同端点/条件分布诊断，不是新独立队列验证。
- 禁止：修改旧阈值、旧 FAIL、旧归档、旧协议/设计/冻结脚本/结果/报告；调用旧 `p0d_quadrature_tail_audit.py` 的 `_Quadvals`、`_quad_tail_scalar`、`_sb_tail`、`C.quadrature_tail_batch`；把旧 `K.mixture_predictive_stable`、`K.stationary_moments_stable`、`K.poisson_tail_upper`、`K.nb_tail_upper` 当作 Bridge 参考；把 Fisher 修正或 Fisher Hessian 标记为 Exact；静默添加 Hessian jitter。
- B1–B4 是 Reference-to-Production Transfer Audit；不授权真实面板联合拟合，也不启动 Phase 3A/3B/3C 或 d=2 Reference Inference。

## 1. B1：ZM_2241 I0/I2 梯度复核（固定参数，不重拟合）

- 固定对象：动物 `ZM_2241`，模型 `E1`（softplus/Poisson），`k=4,n=12,T=440,dt=0.25`，arms `I0,I2`。
- 固定参数：只读 P0-I cell `arms[arm]["params"]`；固定模式初值只读 P0-O cell `positions[arm]["strict_mode"]["z"]`（I0/I2 均有 `z` 与 `z_sha256`）。不重新拟合参数、不改变参数、不使用 P0-O `old_mode` 代替 strict z。
- 观测：`/tmp/magi_p0_counts_cache.npz` 的 `ZM_2241_Yfit`，shape `(440,12) int64`，float64 raw-bytes SHA-256 固定为 `08aca694423773e3aaa5aa28fe04a97e15aacea83b05eb572a76aec42d204843`。
- 旧目标与梯度：调用旧 `p0i_laplace_direct.direct_obj_grad(Y, params, "E1", 0.25, z_init=strict_z, need_grad=True)` 取得 Fisher-Laplace 目标 `F_old` 与全矩阵梯度 `grads[A,Q,V0,mu0,C,b]`；同时记录其 E-step 模式与 strict z 的差。旧目标是 Fisher-Laplace 修正，不是 Exact-Laplace。
- 新参考梯度：调用 `nrc_v1_laplace_ref.ad_fixed_and_implicit(theta,z_strict,Y_t,"E1",4,12,0.25)`，其中 `theta=N.pack_params(params,"E1")`；分别记录 `g_fixed`、`g_impl`、`g_total`，并独立用块三对角 exact Hessian 计算 `g_impl_block=-0.5*(d logdet H_exact/dz)^T * H_exact^{-1} * ∂²_{θz}ℓ` 及与 AD 隐式项差。Exact 与 Fisher 目标/对数行列式分开记录，禁止混称。
- 参数坐标与打包：统一使用 `N.pack_params` 顺序 `A` 行主序、`Q` 下三角行主序、`V0` 下三角行主序、`mu0`、`C` 行主序、`b`。`direct_obj_grad.grads` 是完整对称矩阵梯度；映射到 packed 坐标时，`Q/V0` 对角乘 1、非对角乘 2；反向 packed→完整对称矩阵时，对角取原值、非对角取 1/2。
- 方向与有限差分：固定 `eps=1e-5`，`seed_prefix="nrc_bridge_v1_b1_dir_v1"`。对每个 arm，生成 7 个方向：6 个 block 方向（`A,Q,V0,mu0,C,b`）与 1 个 full 方向；每个方向在对应 packed 坐标中用 `default_rng(N.seed_for(prefix, arm, label))` 生成标准正态向量并归一化为 L2 单位向量；block 方向其余坐标为 0。映射为参数增量（对称 Q/V0）。在 `p±eps*d` 处检查 Q/V0 对称正定（无 floor/jitter/clip 静默修复），若不可行则显式记录 `feasible=false`，该方向不参与误差判定，不得改变方向或 eps。对可行点，用无 jitter exact/Fisher 块 Newton（从 strict z 启动）重解模式，分别计算 `F_fisher` 与 `F_exact`，用中心差分 `(F(+eps)-F(-eps))/(2eps)` 得到 `Fisher_FD` 与 `Exact_FD`。
- 梯度误差：逐方向比较 `old_grad·d` 对 `Fisher_FD`、`AD_total·d` 对 `Exact_FD`，记录值、绝对误差、相对误差（分母 `max(|FD|,1e-12)`）；按 `A/Q/V0/C/b/mu0` 归因；同时记录每个 block 的旧/AD 梯度范数、`g_fixed`/`g_impl` 比值，以及 full 方向误差。明确记录 old `direct_obj_grad` 与 P0-O reported 值的差异，并说明旧 E-step Newton 以步长 `max|delta|<tol` 停止而非梯度范数停止、且最后半步不拒绝，故旧 FD/报告存在旧模式数值噪声；旧 P0-O 报告值与 FAIL 原样保留。
- 边界/floor 审计：只读记录 P0-O cell 中 `A/Q/V0` 特征值/谱范数、C 范数、b 边界、fixedz/profile 扰动后 V0 最小特征值与 floor 触发计数；I0 的 V0 低特征值与边界触发单独标记，不得被解释为无约束真值。
- B1 门控：`B1-PROTO`（协议/SHA/数据/固定参数和 strict z 校验）、`B1-AD`（AD 隐式项与独立块 exact-Hessian 计算差 ≤1e-8，全部有限）、`B1-DIR`（所有 block/full 方向可行且 old 对 Fisher FD、AD 对 Exact FD 的误差记录完整）、`B1-OLD`（旧 P0-O 报告值只读比对与旧模式噪声披露完整）。

## 2. B2：P0-D 困难积分点独立复核

- 固定对象：6 只小鼠 `UCLA034,ZFM-02373,ZM_2241,ZM_2240,CSH_ZAD_029,KS094`；只读 P0-B cell 参数（`A,Q_calc,C_pool,b_pool,mu0,V0,decoder_W_plugin,decoder_a_plugin`）与 counts cache；重建流程独立于旧积分函数，仅复用只读 `p2c.filter_history_masked` 与 `p2o.fit_probe_decoders`：`hist_full=Yfull.float64`，`filter_history_masked(hist_full[:,POOL], filter_params, "poisson", 0.25, [], return_series=True, n_steps=668)`；decoder 在 `ms[:440], hist_full[:440]` 上重拟合并与归档 decoder 比较（容差 1e-6）；`_forecast_from_filter` 使用 `P_pred=0.5*(P_prev+P_prev.T)`，每步 `m_pred=A@m_pred; P_pred=A@P_pred@A.T+Q; P_pred=0.5*(P_pred+P_pred.T)`，`eta=a+W@m_pred`，`v=einsum("ij,jk,ik->i",W,P_pred,W)`；预测原点 `ORIGINS=480+4i`（48 个），horizon 8，`v_eval=max(v_raw,0)`。S2：`lm=LOG_DT+eta`，`v=v_eval`；S3：先按旧训练窗口 `S3_TRAIN_ORIGINS=200+4i`（60 个，`S3_TRAIN_HORIZON=4`）与冻结网格 `S3_S_GRID` 选每 probe 的 `s`，再用 `lm=LOG_DT+eta-0.5*(s-1)*v_eval`，`v=s*v_eval`。重建结果必须与归档 P0-B `s_selected_by_probe`、P0-D v2 `nll_archive` 在冻结容差内对照（旧值只读，不修改）。
- 困难点选择规则（确定性，冻结）：在 Bridge 独立重建的 `(O=48,H=8,m=12)` S2/S3 评估网格上，用独立稳定 GH（`scipy.special.roots_hermitenorm`，标准正态权重除以 `sqrt(2*pi)`，保留 `logw=-inf` 仅内部使用）计算 order 512 与 1024 的 log-PMF 与 5 个上尾阈值 `TAIL_THRESHOLDS=(10,20,50,100,200)`。
  - 每个 arm 的 `log-PMF` 困难点：`argmax` `|lp_1024-lp_512|`；tie-break 取最小展平索引 `((oi*8+hi)*12+ui)`。
  - 每个 arm 的 tail 困难点：对每个网格点取 5 个阈值中 `|tail_1024-tail_512|` 的最大值，再取全网格最大；tie-break 取最小展平索引，再取最小阈值索引。
  - 记录选中坐标、`(log_mean,v,y)`、归档 P0-D v2 `gh` terminal refine diff 与坐标；若独立重算选择与归档坐标不一致，结果显式记录差异并保留真实重算值。
- 方法：对每个 arm 选出的 log-PMF 点和 tail 点分别计算：
  - `mpmath` 独立参考（`mpmath==1.3.0`，`mp.dps=50`）：标准正态积分 `∫ exp(y*eta - exp(eta) - lgamma(y+1)) φ(z) dz`；上尾 `P(Y>=k)=∫ gammainc(k,0,lambda(z),regularized=True) φ(z) dz`（**必须使用 `gammainc(k,0,lam,regularized=True)`，禁止 `gammainc(k,lam,inf)`**）；`mp.quad` 分段点 `[-15,-10,-6,-3,-1,0,1,3,6,10,15]`，先以 float 网格定位最大幂次后积分并加回，避免下溢；记录 `dps=50` 与结果。
  - Bridge GH orders `16,32,64,128,256,512,1024`：`roots_hermitenorm` 节点/权重；log-PMF 用 `logsumexp`，上尾逐节点 `scipy.special` 的 Poisson survival `logsf(k-1,lam)`，无有限节点返回哨兵并记录（不写 `-inf` 到 JSON）；比较误差。
  - 全局 adaptive quadrature：固定 integrand 为 `logf(z)`（标准正态密度已含在 log-PMF 中），先扫描/网格求最大幂次，固定分段点 `[-40,-30,-20,-15,-10,-6,-3,-1,0,1,3,6,10,15,20,30,40]`，`scipy.integrate.quad(epsabs=1e-13,epsrel=1e-12,limit=200)`；上尾同样在固定分段点积分 `tail(z)` 并用 hmax 缩放。
  - mode-centered adaptive quadrature：在 `[-40,40]` 扫描 6001 点后用 bounded `minimize_scalar(xatol=1e-12)` 精确定位 log integrand 模式，在 `mode±15` 分两段做同样 `quad`（与全局法独立定位）。
  - 每个方法报告 `logpmf_abs_err`、`logpmf_rel_err`（分母 `max(|ref|,1e-12)`）；tail 对 5 阈值分别报告 `abs_err`、`rel_err`（分母 `max(|ref|,1e-12)`），并报告 `tail_max_abs_err`、`tail_max_rel_err`。GH 误差按 order 单独列出，不跨 order 混合。
- 矩检查：对每个动物/arm 的 S2/S3 网格，比较解析矩 `mean=exp(clip(lm+0.5*v,-745,700))`，`var=mean+mean*mean*max(expm1(v),0)`（P0-D v2 口径，`lm=LOG_DT+...`）与独立 GH moments（orders `256,512,1024`，节点/权重同上）的 `mean_abs_err,mean_scaled_err,mean_rel_err,var_abs_err,var_scaled_err,var_rel_err`；scaled 分母 `max(1,|ref|)`，rel 分母 `max(|ref|,1e-12)`；阈值沿用 P0-D v2 `MOMENT_TOL=1e-5`。记录旧 P0-D v2 失败 gates 与 ZM_2241 旧 FAIL，不修改。
- 单位/单调性：tail 值有限且在 `[0,1]`，同一坐标阈值为非增；GH/quad/mpmath 结果有限。B2 门控：`B2-PROTO`、`B2-DATA`（重建/decoder/s3 复现）、`B2-REF`（global/mode quad 对 mpmath 在 `logpmf abs<=1e-8, tail rel<=1e-7, tail abs<=1e-8` 内）、`B2-GH`（order 1024 对 mpmath 是否满足 `logpmf abs<=1e-5, tail abs<=1e-5`，如实报告 false）、`B2-MOMENT`（矩 scaled <=1e-5）、`B2-UNIT`、`B2-FINITE`。所有新比较均只读旧值，旧 FAIL 原样保留。

## 3. B3：Exact/Fisher 目标消融（2×2，固定预算）

- 固定对象：`ZM_2241`，模型 `E1`，`k=4,n=12,T=440,dt=0.25`，arms `I0,I2`。旧 `sim_d2`（E0）为只读 reference-only 诊断，不进入 B3 消融真值；本协议 B3 只运行 E1。NRC v1 的 E1/E3 解析项作为 reference，不修改、不重贴标签。
- 轴定义：配置名两位字母，**第一位是 mode solver，第二位是 Laplace objective correction**：`F-F`=Fisher mode solver + Fisher logdet correction；`F-E`=Fisher mode solver + Exact logdet correction；`E-F`=Exact mode solver + Fisher logdet correction；`E-E`=Exact mode solver + Exact logdet correction。禁止把 Fisher 标记为 Exact。
- 目标与梯度：`F(θ)=logjoint(zhat,θ)-0.5*logdet(H_corr(zhat,θ))+0.5*T*k*log(2π)`，`H_corr` 由第二位字母决定；`zhat` 由第一位字母的 mode solver 求 `∂logjoint/∂z=0`。Exact objective/logdet 必须使用 exact block Hessian；Fisher objective/logdet 必须使用 Fisher 权重块，但隐式/模式梯度仍为精确 logjoint 梯度。Exact 模式的 implicit 梯度独立用 exact Hessian `block_solve` 与 `ad_fixed_and_implicit` 在初值处交叉核验（最大绝对差 ≤1e-6 记录；若超限失败不隐藏）。
- 模式求解器（无 jitter）：
  - `E` mode：块三对角 exact Hessian Newton，`block_solve` 解方向；Armijo 回溯以 logjoint 不下降/充分条件接受步长，最多 30 次折半；停止 `max|g_z|<=1e-12`（或达到 `max_iter=80`）；Hessian 非正定/Cholesky 失败即记录 `indefinite=true`，不添加 jitter。
  - `F` mode：块三对角 Fisher 权重 Hessian 作为预条件方向，梯度用精确 logjoint 梯度；线搜索使用梯度范数下降条件 `gn2 < gnorm*(1-1e-4*st)`，最多 30 次折半；停止 `max|g_z|<=1e-9`（或达到 `max_iter=200`）；Cholesky 失败记录 `indefinite=true`，不添加 jitter、不静默 exact polish。报告实际 `gz_inf`、`converged`、`iterations`、Hessian 类型和 SPD 状态；F mode 不宣称达到 1e-12 驻点。
- 参数化与优化：`RawParam` 使用 `c0=norm(archived C)`（I0=142.41093369799606，I2=2.0）、`cap=0.999`、`floor=1e-6`、`raw_bounds=(-40,40)`、`diag_bounds=(-20,10)`；记录 encode 的 `gauge_t,encoded_norm_C,A_sigma,A_representable,bounds_clipped,all_in_bounds`。归档 P0-I/P0-O 使用 `c0=2.0,cap=0.995`，本协议显式改变并记录，不误称相同坐标。
- 训练预算：每个 arm × 4 配置从同一初始化 `x0=encode(params)` 与同一固定模式初值 `z_init=strict_z` 出发，使用 `scipy.optimize.minimize(method="L-BFGS-B", jac=True, maxiter=5, maxfun=20, maxls=10, ftol=0.0, gtol=0.0, maxcor=10)` 最小化 `target=-F`；梯度经 packed→完整对称（非对角 1/2）→`RawParam.chain_grad` 得到；每个目标评估都从固定 `z_init=strict_z` 重新求解模式，不使用跨评估热启动缓存。记录 `nit,nfev,njev,status,message,success,x_best` 与目标/梯度。
- 非正定/不可行处理：若任一 eval 的模式 exact/Fisher Hessian、目标 correction Hessian 或隐式 exact Hessian 非正定，拒绝该点，返回显式惩罚 `target=1e12+sum((x-x0)^2)` 与零梯度，并在 `rejected_evals` 中列出 eval 索引、阶段（`mode_solver`/`mode_hessian_grad`/`corr_indefinite`/`corr_indefinite_grad`）、原因、`x`、参数特征值摘要；不添加 jitter、不裁剪参数重新解释。所有 Exact Hessian 非正定配置在结果中单独列出。
- 报告：每个 arm × 4 配置记录在 `x0` 与 `x_best` 的 `F,logjoint,logdet,mode_gz_inf,mode_converged,mode_iters,obj_norm_g,grad_norm,raw_bounds,encode_info`；记录 `F(x_best)-F(x0)`、优化步数、非正定拒绝次数与配置、AD vs 块隐式梯度检查。B3 门控：`B3-PROTO`、`B3-2x2`（4 配置齐全）、`B3-SOLVER`（模式残差/收敛/无 jitter 记录完整）、`B3-NPD`（非正定配置单独列出）、`B3-FINITE`、`B3-AD`（初值 implicit 交叉核验）。B3 不声称任何配置优于另一个，除非结果数值支持。

## 4. B4：真实条件概率校准审计

- 固定数据：6 只小鼠 counts cache `/tmp/magi_p0_counts_cache.npz` 中 `{animal}_Yfull` shape `(720,40) int64`，逐 animal raw float64 bytes SHA 固定；只读 P0-B cell 参数与 decoder 作为重建输入；旧 P0-B/P0-D v2 分数只读对照，不修改其判定。
- 固定预测设置：`DT=0.25`，`PROBES=[12,30,26,4,35,22,0,10,11,19,6,8]`，`POOL` 为协议固定 28 个 pool 索引，`FIT_BINS=440`，`ORIGINS=480+4i`（48 个），`HORIZON=8`；用与 B2 相同独立 forecast 重建 `eta_eval,v_raw_eval`，`v_eval=max(v_raw,0)`；S2：`lm=LOG_DT+eta`，`v=v_eval`；S3：按训练窗口 `S3_TRAIN_ORIGINS=200+4i`（60 个，horizon 4）和冻结 `S3_S_GRID` 选 `s_per_probe`，`lm=LOG_DT+eta-0.5*(s-1)v_eval`，`v=s*v_eval`。本协议 arms 固定为 `S2,S3`，不重拟合参数。
- 独立指标（禁止调用旧 P0-B `_joint_metrics_for_arm`/`_arm_metrics_by_probe_horizon` 等指标函数；filter/decoder 重建只读复用允许）：
  1. **Marginal NLL**：对每个 `(origin,h,probe)`，用独立 GH order 512（`roots_hermitenorm` 标准正态）计算 log-PMF（logsumexp，`y` 固定观测），`nll=-log(max(pmf,1e-300))`；报告 overall/h4/h8/按 probe 平均，并与旧 P0-B `nll_mean_over_origins` 对照（容差 5e-3 仅作重建 sanity，不覆盖旧值）。
  2. **Randomized PIT**：固定新 seed 规则 `_b4_seed(label,*parts)=int(sha256("magi_hg.nrc_bridge.v1.b4|"+"|".join(parts)).hexdigest()[:12],16)%(2**31)`；`u` 独立按 `(animal,origin,h+1,probe)` 生成；在 `k=0..199` 精确 GH PMF 与 overflow bin `200`（>=200）上计算 `F(y-1)` 与 `p(y)`，`PIT=F(y-1)+u*p(y)`；对每个 `(h,probe)` 统计 mean、var、KS（对均匀分布），并做 20 等宽箱经验频率与名义概率差；同时记录 PIT 均匀性不能替代 joint/temporal 检查。
  3. **条件残差矩**：用解析条件矩 `mu=exp(clip(lm+0.5*v,-745,700))`，`var=mu+mu*mu*max(expm1(v),0)`，标准化残差 `r=(y-mu)/sqrt(var)`；报告 overall 与按 probe 的 mean/var/skew（`E[r^3]`）/`E[r^4]`，并按预测均值 `mu` 的五分位箱报告每箱 residual mean/var/count；报告 `empirical_mean` vs `mean_mu`、`empirical_var` vs `mean_var + var(mu,ddof=1)`（pooled law of total variance）与 Fano；所有方差/分箱只在非退化分母上计算。
  4. **跨神经元联合协方差**：固定联合窗口 `JOINT_H=4`（对齐旧 P0-B）与 `JOINT_H=8`（对齐本协议 horizon），对每个 origin 计算 `emp_vectors_H=sum_{h=0}^{H-1} Y[origin+h,PROBES]`；用独立联合预测模拟（每 origin `S_JOINT_DRAWS=2048`，`rng=default_rng(_b4_seed("joint",animal,arm,H))`）：后验状态 `m0=ms[origin-1]`，`P0=0.5*(Ps[origin-1]+Ps[origin-1]^T)`，`L0=safe_cholesky(P0)`，`LQ=safe_cholesky(Q_calc)`；`delta0~N(0,P0)`，逐步 `delta_t=delta_{t-1}@A.T+eps@LQ.T`；S2 `eta_eff=eta_pred_t+delta_t@W.T`；S3 `eta_eff=eta_pred_t-0.5*(s-1)*v_eval_t + sqrt(s)*(delta_t@W.T)`（`s=0` 时退化为 Poisson/相应均值）；`lam=DT*exp(clip(eta_eff,-30,30))`，`Y_draw~Poisson(lam)`；记录 clip 触发次数。预测协方差为各 origin 的 `np.cov(cum,rowvar=False,ddof=0)` 平均；报告 `cov_rel_frob`, `corr_rel_frob`, `trace_ratio`, `offdiag_abs_mean_pred/emp`, 以及 `coexceed` 阈值 `(10,20,50)` 的平均预测/经验/绝对差；能量分数（前 256 draws）作为补充。旧 P0-B joint 仅作只读对照。
  5. **多步时间依赖（显式）**：对每个 probe，计算同一 origin 内 horizon 对 `(h1,h2)` 的计数协方差：预测 temporal covariance 由上述联合预测 draws 的平均得到，经验 temporal covariance 由跨 origin 的观测计数轨迹样本协方差得到；报告 `temporal_cov_rel_frob`、`temporal_corr_rel_frob`、各 lag `1..7` 的平均绝对 lag 相关误差；另计算标准化残差 `r` 的 lag-1 自相关（对每个 probe 的 `(origin,h)` 序列跨 origin 计算），报告经验值、预测 draws 平均自相关值与绝对差。该指标独立于 PIT 均匀性。
- B4 门控/结构：所有 JSON 顶层固定 `scored=false,promotion="none",real_panel_joint_fit_authorized=false,real_panel_joint_fit_executed=false`；结果报告每个 animal×arm 的上述五类指标与旧 P0-B 对照，不把 PIT 均匀性当作联合/时间依赖通过。B4 门控：`B4-PROTO`（SHA/数据/重建）、`B4-MARGINAL`（NLL 有限且与旧档案重建 sanity）、`B4-PIT`（PIT 记录完整）、`B4-RESID`（残差矩记录完整）、`B4-JOINT`（h4/h8 协方差与共超记录完整）、`B4-TEMPORAL`（时间协方差/残差 lag 记录完整）、`B4-FINITE`。诊断数值不被覆盖或改写。

## 5. 产物、CLI、校验与提交

新增文件（全部新文件，禁止改旧文件）：
- `docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_DESIGN.zh-CN.md`（本文件，冻结 SHA 写入协议）。
- `results/magi_hg/nrc_bridge_v1_protocol.json`（冻结协议；顶层含合规字段）。
- `scripts/magi_hg_nrc_bridge_v1_freeze_protocol.py`：校验旧冻结/只读 SHA、NRC v1 三项 SHA、新增只读输入 SHA、counts cache SHA，生成 Bridge 协议；冻结后不改。
- `experiments/magi_hg_round/nrc_bridge_common.py`：只新增 Bridge 公共工具（SHA/JSON/合规/有限性/打包梯度/块 Hessian 无 jitter 求解/E0 不启用声明/独立 GH/mpmath 工具）。
- `experiments/magi_hg_round/nrc_bridge_b1.py`、`nrc_bridge_b2.py`、`nrc_bridge_b3.py`、`nrc_bridge_b4.py`：分别实现 B1–B4，CLI 支持 `run`、`validate`（可选 `--quick` 仅用于 smoke；正式结果不带 quick）。
- 结果与 validation JSON：`results/magi_hg/nrc_bridge_b1_score.json` / `nrc_bridge_b1_validation.json`、`..._b2_score.json` / `..._b2_validation.json`、`..._b3_score.json` / `..._b3_validation.json`、`..._b4_score.json` / `..._b4_validation.json`。
- 中文结果报告：`docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_RESULTS.zh-CN.md`，包含 B1–B4 证据与 PASS/FAIL、旧 FAIL 未改声明、同一 6 鼠 caveat、真实面板联合拟合 HOLD、SHA 检查与新文件 SHA。
- 每个 score/validation JSON 顶层必须包含 `scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`all_finite`、`protocol_sha256`、`design_sha256`、`frozen_checks` 摘要；validation 独立读回 score 与源 artifact，重算 SHA/顶字段/有限性/门控检查并写 `all_checks_pass`（仅结构/复算；科学门可 false）。
- 原子写 JSON（临时文件+replace），禁止 NaN/Inf；不得提交 `.npz`、`*.tmp`、`__pycache__`。解释器统一：
  `PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments.magi_hg_round.<module> <cmd>`。
- 提交：仅用 eval `commit` 提交新增 Bridge 文件，随后 `git -c http.version=HTTP/1.1 push origin HEAD:exp/magi-v2-sync-objective`；核验远端 HEAD 与工作区干净。
