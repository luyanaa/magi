# MAGI-HG 随机尾部与协方差审计 v1 设计与预注册协议

状态：新协议设计；只新增审计文件，不改写 Bridge v1、NRC v1、任何旧 P0 协议/设计/结果/报告/FAIL/阈值/归档。
本文件冻结后不得修改；执行参数以 `results/magi_hg/stca_v1_protocol.json` 为准。

## 0. 范围、只读边界与 HOLD

- 分支：`exp/magi-v2-sync-objective`；只新增 `docs/`、`scripts/`、`experiments/magi_hg_round/`、`results/magi_hg/` 下的 Stochastic Tail & Covariance Audit（STCA v1）文件。
- 冻结边界：Bridge v1 全部 17 个文件保持不变，协议由 `nrc_bridge_common.bridge_protocol_context()` 与本地显式 SHA 逐项复核；NRC v1 三项冻结 SHA、Bridge 只读旧文件 SHA 原样保留；任何不匹配即停止。
- 只读输入：`/tmp/magi_p0_counts_cache.npz` 经 `nrc_bridge_common.load_counts` 读取；6 只小鼠 P0-B cells、旧 P0-B/P0-D/P0-E/P0-L/P0-O/P0-K score/validation/protocol、Bridge B1–B4 score/validation 均只读。不得调用旧 `p0d_quadrature_tail_audit.py` 的 `_Quadvals`、`_quad_tail_scalar`、`_sb_tail`、`C.quadrature_tail_batch`；不得用 `K.mixture_predictive_stable`、`K.stationary_moments_stable`、`K.poisson_tail_upper`、`K.nb_tail_upper` 作为独立 Bridge 参考；不得调用旧 B4 metric 函数（`p0b_distribution_ablation._joint_metrics_for_arm`、`_arm_metrics_by_probe_horizon` 等）；不得导入 `p0b_distribution_ablation` 或 `p1._corr_from_cov` 作为新指标实现。只读复用 Bridge 的 filter/decoder 重建与 B3 源加载/单点评估接口允许。
- HOLD 不变：真实 6 只小鼠联合漂移拟合继续 HOLD；所有新 JSON 顶层固定 `real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`。严格区分“同一 6 只小鼠不同端点/维度”与独立队列复制。
- 禁止静默 Hessian jitter、floor/clip 重解释、Fisher/Exact 混贴标签。所有新诊断保留原型符号与原始数值，旧 FAIL 状态只读保留。

## 1. P0-T：尾部归因（Tail Attribution）

- 对象：优先 `CSH_ZAD_029`、`KS094`；其余 4 只作为对照。使用 Bridge 独立重建（`build_animal_arm_data`，不重拟合）得到 `eta_eval,v_eval,obs_future,s_vec,rec`；arms `S2,S3`，网格 `(48 origins × 8 horizons × 12 probes)`。
- 对每格记录 `eta_v`、`v`、`lm`、`mu`、`var`、`excess_var=mu^2*expm1(v)`：
  - S2：`lm=log(DT)+eta`，`v=v_eval`；S3：`lm=log(DT)+eta-0.5*(s-1)*v_eval`，`v=s*v_eval`。
  - `mu=exp(clip(lm+0.5*v,-745,700))`，`var=mu+mu^2*max(expm1(v),0)`（若 `v=0` 用 Poisson 极限 `var=mu`）。
- 集中度：对每动物/arm 计算 `excess_var` 与总 `var` 的全局 top 1%、5%、10% cell 占比；按 probe、origin、horizon 汇总的 top 1/5/10占比与最大单点贡献；记录对应 index/value。
- 来源分解：在预测递推 `P_h=A^h P0 (A^T)^h + sum_{j=0}^{h-1} A^j Q (A^T)^j`（`P0=Ps[origin-1]`）上，对每格精确计算 `v_P0=W_i (A^h P0 (A^h)^T) W_i^T`、`v_Q=W_i P_pred W_i^T - v_P0`，以及 S3 缩放后的 `s*v_P0,s*v_Q`；报告全局和尾部 top-share 中的 `P0` 与 `Q` 份额。解码器 `W` 报告每 probe `||W_i||^2`、`v / ||W_i||^2`、最大特征方向贡献与对齐 `cos^2`；`C` 通过零化滤波器 `C_pool`（保持原 decoder `W,a`）的反事实重滤波量化 `delta_v_C`、`delta_mu_C` 与 `excess_var` 变化。校准来源以 S2 vs S3 成对差表示。
- 矩一致性：每个动物/arm 用独立联合模拟（S=2048，与 §3 共用）得到模拟均值/方差、clip 计数和解析均值/方差；报告相对误差、最大值、MC 标准误与 clip 前后差；比较解析尾概率与模拟/经验尾频率及共超概率（阈值 10/20/50/100/200）。
- 门控：`STCA-TAIL`（网格完整、有限、集中度与三来源分解及 C 反事实记录完整）。

## 2. P0-C：协方差指标 v2（Covariance Metric v2）

- 记号：origin `o`，观测向量 `Y_o=sum_{h<H} Y_{o,h}`，经验协方差 `S_emp=Cov_o(Y_o)`（ddof=0）；条件模拟协方差 `S_cond=(1/O) sum_o Cov_sim(Y_o|o)`（ddof=0）；解析预测均值向量 `mu_o=sum_{h<H} mu_{o,h}`；预测均值跨 origin 协方差 `C_mu=Cov_o(mu_o)`（ddof=0）。
- **Pooled joint covariance v2**：`S_pooled = S_cond + C_mu`；**Conditional joint covariance v2**：`S_cond`；**预测残差外积协方差**：`S_resid_pred=(1/O)sum_o E_sim[(Y_o-mu_o)(Y_o-mu_o)^T]`；**经验残差协方差**：`S_resid_emp=Cov_o(Y_o-mu_o)`。所有定义独立于旧 B4 指标函数；对 H=4 与 H=8 报告 `cov_rel_frob`、`corr_rel_frob`、`trace_ratio`、`trace`、`eig` 谱及与旧 B4 只读值并列对照。不得将 `C_mu` 解释为可减少条件超方差；它显式分离跨 origin 预测均值变异。
- **Pooled temporal covariance v2**：对每 probe，`T_emp=Cov_o(Y_o[:,0:H])`；`T_pooled = T_cond + Cov_o(mu_o[:,0:H])`，其中 `T_cond=(1/O)sum_o Cov_sim_h(Y_o|o)`（按 origin 内 draws 中心化后 `X^T X/S` 的平均）。**Conditional temporal covariance**：`T_cond`；同时用完整模拟残差轨迹 `r=(Y-mu)/sqrt(var)` 计算条件残差时间协方差/相邻 lag 相关与经验残差轨迹对照。明确核对 Bridge B4 `r_sum_s` 源码：只存在一次累加；新审计不实现针对不存在重复累加的修正，使用其实际累加量的独立重算对照。
- 旧 B4 temporal/joint/residual 指标与分数仅只读嵌入 `old_b4_reference`，不得覆盖或重算后冒充旧值。
- 门控：`STCA-COV`（pooled/conditional joint & temporal、残差外积、谱与旧对照完整且有限）。

## 3. P0-P：概率律一致性（Probability Law Consistency）

- 对所有 6 只动物 × S2/S3 使用 §3 联合模拟与解析量：记录每动物/arm/H 的 `eta_eff` 越界 ±30 次数、clip 比例、按 probe clip 分布、解析越界概率 `P(|eta_eff|>30)`（用正态 CDF 基于 `(lm_s,vv)` 计算）；核对 Bridge B4 正式模拟记录 `clip_count=0` 并逐项复核。
- 解析 Poisson-lognormal 律：`E[Y]=exp(lm+0.5v)`、`Var(Y)=mu+mu^2 expm1(v)`（`v=0` 为 Poisson）；模拟律为 `lam=DT*exp(clip(eta_eff,-30,30))`，`Y~Poisson(lam)`。在 clip=0 时两律严格同分布；报告模拟均值/方差对解析值的相对误差、标准化差、最大偏差及 MC 标准误，量化 Jensen/离散化偏差。若存在非零 clip，分别报告“未裁剪解析矩”与“裁剪后模拟矩”的差，禁止混同。
- 校准律均值保持：验证 S3 `lm_s - lm_2 = -0.5*(s-1)v` 使 `exp(lm_s+0.5 s v)=exp(lm_2+0.5v)` 的最大绝对/相对差。
- 门控：`STCA-PROB`（clip 审计、解析-模拟矩差、均值保持与 B4 复核完整；有限；不要求所有误差为零但必须如实量化）。

## 4. P0-Q：自适应积分后端（Adaptive Quadrature Backend）

- 快速路径：GH order 64/128/256（`roots_hermitenorm`，标准正态权重除以 `sqrt(2*pi)`）分别计算 log-PMF 与上尾 `P(Y>=k)`（`scipy.special.gammainc(k,lam)`）。
- 显式接受准则：仅当 `v <= 4.0`、`k <= 50`、`abs(lp256-lp128) <= 1e-7` 且 `abs(tail256-tail128) <= max(1e-8,1e-5*abs(tail256))` 时接受 GH256；其余进入自适应 fallback。相邻 GH 差仅为启发式收敛证书，不宣称为严格误差界。
- 自适应 fallback：在标准正态 z 上对 `log f(z)` 做分段 `scipy.integrate.quad`（`epsabs=1e-12,epsrel=1e-10,limit=200`）；先以网格/bounded 标量优化定位 log 被积函数模式并用 hmax 缩放，积分区间覆盖 `[-40,40]` 分段点并显式处理 `eta` 越界 `[-745,700]`；PMF 与上尾分别调用独立 fallback。记录接受/拒绝原因、模式 z、积分误差估计、分段积分结果。
- 复核对象：B2 全部归档困难点（6 动物 × S2/S3 的 log-PMF/tail 坐标，从 Bridge B2 score 只读读取）与独立压力测试网格：`lm∈{-8,-4,-2,0,2}`、`v∈{0.25,1,4,9,16,25}`、`k∈{10,50,100,200}`、`y` 取对应 k 或代表性计数；与 `mpmath`（dps=50，Bridge 独立 mp 参考 helper）比较；同时列出 GH1024 与自适应误差。F-E 候选（Fisher 模式 + Exact correction）在 P1 优化器中单独报告，不与 E-E/F-F/E-F 混同。
- 门控：`STCA-QUAD`（全部 B2 困难点与压力点自适应结果对 mpmath 满足 PMF abs ≤1e-6、tail abs ≤1e-6 或 tail rel ≤1e-5，且回退审计记录完整）。

## 5. P0-M：Monte Carlo 收敛审计（MC Convergence Audit）

- 独立实现旧 P0-B S2 MC 语义：`MC_DRAWS=256`，`MC_SEED_BASE=90601`，`MC_SEED_STRIDE=7919`，`ETA_CLIP=40.0`，每 origin 逐步按边际高斯递推生成 `lam` 并采样/计算混合 PMF；禁止调用旧 P0-B metric 函数。对 6 动物比较新 GH512 精确 NLL、旧 P0-B 归档 S2 NLL、Bridge B4 只读 S2 NLL 与独立 MC256 NLL；报告 `bridge_minus_old`、`mc_minus_exact`、按 origin/horizon 的 Jensen 差。
- Jensen 偏差：`-log(mean_S p(y|lam))` 为凸函数；在固定 draws 下期望 NLL 高于精确 `-log E[p]`。对代表性子集（CSH/KS 全部 cell 或抽样固定 cell 集）运行 S∈{256,512,1024,2048,4096} 的 MC，并以精确/自适应值为基准报告偏差随 S 的衰减、偏差符号与标准误；记录 `1/S` 缩放拟合。
- 门控：`STCA-MC`（旧 NLL/差异复现、Jensen 偏差与 S 收敛审计完整有限）。

## 6. P0-A：同均值尾部消融（Same-mean Tail Ablation T0–T5）

目标均值统一为基线 S2 解析均值 `mu=exp(logDT+eta+0.5v)`；T5 使用训练窗口冻结 S3 尺度 `s_vec`。所有模型按 cell 同均值匹配（T3/T4 通过 GH 积分求截距，不复制 log-link 截距），T2/T4 尽量同时匹配 S2 方差；无法匹配时显式记录 clamp。

- `T0`：Poisson(`mu`)，独立 probe。
- `T1`：Poisson-lognormal（S2：`lm=logDT+eta`，`v=v`，共享 latent `proj`）。
- `T2`：均值/方差匹配 NB：`mu`，`r=1/expm1(v)`（`v=0` 为 Poisson 极限），独立 probe。
- `T3`：Softplus-Poisson：共享 latent `proj`，`lam=DT*softplus(a3+proj)`，`a3` 由 `E[DT*softplus(a3+sqrt(v)Z)]=mu` 的 GH 二分求解。
- `T4`：Softplus-NB：同 §T3 求 `a4` 匹配均值；`r4` 匹配 T1 总方差 `mu+mu^2 expm1(v)`；若目标额外方差小于 Softplus-Poisson 方差则 `r=∞` 并记录 clamp；`r4` 记录于 `[0.05,1e6]` 内并在越界时显式标记。
- `T5`：训练校准投影方差：`v5=s*v`，`lm5=logDT+eta-0.5*(s-1)*v`，共享 `proj` 乘以 `sqrt(s)`，Poisson；`s=0` 时退化为 Poisson(`mu`)。
- 指标（全部模型/动物）：(a) 边际 NLL 与尾概率（阈值 10/20/50/100/200）并对照经验尾频率；(b) 条件残差矩（mean/var/skew/E[r^4]、pooled Fano）；(c) 联合 Energy Score、Variogram Score（p=0.5，全 probe 对等权）、共超概率、pooled covariance 谱与 Frobenius 误差；(d) 自由生成轨迹（`FREE_DRAWS=16`，`FREE_STEPS=280`；stationary `Pinf=solve_discrete_lyapunov(A,Q_calc)`，使用重建 `plugin_W,plugin_a`；与 `hist_full[440:, PROBES]` 比较 mean/Fano/lag1/cov/corr/PSD/eig/matrix-log 指标）。不按单一 NLL 选择模型。
- 门控：`STCA-ABLATION`（T0–T5 全部完成、均值/方差匹配误差与 clamp 记录、全部指标有限）。

## 7. P1-O：生产优化器（Production Optimizer）

- 修复 Bridge B3 非正定/失败评估惩罚梯度不一致：保留 `target=1e12+sum((x-x0)^2)`，但返回一致梯度 `2*(x-x0)`（替代原零梯度），并在结果中显式记录 `penalty_gradient_consistent=true`、原 B3 惩罚梯度缺陷与每配置 rejected 计数。其余目标/梯度、无 jitter、Fisher/Exact 分离与 RawParam 设置与 Bridge B3 相同；记录 `c0=norm(C),cap=0.999` 与旧 `c0=2.0,cap=0.995` 坐标差异，不把收益归因于单一算法变化。
- 最小化 `target=-F`，L-BFGS-B `maxiter=20,maxfun=80,maxls=20,ftol=0,gtol=0,maxcor=10`；arm `I0,I2`；配置至少 `F-E` 与 `E-E`（并保留 B3 四配置只读对照）。报告每配置 `nit,nfev,njev,status,message,success,delta_F_best_minus_x0,rejections,mode_converged_fraction,F_final`，比较 F-E 与 E-E 收敛；F-E 单独作为候选记录，不与 E-E/F-F/E-F 混合。
- 门控：`STCA-OPT`（修复后惩罚梯度一致性检查、F-E/E-E 结果、收敛与旧 B3 对照完整有限）。

## 8. P1-N：NB Oracle Recovery（独立合成恢复）

- 合成面板 `k_sim_a,k_sim_b`：`k=2,n=8,T_train=T_eval=240,dt=0.25`，模型 E3 Softplus-NB；真值 `r=[0.8,1.2,2.0,3.5,6,10,18,30]`，`A=rho*R(theta)`，`rho=0.62`，`theta=0.35/1.05`，`Q=diag(0.22,0.14)`，`Pinf=solve_discrete_lyapunov(A,Q)`，`C` 行归一化后乘 `[0.65,0.85,1.05,1.25,0.75,0.95,1.15,0.55]`，目标均值 `[2,3,4.5,6,8,10,5,12]`，`b=log(expm1(target_mean/DT))`；train/eval 独立 seed；NB gamma-Poisson 模拟。只读参考旧 P0-K 设计，不复用旧拟合函数。
- 独立拟合：Laplace-EM（E-step 块三对角/dense Newton 无 jitter 求后验模式与协方差；M-step A/Q 由后验二阶矩更新，C/b/r 用 torch autograd + GH 期望完全数据 NB 对数似然优化；`r∈[0.05,200]`）。报告拟合 NLL 收敛、`r` 的 Pearson/Spearman、相对误差、排序一致数与 eval NLL 对照。门控：`STCA-NB`（合成数据 SHA/真值、EM 收敛、Oracle 恢复指标与 eval NLL 完整有限；恢复阈值单独如实判定）。

## 9. 产物、CLI、校验与提交

新增文件：
- `docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md`（本文件）
- `results/magi_hg/stca_v1_protocol.json`
- `scripts/magi_hg_stca_v1_freeze_protocol.py`
- `experiments/magi_hg_round/stca_v1_common.py`、`stca_v1_audit.py`
- `results/magi_hg/stca_v1_score.json`、`results/magi_hg/stca_v1_validation.json`
- 可选中文结果报告 `docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_RESULTS.zh-CN.md`（结果完成后由脚本/人工新增，不改旧报告）。

CLI：`run`、`validate`（可选 `--quick` 仅 smoke，正式结果不带 quick）。所有 JSON 顶字段固定合规四项、`all_finite`、`protocol_sha256`、`design_sha256`、`frozen_checks`；原子写且禁止 NaN/Inf；旧文件绝不修改。validation 独立读回协议/score/源文件，重算 SHA/有限性/门控完整性/旧状态保留并写 `all_checks_pass`。提交仅用 eval `commit` 提交新增文件，随后推送 `exp/magi-v2-sync-objective` 并核验远端 HEAD 与干净工作区。
