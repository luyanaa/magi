# MAGI-HG P0-H/I/J 设计：平稳均值/方差校准、Laplace 目标直接优化、失配分解

## 0. 状态与边界

- 本设计文档为下一轮 **P0-H / P0-I / P0-J** 的冻结依据，先于任何真实面板拟合/校准结果写定。
- 所有新 JSON 顶层必须含 `"scored": false`、`"promotion": "none"`。
- 真实 6 鼠 P1 联合漂移拟合保持 HOLD：`real_panel_joint_fit_authorized=false`，`real_panel_joint_fit_executed=false`。
- 既有冻结文件只读，SHA-256 不得变化：
  - `docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md` = `71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc`
  - `docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md` = `ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6`
  - `results/magi_hg/p0defg_protocol.json` = `5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2`
  - `experiments/magi_hg_round/m6_plds.py` = `4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e`
  - `docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md` = `fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c`
  - `results/magi_hg/p0e_emission_ablation_sim.json` = `968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4`
  - 旧 P0-A/B/C、P1 cells、P0-G/D/E/F 归档 `results/magi_hg/p0*.json` 及 cells 同样只读；不得重跑或改写。
- 禁止扩大潜态维数；禁止新增旧 P0-A 随机种子；不得用 P0-A 积分解码器替代解码器；不得把 `0.20` 改成 `0.201`。
- 禁止提交 `.npz`、`*.tmp`、`__pycache__`。
- 本轮明确修复/改进上一轮审计问题（不修改旧门槛、旧归档）：
  1. **3.1 尾部方向**：旧 P0-D 归档使用 `gammaincc(k, λ)=P(Y≤k-1)`，方向错误；P0-E/P0-F 已用正确上尾 `gammainc(k, λ)=P(Y≥k)`。本轮所有新实现一律只允许 `gammainc(k, λ)` 作为上尾，并在 `check` 中与直接 Poisson 求和 `P(Y≥k)=1-Σ_{j=0}^{k-1}pmf(j)` 做一致性单元检查（阈值 10/20/50/100/200）。旧 P0-D 归档保持只读并在报告中披露。
  2. **6.1 收敛门拆分**：P0-I 不再以 `converged or line_search_exhausted` 通过，拆分为 `G-TERMINATE`（正常终止）、`G-MONO`（接受步不下降）、`G-STATIONARY`（投影梯度达到预注册阈值）、`G-REFERENCE`（与独立参考优化器一致/不劣于基线）、`G-RECOVERY`（恢复可辨识真值统计）。
  3. **6.2 λ 选择规则**：P0-F/E4 中在带惩罚目标 $J_\lambda=\ell-\lambda R$ 上最大化会结构性偏向网格最小 $\lambda=0.01$，不能据此判定投影方差正则无效。本轮不重跑 E4；任何新正则/强度选择若出现，必须使用独立训练内验证窗预测风险、生成矩误差或显式方差约束，不得最大化带惩罚目标本身。P0-H 的 H2/H4 采用显式训练窗方差约束，不引入 λ。
  4. **6.3 绝对方差校准**：P0-F `S-VAR` 仅要求 ≤ E0 巨大相对误差 +0.25，导致 E1/E3 相对误差 3617/2188 仍通过。本轮新增绝对方差指标与稳定分母检查（见 §4），并预注册门槛；不回溯修改 P0-F 门槛。

## 1. P0-H：Stationary Mean/Variance Calibration 消融

### 1.1 思想

平稳线性高斯潜态 $z_t=Az_{t-1}+\varepsilon_t$，$\varepsilon_t\sim\mathcal N(0,Q)$ 的平稳协方差满足离散 Lyapunov：

$$P_\infty=AP_\infty A^\top+Q,\qquad v_i=c_i^\top P_\infty c_i .$$

在零平稳均值下 $\eta_i=b_i+c_i^\top z$ 的平稳分布为 $\mathcal N(b_i,v_i)$，因此探针 $i$ 的模型平稳观测均值/方差可仅由参数与 GH 求积算出。原 E1/E3 拟合只在训练窗最大化 Laplacian 似然，没有显式约束平稳观测均值/方差与训练窗样本矩一致，导致自由生成均值/方差/Fano 失配。P0-H 直接检验：自由生成失配主要来自截距、平稳方差，还是动力学/高阶结构不足。

### 1.2 消融臂（冻结；参数来自 P0-E 冻结 E1/E3 拟合，不重新拟合）

- `H0`：原 E1（Softplus-Poisson），不校准。
- `H1`：E1 + 平稳均值截距校准（每探针只改 $b_i$）。
- `H2`：E1 + 平稳均值与方差联合校准（每探针改 $b_i$ 与 $C$ 第 $i$ 行尺度 $s_i$）。
- `H3`：E3（Softplus-NB，$r_i$ 冻结训练窗矩） + 平稳均值截距校准。
- `H4`：E3 + 平稳均值与方差联合校准（每探针改 $b_i$ 与 $C$ 第 $i$ 行尺度 $s_i$）。
- 另存 `E3_frozen` 供 P0-J 对比：原 E3 不校准（不纳入 H0–H4 臂，不改变 P0-H 主表）。

### 1.3 校准定义（仅使用训练窗 bins 0..439 的 12 探针 `Yfit`）

对每个拟合参数与模型（link/family 沿用 E1/E3，NB 的 $r_i$ 固定不变）：

1. 计算 $P_\infty$ 与 $v_i^0=c_i^\top P_\infty c_i$。
2. 定义 GH 边际矩（GH order = 128，与 P0-E 相同）：
   - 令 $\eta_{ik}=b_i+\sqrt{2v_i}\,u_k$，$g$ 由 Softplus/Exp link 给出，$\lambda_{ik}=\Delta g(\eta_{ik})$；
   - $\mu_i=\sum_k w_k\lambda_{ik}$；
   - Poisson: $\operatorname{Var}_{ik}=\lambda_{ik}$；NB: $\operatorname{Var}_{ik}=\lambda_{ik}+\lambda_{ik}^2/r_i$；
   - $V_i=\sum_k w_k[\operatorname{Var}_{ik}+(\lambda_{ik}-\mu_i)^2]$。
3. **均值截距校准**（H1/H3，及 H2/H4 内层）：求 $b_i^*$ 使 $\mu_i(b_i^*,v_i)=\bar y_i$，其中 $\bar y_i=\frac1{440}\sum_{t<440}Y_{t,i}$。
   - Exp link 闭式：$b_i^*=\log(\bar y_i/\Delta)-\frac12 v_i$（新公共模块实现并单元检查）。
   - Softplus：GH 求积 + `brentq` 单调求根，括号 $b\in[-60,60]$，根容差 $10^{-12}$，并在外层检查单调性及相对误差 ≤ $10^{-6}$。
4. **联合均值+方差校准**（H2/H4）：
   - 对每个探针 $i$，将 $C$ 第 $i$ 行替换为 $s_i c_i$（因此 $v_i=s_i^2 v_i^0$，其它探针行、$A,Q,V_0,\mu_0,r$ 不变）；在给定 $s_i$ 下先按步骤 3 求 $b_i^*(s_i)$ 使 $\mu_i=\bar y_i$；
   - 目标样本方差 $\bar V_i=\operatorname{Var}_{t<440}(Y_{t,i})$（`ddof=0`）；
   - 在 $\log s_i\in[\log 10^{-4},\log 10^{2}]$ 上 81 点扫描找符号变化区间，用 `brentq` 求 $V_i(b_i^*(s_i), s_i^2 v_i^0)=\bar V_i$，根容差 $10^{-10}$；
   - 若目标方差低于模型可达最小方差（扫描区间内无符号变化且最小 $|V_i-\bar V_i|$ 在 $s_i\to0$ 端）或高于最大可达方差，则标记 `feasible=false`，取使 $|V_i-\bar V_i|$ 最小的边界 $s_i$，并记录 `infeasible_reason`；不伪造匹配。
   - 可行探针要求相对方差误差 ≤ $10^{-5}$；整体可行比例门槛见 §4。
5. 校准后参数必须重新执行因果 Laplacian 滤波（与 P0-E 相同的 `Yfull_probes`、`n_steps=max(ORIGINS)=668`、`max_newton=25`、`tol=1e-8`）、条件预测（原 origins 480+4i, H=8）、PIT、尾部概率与自由生成（同 P0-E 种子与次数）；不得复用校准前滤波状态。

### 1.4 P0-H 指标与输出

- 每动物 cell 记录：数据/训练哈希、冻结 P0-E cell 路径与 SHA、H0–H4 参数与校准诊断（每探针 target mean/var、achieved mean/var、$b_i$ shift、$s_i$、feasible）、stationary behavior（含 train/eval 均值/方差）、滤波信息、预测 scopes `all/h4/h8`、by_probe、tails、pit、free generation、检查标志。
- 新绝对与稳定方差指标（同时保留旧指标以便对照）：
  - 沿用 P0-E `cond_var_abs_err`；
  - `cond_var_nmae = cond_var_abs_err / max(mean_probe(emp_var), 1.0)`；
  - `cond_var_rel_floor = mean_probe( |V_model_p - V_emp_p| / max(V_emp_p, 0.05 * mean_probe(emp_var), 0.05) )`，避免分母接近零的数值爆炸；
  - 同时报告旧 `cond_var_rel_err`。
- 自由生成均值/方差/Fano/lag1/cov/corr/PSD 指标沿用 P0-E `_free_generation_metrics`。
- 队列汇总按 arm 给中位数/均值/最坏值，并严格区分“同批动物不同端点/维度”与“独立队列复现”。

### 1.5 P0-H 预注册门

- `H-PROTO`：协议 SHA/引用/设计文档 SHA 全部匹配；`scored=false`、`promotion=none`、joint hold 保持。
- `H-DATA`：6 鼠数据检查、训练切片检查、P0-E 冻结 E1/E3 参数与预测基线加载检查通过。
- `H-REPRO`：H0 参数与 P0-E E1 参数逐元素最大差 ≤ $10^{-12}$；H0 的 predictive `all` scope 关键指标（nll、tail_mae、cond_var_abs_err、pit_mean、pit_var）与 P0-E E1 冻结 cell 差 ≤ $10^{-8}$。
- `H-CAL`：H1/H3 每探针训练均值相对误差 ≤ $10^{-6}$；H2/H4 可行探针训练方差相对误差 ≤ $10^{-5}$，且 H2/H4 可行探针比例均 ≥ 0.75；所有校准后参数有限。
- `H-CAUSAL`：校准目标由训练切片重算并与 cell 中保存的 `mean_fit/var_fit` 一致（差 ≤ $10^{-12}$）；校准过程不读取 eval 窗口；重跑滤波/预测后有限且无训练-评估混用；记录 `calibration_uses_eval=false`。
- `H-FINITE`：全部 cell 参数/预测/自由生成/检查字段有限。
- `H-VAR-ABS`（6.3 修复）：对 E1（H1/H2）和 E3（H3/H4）各自至少一个校准臂的队列中位数满足 `cond_var_nmae ≤ 0.25` 且 `free_fano_abs_err ≤ 0.50`；若两基模型任一不满足则整体 false。同时输出每臂的 `cond_var_rel_floor` 与旧 `cond_var_rel_err`。
- 结论报告不预设 H1/H2/H3/H4 必须优于 H0；按臂报告自由生成均值/Fano/滞后/协方差/PIT/尾部/预测 NLL 变化，回答失配来源。

## 2. P0-I：Direct Laplace Objective Optimization

### 2.1 目标

检验 Laplacian 目标优化本身是否存在优化误差，并将推断误差（Laplace 近似/后验矩）与优化误差（是否真正到达目标驻点/全局参考）区分开。初始在 d=1、2 仿真建立可信参考，再进入 d=4 真实面板（模型 E1 Softplus-Poisson）。

### 2.2 臂

- `I0`：原 Laplace-EM（冻结基线）。仿真 d=1,2 直接调用冻结 `m6_plds.fit_plds`（Poisson，E0 Exp-Poisson 等价）并传同一 `init_params`；真实面板 E1 上 `m6` 不支持 Softplus，使用同一无回溯原始 EM 泛化实现（`_fit_original_em_general`，alpha=1，不检查候选下降，不提前接受回退），并在结果中明确标注。终止判定按原始循环（达到相对变化即记为 converged），但负下降也记录并由 G-MONO 检查。
- `I1`：接受/回退 EM（当前安全优化器）：调用冻结 `p0defg_common.fit_general`，`alpha_max_halvings=12`；其 `converged=true` 才有资格通过 `G-TERMINATE`，`line_search_exhausted` 不再视作通过。
- `I2`：直接优化 Laplace 目标 $F(\theta)=\ell_{\rm obs}(z^*(\theta),\theta)+\ell_{\rm prior}(z^*(\theta),\theta)-\frac12\log\det H(z^*(\theta),\theta)+\mathrm{const}$，$H=-\nabla_z^2 L$，按 P0-E `laplace_estep_general` 的 Fisher/expected Hessian 权重构造；用解析/自动微分梯度（含 Hessian log-det 项对 $\theta$ 与 $z^*(θ)$ 的依赖、以及 $v=H^{-1}\nabla_z\log\det H$ 修正项）配合 `scipy.optimize.minimize(method="L-BFGS-B")`。
  - 参数化（消除尺度规范平坦方向）：$C$ 的 Frobenius 范数固定为初始参数的 $c_0=\|C_{\rm init}\|_F$，$A$ 用 Frobenius 范数的 `cap*tanh(||raw||/cap)` 映射保证谱范数 ≤ `spectral_cap=0.995`，$Q,V_0$ 用下三角 Cholesky 的非对角元 + `floor + exp(raw_diag)` 对角元（`floor=1e-6`），$\mu_0,b$ 直接无约束；`r` 在 E3 若使用则冻结不优化。L-BFGS-B 边界 `raw` 默认 `[-40,40]`，Cholesky 对角 raw `[-20,10]`。
  - 优化前必须通过梯度有限差分检查（相对误差 ≤ $10^{-4}$，eps=$10^{-5}$），并对 log-det 项单独做参数依赖检查（对 A/Q/V0/C/b 的有限差分 vs 解析/自动微分）。
  - `maxiter`：仿真 d=1,2 为 200；真实面板 d=4 为 200；`gtol=1e-5`、`ftol=1e-14`、`maxls=30`；若单次评估超过预算则记录终止原因，不以超时冒充收敛。
- `I3`：低维高精度参考推断（仅 d=1,2 仿真）：
  - 参考优化器：同一直接目标/梯度从 4 个确定性起点（公共矩初始化、真值参数、两个新种子抖动初始化）运行 `L-BFGS-B(maxiter=500, gtol=1e-7, ftol=1e-15)`，取最高 $F$ 作为 `F_ref`；
  - 参考边际似然：d=1 用细网格 HMM 前向滤波（状态范围覆盖先验 ±8 SD；网格点数在检查中比较 301/401/501 收敛）；d=2 用 bootstrap 粒子滤波（N=20000，3 个固定种子，系统重采样，记录 ESS 与重复间标准差）。比较 `laplace_loglik(θ_ref)` 与参考 `log Z_ref`，给出 Laplace 推断误差；优化误差为 `F_ref - F_arm`。

### 2.3 单元/仿真设置

- 仿真 d=1,2：T=240, n=8；真值生成调用冻结 `p0g_optimizer_audit._make_truth(d, "p0i_sim_v1")`（新的 seed label，生成内种子前缀仍为冻结 `p0g_sim_v1` 的 `seed_for` 规则，不新增 P0-A 种子）；模型 E0 Exp-Poisson。公共初始化 `init_general(Y,k,"E0",DT,LMAX,rng)`，seed=`C.seed_for("p0i_sim_init_v1",d)`。
- 真实面板 d=4：模型 E1 Softplus-Poisson，6 鼠，训练切片 bins 0..439、12 探针，k=4；公共初始化 seed=`C.seed_for("p0i_real_init_v1",animal,"E1")`；同一初始参数供 I0/I1/I2 使用。
- 配置：`max_iterations=35, rel_tol=1e-8, spectral_cap=0.995, ridge=1e-6, m_inner=25, m_tol=1e-8, alpha_max_halvings=12`（与 P0-E `REAL_FIT_CFG` 一致，除仿真 I0 使用同一 `max_iterations=35`）；`max_newton=500, newton_tol=1e-9`。
- 真实面板不运行 I3（高维参考推断不在范围）；P0-I 真实面板报告 I0/I1/I2 的 F、梯度、终止原因、迭代数、每步单调性、参数有限性。

### 2.4 P0-I 门（按每个 cell 与 arm 报告；核心协议门全局）

- `I-PROTO`：协议/设计/引用 SHA 匹配，边界标志正确。
- `I-DATA`：仿真真值/真实数据切片检查通过；训练只使用 bins 0..439；`scored=false`/`promotion=none`。
- `I-GRAD-FD`：直接目标梯度与有限差分检查通过（含 log-det 项），相对误差 ≤ `grad_fd_tol=1e-4`（eps=1e-5）。
- `I-FINITE`：全部参数、目标、梯度、历史有限。
- 每 arm 五门（I0/I1/I2；I3 亦报告）：
  - `G-TERMINATE`：正常终止。I0：`converged=true` 且并非仅因 `line_search_exhausted`/负数收敛；I1：`converged=true` 且最后一步为接受的单调步；I2：`res.success=true`；I3：参考优化器 `res.success=true`。达到 maxiter 未收敛一律 false。
  - `G-MONO`：所有接受步目标变化 ≥ `-1e-8`，且最终目标 ≥ 初始目标 - `1e-8`；I0 记录负下降并判 false；I1/I2 用接受步序列；I3 同 I2。
  - `G-STATIONARY`：最终参数在无约束 raw 坐标下的投影梯度无穷范数 ≤ `1e-4`（边界处按投影规则为零）；L-BFGS 的最终 `jac` 与重算梯度均需记录；EM 臂用同一直接梯度评估。
  - `G-REFERENCE`：d=1,2 仿真：`F_ref - F_arm ≤ 1e-3`（I3 参考优化器定义）；真实面板：`F(I2) ≥ max(F(I0), F(I1)) - 1e-6` 记为参考比较（并对 I0/I1 报告与 I2 差），真实面板 I0/I1 的 `G-REFERENCE` 不要求优于 I2，仅报告。
  - `G-RECOVERY`：仅 d=1,2 仿真有真值；要求 `max_probe |m_fit - m_true| / max(m_true,1e-12) ≤ 0.25`（平稳均值相对误差均值也记录）、`mean_probe |V_fit - V_true| / max(V_true,1e-12) ≤ 0.50`、`||C P∞ C^T - C_true P∞_true C_true^T||_F / ||...||_F ≤ 0.50`、`||C A P∞ C^T - C_true A_true P∞_true C_true^T||_F / ||...||_F ≤ 0.50`；真实面板 N/A 并显式标注。
- 总体判定：核心 `I-PROTO/I-DATA/I-GRAD-FD/I-FINITE` 全 true，且 I2 在 sim_d1、sim_d2、真实面板（`G-RECOVERY` 仅仿真适用）满足五门则 PASS；否则 FAIL。I0/I1 的失败逐臂报告，不掩盖。

## 3. P0-J：区分平稳失配与真实非平稳性

对每个动物、每个探针/维度、每个模型臂报告恒等分解：

$$\mu^{gen}-\mu^{eval}=(\mu^{gen}-\mu^{fit})+(\mu^{fit}-\mu^{eval})$$

记 $A=\mu^{gen}-\mu^{fit}$（训练分布实现误差），$B=\mu^{fit}-\mu^{eval}$（跨时间分布变化），$D=\mu^{gen}-\mu^{eval}=A+B$。

- $\mu^{fit}$：训练窗 bins 0..439 样本均值；$\mu^{eval}$：评估窗 bins 440..719 样本均值；$\mu^{gen}$：模型平稳期望（P0-H station behavior 的 GH 精确均值，同时记录自由生成样本均值作一致性对照）。不重新拟合任何模型。
- 分析臂：`H0`(E1 frozen)、`H1`、`H2`、`E3_frozen`、`H3`、`H4`；主判定臂为 `H0` 与 `E3_frozen`（未校准），校准臂用于验证 $A\approx0$。
- 每动物/臂指标：每探针 $A,B,D$ 数组；`mae_A=mean_p|A|`、`mae_B=mean_p|B|`、`mae_D=mean_p|D|`、`max_abs_A/B/D`、`ratio_B_over_A=mae_B/max(mae_A,1e-12)`、`relA=mae_A/max(mean_p μfit,1e-12)`、`relB=mae_B/max(mean_p μfit,1e-12)`、`relD=mae_D/max(mean_p μfit,1e-12)`、`sign_agree`、`identity_max_abs`。
- 队列分类规则（预注册）：
  - `J-REALIZATION-SMALL`：6 鼠 `ratio_B_over_A` 的中位数 ≥ 2.0（等价中位数 |A| 不超过 |B| 一半）且 `relA` 中位数 ≤ 0.10；
  - `J-TEMPORAL-MAJORITY`：至少 5/6 动物 `mae_B > mae_A`；
  - `J-TEMPORAL-LARGE`：`relB` 中位数 ≥ 0.10；
  - `J-TEMPORAL-DOMINANT` = `J-REALIZATION-SMALL` 且 `J-TEMPORAL-MAJORITY` 且 `J-TEMPORAL-LARGE`。若主判定臂 `H0` 和 `E3_frozen` 均满足，则记录下一阶段优先考虑 `independent drift / external input / switching state`；否则按规则报告哪一项主导。
- P0-J 门：`J-PROTO`、`J-DATA`、`J-FINITE`、`J-IDENTITY`（所有探针 `|D-(A+B)| ≤ 1e-12`）、`J-FIT-CONSISTENT`（读取的 H0 mean_fit 与 P0-H 保存一致；calibration `uses_eval=false`）。总体 verdict 仅由这些正确性门决定；`J-TEMPORAL-DOMINANT` 作为预注册科学分类结果如实报告 true/false。

## 4. 实现与运行约定

- 运行解释器：仓库根执行
  `PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments.magi_hg_round.<module> <cmd>`
- 每模块提供 `check / cell / aggregate / validate`（P0-H/P0-I/P0-J；P0-J 可额外 `cells` 循环），逐动物/仿真生成冻结 cell JSON，随后 aggregate + validate。
- 新公共模块 `experiments/magi_hg_round/p0hij_common.py` 保存协议验证、正确上尾函数、平稳矩/校准与直接梯度辅助；不得修改任何旧冻结模块。
- 运行后清理 `__pycache__`：`find experiments/magi_hg_round -name '__pycache__' -type d -prune -exec rm -rf {} +; rm -rf scripts/__pycache__`。
