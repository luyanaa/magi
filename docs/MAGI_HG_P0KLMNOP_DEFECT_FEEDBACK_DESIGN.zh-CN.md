# MAGI-HG P0-K–P0-O 与 P0-D v2：缺陷反馈下一轮预注册设计

本文件为 P0-H/I/J 结果与 P0-D 遗留问题（编号 5.1–5.6）的下一轮预注册设计。所有门、阈值、种子、切片与判定规则在运行任何本轮新实验之前写定；本轮不修改任何旧冻结文件与旧归档，不依据任何 `/tmp` 试跑、诊断脚本或旧归档数值事后调整/放宽阈值。所有新 JSON 顶层固定 `"scored": false`、`"promotion": "none"`；真实 6 鼠 P1 联合漂移拟合保持 HOLD：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`。

## §0 状态、边界与只读清单

### 0.1 旧冻结 SHA-256（必须全程不变）

| 文件 | SHA-256 |
|---|---|
| `docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md` | `71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc` |
| `docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md` | `ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6` |
| `results/magi_hg/p0defg_protocol.json` | `5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2` |
| `experiments/magi_hg_round/m6_plds.py` | `4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e` |
| `docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md` | `fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c` |
| `results/magi_hg/p0e_emission_ablation_sim.json` | `968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4` |
| `experiments/magi_hg_round/p0defg_common.py` | `8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560` |
| `experiments/magi_hg_round/p0e_emission_ablation.py` | `c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708` |
| `experiments/magi_hg_round/p0g_optimizer_audit.py` | `9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa` |
| `docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md` | `9a0f0306bc15619539229fcd0ea0ea9188444c44569dc47850007b8ef5cf3695` |
| `experiments/magi_hg_round/p0d_quadrature_tail_audit.py` | `071a917cea56226d3b0f28a0898313add236da228cc7a2163c1dc8a48a18bcf` |
| `docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md` | `b1bfb309de3825e5fa6d5646360e48ba786821dfb530b80d3aaa7025df234583` |
| `results/magi_hg/p0hij_protocol.json` | `40f404958a53d09865303a5922ec3702c35fe32f53f041d584230d2a2291bacb` |

上一轮只读模块/结果/报告（本轮只读，不得改写）：

| 文件 | SHA-256 |
|---|---|
| `experiments/magi_hg_round/p0hij_common.py` | `5ad1b085cf3a2f198a8d347737d9381545afe91558f28b3acac7a6bc01939212` |
| `experiments/magi_hg_round/p0h_stationary_calibration.py` | `38612a720818dbcd92bc430ee2e695b8e14310448b173c78dc2f4df83c0ee675` |
| `experiments/magi_hg_round/p0i_laplace_direct.py` | `4da5d0d3e166a53f52189e1c9a6950ae628ef528616bc776b857e4a31d86f161` |
| `experiments/magi_hg_round/p0j_mismatch_decomposition.py` | `0a6c90a7f15b56b48411bf778c3c681d028538b8878045dc543cbdf489ee25b3` |
| `docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_RESULTS.zh-CN.md` | `9afdd05de1ccc165c8222cab9802790fb6fb3958bc7c49d50bbb7122cc4d43da` |
| `results/magi_hg/p0h_stationary_calibration_score.json` | `799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628` |
| `results/magi_hg/p0h_stationary_calibration_validation.json` | `aeecaefddcc91acf118ea87a280e8ef07346808c987c458d181003fd3b9a234f` |
| `results/magi_hg/p0i_laplace_direct_score.json` | `805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3` |
| `results/magi_hg/p0i_laplace_direct_validation.json` | `3e3e0477ab6c565400ac6bfb62e0e8f7d9f1956ddf78dae0da6f57875eb4e53e` |
| `results/magi_hg/p0j_mismatch_decomposition_score.json` | `6b3503af48d140e20b1d8e27cabeefecc0255228f8775cd3379788ce4080b862` |
| `results/magi_hg/p0j_mismatch_decomposition_validation.json` | `efc3967677b43619fbb5f9a920002f92a824e5e8c95b8abee0d02095ca1a296f` |
| `results/magi_hg/p0d_quadrature_tail_audit_score.json` | `4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36` |
| `results/magi_hg/p0d_quadrature_tail_audit_validation.json` | `d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230` |
| `scripts/magi_hg_p0hij_freeze_protocol.py` | `0c93074e0d4328be616ec9ffce166fbc0a7b205430b4eb2bafa40a7058b8a6ed` |

旧 P0-A/B/C、P1 cells、P0-D/E/F/G 归档、P0-H/I/J cells 与结果均为只读；本轮只读取并核对 SHA，绝不重写。旧 P0-H `H-CAL`/`H-VAR-ABS` FAIL、旧 P0-I `I-GRAD-FD`/`I-DATA` FAIL、旧 P0-D `G-ARCHIVE`/`G-QUAD`/`G-QUAD-XCHECK`/`G-TAIL` FAIL 与旧阈值全部保持不变。旧 P0-E 上尾修复不自动关闭 P0-D。

### 0.2 禁止项与数据边界

- 禁止扩大潜态维数；禁止新增旧 P0-A 随机种子；禁止用 P0-A 积分解码器替代解码器；禁止把 `0.20` 改成 `0.201`。
- 真实 6 鼠只允许读取已冻结参数/缓存做**评估或坐标变换/审计**；不执行新的真实 6 鼠联合漂移拟合（P0-K/P0-N 的真实数据优化行为均在合成数据上完成）。
- 本轮所有实验均使用新种子前缀（`p0k_*`、`p0l_*`、`p0m_*`、`p0n_*`、`p0o_*`、`p0d2_*`），不新增旧 P0-A 种子。
- 公共计数缓存 `/tmp/magi_p0_counts_cache.npz`（6 动物 `Yfull(720,40)`、`Yprobes(720,12)`、`Yfit(440,12)`）仅作为离线数据源；`Yfull` SHA 按 int64 `"<i8"`，`Yprobes/Yfit` 按 float64 `"<f8"`；不提交 `/tmp` 文件。
- 所有新 JSON 由公共 `write_json`（indent=1、sort_keys、allow_nan=False、`.tmp` 后 replace）写出，顶层 `scored=false`、`promotion="none"`、`all_finite` 检查。
- 若预注册阈值不可达或实现触发旧边界，只能如实报告 FAIL/限制，不得修改旧文件或事后放宽阈值。

## §1 P0-K（5.1）：NB 离散度 $r_i$ 联合估计

### 1.1 问题与假设

现有 NB 路径在 `p0defg_common.init_general` 用边际矩估计 $r_i=\mathrm{clip}(\hat\mu_i^2/\max(\hat V_i-\hat\mu_i,0.1\hat\mu_i+10^{-3}),0.1,100)$，随后 `mstep_general` 复制 `r` 冻结。该口径把 $r_i$ 当作固定观测矩，不随潜态协方差/尺度更新。

预注册科学假设 **H-K**：在 NB Softplus 合成面板上，把 $r_i$ 与潜态过程/协方差/尺度联合更新，相比冻结初值的边际矩方案，能降低 $r$ 恢复误差、跨神经元协方差与滞后协方差恢复误差，并改善条件预测 NLL。

### 1.2 合成数据与真值（新种子）

- 2 个独立合成面板：`k_sim_a`、`k_sim_b`；模型 `E3`（Softplus + NB，link=`softplus`，family=`nb`），$k=2$，$n=8$，$T_{\text{train}}=240$，$T_{\text{eval}}=240$。
- 真值生成器（新前缀 `p0k_nb_sim_v1`）：
  - $A=\rho R(\theta)$ 或两个旋转块（预注册固定：$k=2$ 时 $\rho=0.62$，$\theta\in\{0.35,1.05\}$；两面板分别 $\theta_1=0.35,\theta_2=1.05$，交替）；
  - $Q=\mathrm{diag}(0.22,0.14)$，$P_\infty=\mathrm{solve\_discrete\_lyapunov}(A,Q)$，$V_0=P_\infty$，$\mu_0=0$；
  - $C_{\text{true}}$：确定性缩放的随机矩阵（谱/幅度使 $\eta$ 范围合理），$b_{\text{true}}$ 使每 probe 边际计数均值约 2–12；$r_{\text{true}}$ 固定覆盖宽范围：`[0.8, 1.2, 2.0, 3.5, 6.0, 10.0, 18.0, 30.0]`（两面板相同），避免极端不可识别。
  - 生成：$z_0=L_P\epsilon_0$，$z_t=Az_{t-1}+L_Q\epsilon_t$；$\eta_t=z_tC^\top+b$；$\lambda_t=\Delta t\,\mathrm{softplus}(\eta_t)$；$Y_{tu}\sim\mathrm{NegBin}(mean=\lambda_{tu}, r=r_u)$，等价 $Y\sim\mathrm{Poisson}(\mathrm{Gamma}(shape=r, scale=\lambda/r))$。训练/评估用独立随机流（新 seed 规则 `seed_for("p0k_nb_sim_v1", panel, split)`）。
- 初始化两臂完全相同：`init_general(Y_train, k=2, "E3", DT, LMAX, rng=default_rng(seed_for("p0k_init_v1", panel)))`。评估不使用测试计数调参。

### 1.3 两臂

- **K0_frozen**：旧口径复现：初始 `init_general` 得到 $r^{(0)}$ 与参数；调用 `C.fit_general`（max_iter=25，rel_tol=1e-8），M 步冻结 $r=r^{(0)}$。
- **K1_joint**：相同初值；自定义 EM/线搜索循环（最多 25 次）：
  1. E 步：`C.laplace_estep_general(Y_train, params, "E3", DT, lmax=LMAX, tol=1e-9, max_newton=500)`；
  2. M 步：`C.mstep_general` 更新 $A,Q,V_0,\mu_0,C,b$（旧函数内部保留旧 $r$）；
  3. $r$ 步：用当前后验 $z\sim N(m_t,\Sigma_t)$（在潜态 M 步提议参数（含新 $(C,b)$ 与旧 $r$）下重算 E 步得到的 `est.mode/est.Sigma`，使后验与 $(C,b)$ 处于同一潜态 gauge/参数化）与新 $(C,b)$，对各 probe 最大化后验预测 NB 边缘似然
     $$\ell_u(r_u)=\sum_t \log\sum_{q=1}^{Q_r} w_q\,p_{\mathrm{NB}}\big(Y_{tu}\mid \Delta t\,\mathrm{softplus}(m_t^\top c_u+b_u+\sqrt{v_{tu}}\,z_q), r_u\big),$$
     其中 $v_{tu}=c_u^\top\Sigma_t c_u$，$z_q,w_q$ 为稳定 GH 节点（$Q_r=16$，`roots_hermitenorm` 归一化），以 `minimize_scalar` 在 $[\log 0.05,\log 200]$ 求 $\log r_u$（tol=1e-8）；
  4. 候选参数取 $r$ 更新后重跑 E 步计算 $F_{\text{try}}$；用与 `fit_general` 同风格回溯（最大 12 次，$F_{\text{try}}\ge F_{\text{cur}}$）接受；记录每次 $F$、$r$、接受步。
- 两臂均记录最终参数 $r_1\dots r_n$、$F$、迭代历史、收敛标志、E 步 `newton_converged`。

### 1.4 指标

对每面板、每臂：
- $r$ 恢复：$\mathrm{mean}|\log(\hat r_u/r_u^{true})|$、$\max_u|\log(\hat r_u/r_u^{true})|$、逐 probe 比值；
- 平稳跨神经元协方差 $K_0^{\text{obs}}=C P_\infty C^\top$（注：观测计数跨神经元协方差仅由共同潜态产生；NB 发射在给定 $z$ 下独立）相对 Frobenius 误差；
- 非零滞后跨协方差 $K_h^{\text{obs}}=C A^h P_\infty C^\top$，$h\in\{1,2,4,8\}$ 相对 Frobenius 误差（对 $h>0$ 的对称性不要求，使用全矩阵 Frobenius；真值同公式）；
- 预测：在 `Y_eval` 上筛选（`E._filter_laplace_general`，`n_steps=max(origins)`，origins=`96+4*i, i=0..23`，H=8），从 $m,P$ 前推 $\eta_{\text{pred}},v_{\text{pred}}$；用稳定 GH（$Q=64$）计算混合预测 NLL（观测独立、逐点 logsumexp）；记录平均 NLL、条件均值误差、条件方差误差；
- 条件均值/方差与 PIT 仅作描述，不把 64 阶 GH 与旧 128 阶差异作为调参依据。
- 说明不可辨识性：$r$ 与潜态尺度/协方差存在弱识别折中，报告联合估计 $r$ 的 SE/变化量（用后验曲率/经验 Hessian 或 profile 曲线可选描述）。

### 1.5 预注册门与阈值（P0-K）

- `K-PROTO`：新协议 SHA/设计 SHA/全部只读冻结 SHA 校验通过；`scored=false`、`promotion=none`、`real_panel_joint_fit_executed=false`。
- `K-DATA`：两合成面板 `Y` 全有限、整型非负、形状正确；真值参数有限、$P_\infty$ 正定；真实 6 鼠未执行联合拟合。
- `K-SOLVER`：两臂 E 步最终 `newton_converged` 比例 ≥0.95（按参数更新次数计，允许初始化/末次非凸），拟合历史有限、最终 $F$ ≥ 初始 $F-10^{-6}$；K1 的 $r$ 均在 $[0.05,200]$ 内且至少一次更新，K1 与 K0 初值逐元素一致（diff=0）。
- `K-FINITE`：全部输出有限。
- **`K-JOINT-GAIN`（主科学门）**：在两面板同时满足
  1. K1 的 $r$ 误差 $\mathrm{mean}|\log(\hat r/r_{true})|$ 比 K0 降低 ≥10%（即 $\le 0.90\times$ K0）；
  2. K1 的 $K_0^{\text{obs}}$ 相对 Frobenius 误差不高于 K0 +0.02；
  3. K1 的滞后协方差 $h\in\{1,2,4,8\}$ 平均相对 Frobenius 误差不高于 K0 +0.02；
  4. K1 的评估 NLL 不高于 K0 +0.02。
- 全部正确性门与 `K-JOINT-GAIN` 均真则 verdict=PASS，否则 FAIL（如实报告，不修改阈值）。真实 HOLD 不进 verdict，只作边界检查。

## §2 P0-L（5.2）：条件/无条件方差口径审计与全方差分解

### 2.1 口径定义（先审计，后解释）

P0-H `variance_metrics` 的 `cond_var_*` 来自 `E._mixture_predictive` 的 GH 混合条件方差
$$\mathrm{Var}_{\text{mix}}(Y_{t+h}\mid \mathcal F_t)=\mathbb E[\mathrm{Var}(Y\mid z) \mid \mathcal F_t]+\mathrm{Var}(\mathbb E[Y\mid z]\mid \mathcal F_t)$$
（逐 origin/horizon/probe），再对 48 origins 平均后与
$$\hat V_{\text{emp}}(h,u)=\mathrm{var}_{o}\big(Y_{o+h,u}\big)\quad(\text{ddof}=1)$$
比较；旧 `emp_var` 是**每个 horizon 跨 48 个 origins 的样本方差**，不是 pooled 无条件方差，也不是平稳解析无条件方差。`E._forecast_general` 的 `v_out` 是潜态投影条件方差 $c_u^\top P_t c_u$（记为 $V_{\text{latent}}$），不含发射噪声和 link 非线性。

本审计明确分解：
1. $V_{\text{lat}}(t,h,u)=c_u^\top P_{t+h|t}c_u$（潜态线性预测方差）；
2. 混合条件方差 $V_{\text{cond}}=E[v_{\text{emit}}(\eta)]+\mathrm{Var}(\lambda(\eta))$，其中 Poisson $v_{\text{emit}}=\lambda$，NB $v_{\text{emit}}=\lambda+\lambda^2/r_u$；
3. 平稳解析无条件方差 $V_{\text{stat}}$：稳定 GH 对 $\eta\sim N(b, V_{\text{stat,lat}})$ 计算 $V_{\text{stat}}=E[v_{\text{emit}}(\eta)]+\mathrm{Var}(\lambda(\eta))$，$V_{\text{stat,lat}}=c_u^\top P_\infty c_u$；
4. 全方差公式 pooled 分解（跨 origins/horizons 预测分布）：
   $$V_{\text{tot}}^{\text{model}}=E_{o,h}[V_{\text{cond}}(o,h)]+\mathrm{Var}_{o,h}(\mu_{\text{cond}}(o,h)),$$
   并分解平稳解析 $V_{\text{stat}}=E_{\text{stat}}[v_{\text{emit}}]+\mathrm{Var}_{\text{stat}}(\lambda)$；
5. 经验 pooled 方差 $\hat V_{\text{pooled}}(u)=\mathrm{var}_{o,h}(Y_{o+h,u})$ 与旧 horizon 方差 $\hat V_{\text{emp}}(h,u)$ 的差（含采样误差/选窗）。

### 2.2 数据、臂与计算

- 只读 P0-H 6 鼠 cells（所有 6 臂 H0,H1,H2,H3,H4,E3_frozen）；只读 `/tmp/magi_p0_counts_cache.npz`；不调用 `H.fit_slice_prep` 在线读取。
- 用旧 `E._filter_laplace_general`（tol=1e-8,max_newton=25）与 `E._forecast_general` 复现 P0-H 预测；旧 `E._mixture_predictive` 用于精确复现旧 variance_metrics（要求与旧 cell `variance_metrics` 的主要字段 diff ≤1e-8）。
- 新的独立预测/平稳计算使用公共稳定 GH（`roots_hermitenorm`，`eta=b+sqrt(max(v,0))*z`，权重和=1），阶数审计：预测混合/平稳各算 `(64,128,256,512,1024)` 并求最后两阶（512→1024）相对差；平稳参考取 1024 阶（若 512→1024 相对差 >1e-6 则 `gh_converged=false`）。
- 联合协方差/多阶自协方差解析：对每 pair $(u,v)$ 与 $h\in\{0,1,2,4,8\}$ 用二元高斯 GH（2D 乘积节点，阶数 32×32）计算 $\lambda_u(t)$ 与 $\lambda_v(t+h)$ 的协方差（$h>0$ 时发射独立，协方差=Cov($\lambda_u,\lambda_v$)；$h=0,u=v$ 的边际方差另加发射噪声），潜态相关系数
  $$\rho_{uv}(h)=\frac{c_u^\top P_\infty (A^h)^\top c_v}{\sqrt{(c_u^\top P_\infty c_u)(c_v^\top P_\infty c_v)}}$$
  （$h=0$ 用 $P_\infty$；$h>0$ 的交叉协方差用 $P_\infty (A^h)^\top$，并检查二元 2×2 协方差正定/|ρ|≤1）。
- 长轨迹验证：每动物×臂生成 1 条确定性长平稳轨迹（新种子 `p0l_long_v1`，steps=2048），与解析均值/方差/协方差/滞后协方差比较（仅审计量级，不作 P0-H 阈值调整）。
- 条件均值可靠性：旧及新预测的条件均值偏差、相对误差、NLL、PIT 均值/方差/KS（用旧 `_mixture_predictive` 复现即可），并报告新旧口径差。

### 2.3 预注册门与阈值（P0-L）

- `L-PROTO`、`L-DATA`（P0-H cells、缓存、旧 variance_metrics 复现 diff ≤1e-8；真实 HOLD；旧归档 SHA 不变）。
- `L-GH`：平稳解析均值/方差在 512→1024 相对差 ≤1e-6（各臂 max）；预测混合 256→512 相对差 ≤1e-5（若最高阶 1024 可用则用 512→1024 判据）；否则如实 FAIL 并报告。
- `L-IDENTITY`：全方差分解恒等式残差 ≤1e-8：
  $$|V_{\text{tot}}^{\text{model}}-(E[V_{\text{cond}}]+\mathrm{Var}(\mu_{\text{cond}}))| \le 10^{-8}\times\max(1,V_{\text{tot}}^{\text{model}}),$$
  且平稳解析分解同残差；旧 `cond_var_abs_err` 复现 diff ≤1e-8。
- `L-DIAG`（口径审计结论门，非自动关闭旧 FAIL）：输出每个动物×臂的
  - `old_cond_vs_horizon_emp`（旧量）；
  - `cond_vs_pooled_emp`；
  - `horizon_emp_vs_pooled_emp`（跨 horizon 取样差）；
  - `stationary_pred_vs_pooled_emp`；
  - `old_metric_decomp` 百分比归因（至少分解为“horizon 样本方差 vs pooled”“平稳模型无条件方差 vs pooled”“条件/无条件口径差”）；
  - 联合协方差/多阶自相关相对误差与 GH 阶数收敛指标。
  判定 `L-DIAG` true 当且仅当所有分解残差/复现/有限性成立且上述归因可完全计算（不要求 `stationary_pred_vs_pooled_emp` 小；旧 FAIL 保留）。
- 全部门真则 PASS，否则 FAIL。报告明确重述旧 `H-VAR-ABS` FAIL 与旧阈值未变。

## §3 P0-M（5.3）：平稳解析均值/方差 vs 自由生成失配审计

### 3.1 目标与动力学冻结

独立审计 P0-H 自由生成均值/方差失配是否可由蒙特卡洛采样误差解释。禁止增强动力学：不修改 $A,Q,V_0,C,b,r$，不新增漂移/非平稳/额外模态；仅生成平稳线性高斯 + 冻结发射。

- 审计对象：P0-H 6 鼠的 H0（E1）与 E3_frozen（E3）两臂（共 12 个配置），只读 P0-H cells 参数。
- 平稳解析参考：稳定 GH `roots_hermitenorm`，阶数 `(128,256,512,1024)`；初值 $z_0\sim N(0,P_\infty)$，$P_\infty=\mathrm{solve\_discrete\_lyapunov}(A,Q)$，$L_P=\mathrm{chol}(P_\infty)$，$L_Q=\mathrm{chol}(Q)$；未饱和均值/方差公式同 §2；参考取 1024 阶并记录 512→1024 相对差（门 ≤1e-6）。
- 生成规则（新种子前缀 `p0m_stationary_v1`）：预注册 `draws=128`、`steps=1024`、`seeds=3`（seed_index=0,1,2），每条 draw 独立 $z_0=L_P\epsilon_0$，$z_t=Az_{t-1}+L_Q\epsilon_t$；不设置 burn-in（初态即平稳），另报告前 256 步丢弃时的对照仅作敏感性描述，不作门。发射与 P0-H 一致（E1: Poisson；E3: Gamma-Poisson NB 用冻结 $r_u$），计数截断同旧 `E._simulate_free_counts`（lambda clip 1e7）。
- 逐 draw 统计：每 draw 的样本均值/方差（每 probe）；对每个 seed 汇总跨 128 draws 的均值、样本方差；SE 用 draws 间样本标准差/$\sqrt{D}$（以及 var 的 draws 间 SE）；$z=(\hat\mu_{\text{gen}}-\mu_{\text{analytic}})/SE$；对旧 P0-H 记录（16 draws×280 steps）另用相同生成器模拟/解析 SE 估计小样本 SE，计算旧记录相对解析的 $z_{\text{old}}$（用于解释旧失配，需报告旧 `free_generation` 数值）。
- 慢模态检查：计算 $\rho(A)$、慢模态时间尺度 $-1/\log\rho$、逐 probe 与潜态有效自相关；比较每条 draw 前半/后半窗口均值差（逐 draw SE）并报告，不修动力学。
- 输出：每配置×seed 的 mean/var 相对误差、max|z|、SE、滞后 1/2/4/8 自相关与联合协方差（生成 vs 解析）；是否满足 MC 误差解释（`mc_explained` 报告性字段）。

### 3.2 预注册门与阈值（P0-M）

- `M-PROTO`、`M-DATA`、`M-GH`：协议/只读/数据有限；平稳解析在 512→1024 阶均值、方差相对差 ≤1e-6（12 配置全过）。
- `M-MC`：在全部 12 配置 × 3 seeds 上，对每 probe 的生成均值与方差的 $|z|$ 均 ≤3.0（`max_abs_z_mean`、`max_abs_z_var` 均 ≤3.0）；并报告跨 seeds pooled 检验。
- `M-SLOW`：所有配置谱半径 $\rho(A)<0.999$ 且前/后半均值差异 z（逐 draw SE）≤3.0；若某配置未满足如实标记，不改变动力学。
- `M-OLD`：能计算旧 P0-H 自由生成记录（16×280）的 `z_old`，并给出其是否与 MC 采样误差一致（`|z_old|` 与旧/新 SE 对比）；该项作为解释性门，要求字段完整/有限。
- `M-FINITE`：全部有限。
- 所有门真则 PASS（表示长轨迹生成与平稳解析一致，旧失配归因于 MC/小样本）；否则 FAIL 并报告具体配置。

## §4 P0-N（5.4）：潜态坐标 gauge 白化证伪实验

### 4.1 候选变换

对冻结参数（P0-H 6 鼠 H0 与 E3_frozen，只读），令 $P_\infty=\mathrm{solve\_discrete\_lyapunov}(A,Q)$，$L=\mathrm{chol}(P_\infty)$（下三角），定义
$$z'=L^{-1}z,\quad A'=L^{-1}AL,\quad Q'=L^{-1}QL^{-\top},\quad C'=CL,\quad b'=b,\quad \mu_0'=L^{-1}\mu_0,\quad V_0'=L^{-1}V_0L^{-\top}.$$
变换后应有 $P_\infty'=I$ 与 $Q'=I-A'A'^\top$（按定义 $P_\infty'=A'P_\infty'A'^\top+Q'$）。等价性检查：
- 固定 $z$ 与变换 $z'=L^{-1}z$：`C.gyro_logjoint_general` 差 ≤1e-8（相对/绝对）；
- Laplace 边缘似然/F 在相同数据（cache `Yfit`）上（不拟合）差 ≤1e-6（相对）；平稳均值/方差、预测 NLL 等价（稳定 GH，阶数固定 128，差 ≤1e-8）；
- 观测分布 $\eta'=C'z'+b'=Cz+b$ 逐点差 ≤1e-10。

### 4.2 平坦方向与 Hessian/优化行为（可证伪）

- 平坦方向：构造 $GL(d)$ 李代数切向方向 $\delta\theta$（$M=I+\varepsilon E_{ij}$，$\varepsilon=10^{-5}$ 与 $10^{-6}$ 中心差分），在冻结参数上验证固定 $z$ 与 Laplace 目标沿正规化 gauge 切向的方向导数/二阶变化 ≤1e-8（相对）；报告 gauge 维数 $d^2$（白化后剩余正交群 $d(d-1)/2$，通过数值零空间维数/矩阵秩报告）。
- Hessian 条件数：在独立合成 Poisson-Softplus（模型 E1，$k=2,n=4,T=120$）上，用 `p0i_laplace_direct.direct_obj_grad`（Poisson）计算 Laplace 目标对原始坐标与白化坐标（$Q'=I-A'A'^\top$、$A'$ Frobenius 谱范数 cap=0.9、$V_0'$ Cholesky）的数值 Hessian（中心差分 raw gradient），报告特征值、零空间维数（$|\lambda|\le10^{-8}\lambda_{\max}$ 视为数值零）、有效条件数 $\lambda_{\max}/\min\{|\lambda|:|\lambda|>10^{-8}\lambda_{\max}\}$。原始坐标用 `I.RawParam(k=2,n=4,c0=||C||,cap=0.995)` 的白化前置变换；白化坐标用本模块自定义 `WhitenParam`（同样对 $A'$ 做 Frobenius cap=0.9、$V_0'$ Cholesky floor=1e-6，$Q'=I-A'A'^\top$）。
- 优化行为：在同一合成数据上从同一初值（原始 params 经白化映射；原始用 `RawParam`、白化用 `WhitenParam`）跑 L-BFGS-B（maxiter=200，ftol=1e-12，gtol=1e-6），比较初始/最终 F、投影梯度无穷范数、迭代数、是否有限与耗时；记录 Jacobian 条件/参数范数。
- **主科学门 `N-WHITEN-GAIN`（可证伪）**：需同时满足
  1. 所有 12 真实冻结配置等价性门过（残差阈值如上）；
  2. 平坦方向数值检验过（方向导数 ≤1e-8）；
  3. 白化有效条件数 ≤ 0.8 × 原始有效条件数；
  4. 白化优化最终 F ≥ 原始优化最终 F −1e-4（不劣化）且白化优化投影梯度 ≤ max(1e-4, 原始投影梯度×2)。
- 若主科学门失败，verdict=FAIL 并报告“白化候选被证伪/无优势”；正确性门 `N-PROTO`、`N-DATA`、`N-FINITE`、`N-EQUIV`、`N-HESSIAN`（计算成功）仍需满足。全部正确性与主科学门真则 PASS。

## §5 P0-O（5.5）：P0-I 梯度/mode 独立审计

### 5.1 范围与只读

只读 P0-I cells（`sim_d1`、`sim_d2`、6 真实鼠）、`p0i_laplace_direct.py`、`p0defg_common.py` 等；绝不修改 P0-I 归档。审计位置：
- `init`（`C.init_general` 初始参数，P0-I 归档 `fd_checks.init` 所在参数）；
- 中间：`I0`、`I1`（最终参数来自 P0-I cell `arms.I1.params` 或 raw_x 解码）；
- 最终：`I2`（若存在，含 `I3` 作为参考）；
- 覆盖至少 `ZM_2241`（真实，E1）与 `sim_d2`（合成，E0）；初始化阶段另覆盖 6 真实鼠，报告每鼠 eps 网格。

### 5.2 严格 mode、两套 Hessian 与 FD 口径

- **严格 mode solver**：用精确观测 Hessian 权重（Poisson 时 $w_{\text{ex}}=w-(Y-\lambda)l_2$，Softplus 的 $l_1,l_2$ 来自 `link_eval`；Exp 时 $l_1=1,l_2=0$）组装 D/E，block-tridiagonal Newton 求解，tol=1e-13，线搜索接受条件 $f_{\text{try}}\ge f_{\text{cur}}+10^{-4}\alpha g^\top\delta-2\times10^{-12}\max(1,|f_{\text{cur}}|)$；直到 $\max|g_z|\le10^{-10}$ 或 max 200 步。记录 `gz_inf/gz_ex_max/delta_max/iters/F_ref`。同时报告旧 `laplace_estep_general` 的 `F_base/newton_iters/newton_converged/est.Sigma`。
- **dense vs block**：显式构造 $(Tk)\times(Tk)$ 三对角块 Hessian（Fisher $w$ 与 exact $w_{\text{ex}}$ 两套 D/E），与 `m6._block_factor/_block_solve/_block_cov` 比较 `logdet`、solve 解、协方差对角块；容差 ≤1e-8（相对/绝对）。报告 `est.Sigma`（Fisher）与 exact Hessian 逆的差（协方差相对 Frobenius、最大绝对、logdet 差），明确两者定义不同，不将 Fisher 协方差当作精确逆。
- **FD 口径**（全部显式区分）：
  - profile 目标 $F(\theta)=\max_z[\log\mathrm{joint}(Y,z|\theta)-\tfrac12\log\det H(z,\theta)+\tfrac{Tk}{2}\log(2\pi)]$（`direct_obj_grad.F`）；
  - profile 解析梯度 `direct_obj_grad["grads"]`；
  - fixed-$z$ 解析梯度 $G_{\text{fixed}}=G_L-\tfrac12 G_{\text{logdet}}$，其中 $G_L$ 按 `p0i` 源码公式分块求和（$A,Q,\mu_0,V_0,C,b$），`G_logdet` 由 `direct_obj_grad["G_logdet"]` 给出；等价 $G_{\text{fixed}}=G_{\text{profile}}+S$，$S$ 为 mode 隐式修正；
  - FD 三种：fixed-$z$（固定严格 mode $z_{\text{ref}}$，中心差分 `gyro_logjoint_general -0.5*logdet_only`，逐参数与随机单位方向）；warm profile（`z_init=z_base` 调用 `direct_obj_grad need_grad=False`）；cold profile（`z_init=None`，仅另报，不作主判据）。
  - 多尺度 eps $\in\{10^{-3},10^{-4},10^{-5},10^{-6},10^{-7}\}$；记录 perturbed Q/V0 最小特征值、是否触及 `_sym_floor(...,1e-12)`（floor 非光滑标记）、参数触界（`b` clip ±40 等）。
- **随机方向**：固定 rng seed 新前缀 `seed_for("p0o_dir_v1", key, position, eps)`；每 eps 生成 8 个随机单位方向，对 fixed-$z$ 中心差分与解析 $G_{\text{fixed}}$ 比较相对误差；`raw_chain_fd_check` 兼容性另报（旧实现使用其自身 seed=0 与 tol=1e-3，仅作参考）。
- `I-DATA=false` 归因：只读记录 `sim_d2` cell `checks.reference_ok` 与 `reference_inference`，确认不是数据加载失败，并保留旧 verdict。

### 5.3 预注册门与阈值（P0-O）

- `O-PROTO`、`O-DATA`：协议/冻结 SHA 不变；P0-I cells 可读；`reference_ok` 如实记录（不作为新门失败，旧 FAIL 保持）。
- `O-MODE`：全部审计位置严格 mode 收敛（`gz_inf≤1e-10` 且 `iters≤200`）；严格 mode 的 $F_{\text{ref}}\ge F_{\text{base}}-10^{-6}$；若旧 mode 残差大（如 I0）必须报告。
- `O-BLOCK`：Fisher 与 exact 两套下 dense-vs-block `logdet`、solve、cov 相对/绝对差 ≤1e-8。
- `O-FIXEDZ`：每个审计位置至少存在一个 floor-safe eps（扰动后 Q/V0 最小特征值 >1e-8，且不触 `_sym_floor`），使逐参数 fixed-$z$ 梯度相对误差 ≤1e-4、logdet 相对误差 ≤1e-4，且 8 个随机方向 max relative error ≤1e-4；
- `O-PROFILE`：每个审计位置在 `eps∈{1e-3,1e-4,1e-5,1e-6}` 中至少一个 floor-safe eps 的 warm profile 逐参数相对误差 ≤1e-3；若因 mode 残差/边界不可达，报告具体 eps/参数并判 FAIL；
- `O-BOUNDARY`：报告每位置 `b` 触界计数、Q/V0 最小特征值、floor 触发矩阵极值；该项要求字段完整有限（不要求无边界，但边界需在报告中披露）。
- `O-FINITE`：所有输出有限。
- 门全真 PASS，否则 FAIL（旧 P0-I FAIL 保持不变）。

## §6 P0-D v2（5.6）：独立积分与正确上尾重审

### 6.1 独立性

独立实现 `p0d_v2_quadrature_tail_audit.py`，不修改/不调用旧 `p0d_quadrature_tail_audit.py` 的积分/尾函数；只读旧 P0-B/P1 cells 与 `/tmp/magi_p0_counts_cache.npz`。旧 P0-D verdict/阈值/归档全部保留；旧 P0-E 的上尾修复不自动关闭 P0-D。

### 6.2 数据、参数与切片

- 6 动物 `Yfull (720,40)` 来自 cache；按 int64 `"<i8"` 计算 `counts_sha256` 并与 P0-B/P1 cell `counts_sha` 核对。
- 冻结参数、decoder 来自只读 P0-B cell；滤波/前推/训练窗独立复刻：
  - 滤波 `filter_history_masked(hist_full[:,POOL], filter_params, "poisson", DT, [], return_series=True, n_steps=max(ORIGINS))`；
  - plugin decoder `fit_probe_decoders(ms[:FIT_BINS], hist_full[:FIT_BINS], PROBES, DT)`；
  - 前推从 `ms[r0-1],Ps[r0-1]` 起步，origins=`480+4i, i=0..47`，H=8；训练窗 origins=`200+4i, i=0..59`，H=4；
  - S3 尺度网格 `(0,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.75,1.0,1.5,2.0,3.0)`，只在训练窗按均值 NLL 选取，不使用 eval window 调参。
- 臂：`S0`（Poisson point）、`S1`（NB closed form，$r=1/\mathrm{expm1}(v)$）、`S2`（log-normal-Poisson 自适应 GH）、`S3`（S3 尺度 log-normal-Poisson 自适应 GH）、`S4_uncal`（与 S2 相同数值，按旧定义）——本轮预注册保留 S0/S1/S2/S3/S4_uncal，重点独立验证 S2/S3 与 S0/S1；定义与旧 P0-D 一致，但积分/尾部全部新写。
- 稳定 GH：`roots_hermitenorm(order)` 的节点 $z$（标准正态 $N(0,1)$ 节点，$E[z]=0,E[z^2]=1$），$w_{\text{norm}}=w/\sqrt{2\pi}$（权重和=1），$\eta=\log(\Delta t)+m+\sqrt{\max(v,0)}\,z$；阶数序列 `(16,32,64,128,256,512,1024)`；自适应判据 `max|val(order)-val(prev)|≤1e-5`，记录首次收敛阶、末尾最大改进差、logprob/tail 交叉。
- 独立数值积分交叉：对选定 nworst 点（每动物×臂最多 20 个，预注册取 logprob 误差最大/极端尾部点）用 `scipy.integrate.quad` 直接对标准正态 $z$ 积分：
  - logprob: $\log\int \phi(z)p(y\mid m+\sqrt{v}\,z)\,dz$，在对数域做 max-shift；容差 `1e-6`；
  - tail: $\int \phi(z)P(Y\ge k\mid \eta(z))\,dz$（Poisson 用 `gammainc(k,lam)`，NB 用 `betainc(k,r,lam/(r+lam))`），容差 `1e-6`；
  - 另做正确上尾直接求和单元校验（Poisson/NB 小参数，与 `gammainc/gammainc` 对比绝对误差 ≤1e-12；方向检查：`P(Y≥k)` 随 k 单调非增）。
- 旧 P0-D 的 `_Quadvals`/`_quad_tail_scalar`/`_sb_tail`/`quadrature_tail_batch` 错误下尾（`gammaincc`）全部不复用；新公共函数 `poisson_tail_upper=gammainc(k,lam)`、`nb_tail_upper=betainc(k,r,lam/(r+lam))`。
- 矩阵/均值保真：每臂用稳定 GH 高阶计算理论均值/方差（阶数 256/512/1024）与“均值保持”公式（log-normal 参数 $m=\log\mu-\tfrac12v$ 时理论均值）比较，预注册 `moment_tol=1e-5`、`mean_preserve_tol=1e-6`（相对/绝对取 max(1,|ref|) 缩放）。
- 复现/归档差异：报告与旧 P0-D 归档 `nll_archive`/旧 P0-B archive 的差异（旧 `archive_nll_tol=5e-3` 保留为比较门），但 v2 自己的门独立判定；如旧 archive 差仍 >5e-3，如实记录/FAIL 该比较门，不修改旧归档或阈值。
- 旧 GH256 不收敛问题：新门要求 S2/S3 的 logprob 与 tail 均在阶数 ≤1024 收敛（`max_refine_diff≤1e-5`）；若未收敛如实 FAIL。

### 6.3 预注册门与阈值（P0-D v2）

- `D2-PROTO`、`D2-DATA`：新协议/冻结 SHA、cache 与 P0-B/P1 counts_sha/形状/probes/pool/window 匹配；`S3` 训练只用训练窗（`no_eval_window_data_used=true`）；旧 P0-B/P1/P0-D 只读。
- `D2-UNIT`：上尾函数直接求和校验误差 ≤1e-12、单调方向正确、无 NaN。
- `D2-GH`：S0/S1/S2/S3/S4_uncal 全部 logprob 与 tail 自适应收敛，`max_refine_diff≤1e-5`；收敛阶 ≤1024；记录各臂最大阶。
- `D2-QUAD`：独立 `scipy.integrate.quad` 交叉（logprob 与 tail）`max_abs_diff≤1e-6`（至少 nworst 点均通过）。
- `D2-TAIL`：全部 tail 概率在 `[0,1]±1e-12` 且有限、上尾方向一致；与独立 quad 一致。
- `D2-MOMENT`：均值/方差与稳定 GH 参考相对/绝对误差 ≤1e-5；均值保持误差 ≤1e-6。
- `D2-REPRO`：S0/S1 归档差 ≤5e-3（旧归档容差）；S2/S3 归档差如实报告，若 >5e-3 则 `D2-ARCHIVE` false 但记录差异；旧 P0-D verdict 不变。
- 全门真则 PASS，否则 FAIL（如实报告旧 GH256/独立积分是否关闭、归档差是否仍存）。

## §7 实现、运行与产物约定

- 新公共模块：`experiments/magi_hg_round/p0klmnop_common.py`（新协议校验、全部冻结 SHA、稳定 GH、正确上尾、NB 生成/工具、新种子规则、JSON/有限性工具）；只读导入旧 `p0defg_common`、`p0hij_common`、`p0h_stationary_calibration`、`p0i_laplace_direct`、`p0e_emission_ablation` 等。
- 新协议：`scripts/magi_hg_p0klmnop_freeze_protocol.py` 生成 `results/magi_hg/p0klmnop_protocol.json`（`schema="magi_hg.p0klmnop.protocol.v1"`，真实键 `design_sha256`，继承旧 `p0hij_protocol.json` references 并重算全部 SHA，加入本设计、新模块与只读归档引用；`scored=false`、`promotion="none"`、HOLD 字段）；生成后固定其 SHA 写入报告/验证。
- 新模块与产物路径：
  - `p0k_nb_joint_r.py`：cells `results/magi_hg/p0k_nb_joint_r_cells/*_p0k_nb_joint_r_cell.json`，score `results/magi_hg/p0k_nb_joint_r_score.json`，validation `results/magi_hg/p0k_nb_joint_r_validation.json`；
  - `p0l_variance_decomposition.py`：cells `.../p0l_variance_decomposition_cells/*_p0l_variance_decomposition_cell.json`，score/validation `p0l_variance_decomposition_{score,validation}.json`；
  - `p0m_stationary_generation_audit.py`：`p0m_stationary_generation_audit_cells/...`，`p0m_stationary_generation_audit_{score,validation}.json`；
  - `p0n_gauge_whitening.py`：`p0n_gauge_whitening_cells/...`，`p0n_gauge_whitening_{score,validation}.json`；
  - `p0o_gradient_mode_audit.py`：`p0o_gradient_mode_audit_cells/...`，`p0o_gradient_mode_audit_{score,validation}.json`；
  - `p0d_v2_quadrature_tail_audit.py`：`p0d_v2_quadrature_tail_audit_cells/...`，`p0d_v2_quadrature_tail_audit_{score,validation}.json`。
- 每模块 CLI：`check`（校验协议/只读 SHA/数据源）、`cell --key ...`（单 key）、`cells`（全部）、`aggregate`（写 score）、`validate`（独立读回 score/cells 重算 SHA/checks/gates/verdict 写 validation；`all_checks_pass=true` 仅表示结构与门重算一致，verdict 可合法为 FAIL）。
- 运行格式（仓库根）：
  `PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments.magi_hg_round.<module> <cmd>`
- 运行后清理：`find experiments/magi_hg_round -name '__pycache__' -type d -prune -exec rm -rf {} +; rm -rf scripts/__pycache__`；确认不提交 `.npz`、`*.tmp`、`__pycache__`。
- 结果报告：`docs/MAGI_HG_P0KLMNOP_DEFECT_FEEDBACK_RESULTS.zh-CN.md`，逐项列出 verdict、各门真值/阈值、精确数值表、旧 FAIL/旧阈值不变声明、HOLD 字段、限制与失败披露；报告区分“同批 6 鼠不同端点/维度”与“独立队列复现”。
- 提交仅用 eval `commit` 命名空间选择性提交本轮新文件，禁止 `git add`/`git commit -a`；push 用 `git -c http.version=HTTP/1.1 push origin HEAD:exp/magi-v2-sync-objective`。
