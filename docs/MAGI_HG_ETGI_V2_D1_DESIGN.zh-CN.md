# MAGI-HG ETGI v2 D1 合成恢复设计（冻结稿）

## 0. 定位与边界

本文件冻结 ETGI v2 在 P0 全部通过之后**唯一**获准进入的下一阶段：D1 合成恢复审计。D1 是 v1 D 的 v2 重构，只回答两个问题：

1. v2 的单一光滑 `exp_linear` 律（`etgi_v2_laplace.smooth_exp_linear_eval`，宽度 `0.05`）在拟合、梯度、矩、预测与生成路径中完全一致时，是否能在冻结的合成数据网格上恢复观测域矩与独立平稳测试 NLL？
2. 在该单一光滑律下，v2 Laplace 引擎的 FD、mode、KKT 与有限性数值门是否仍全部满足？

D1 不修改、不放宽、不覆盖 v1 D 的任何冻结阈值、结果或状态；v1 C 仍为 FAIL，v1 D–G 仍被阻断。D1 不授权、不执行以下任何工作：

- P1：优化器预算、暖启动、光滑候选控制；
- P2：真实面板重拟合；
- C2-v2、E、F、G；
- 任何 promotion 或真实面板联合拟合（`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`、`p1_authorized=false`、`p2_authorized=false`、`p1_p2_executed=false`）。

P0 是硬前置条件：只有 P0 score 的 `gate_pass=true`、所有 P0 gates 为 true、`all_p0_gates_pass=true`、`all_gates_true=true`、`failed_gates=[]`、`errors=[]`、`all_finite=true`，且 P0 validation 的 `all_checks_pass=true`、`errors=[]`、`all_finite=true`，并且所有 P0 冻结文件 SHA 保持不变时，D1 才执行拟合。否则必须输出 `blocked_by_p0=true` 的阻断文档，不执行任何拟合。

## 1. 冻结的 P0 前置与不可变集合

D1 运行时必须校验下列 P0 文件 SHA 与本文件第 8 节列出的冻结值一致：

- `docs/MAGI_HG_ETGI_V2_DESIGN.zh-CN.md`
- `docs/MAGI_HG_ETGI_V2_EXPERIMENT_PLAN.zh-CN.md`
- `scripts/magi_hg_etgi_v2_freeze_protocol.py`
- `experiments/magi_hg_round/etgi_v2_common.py`
- `experiments/magi_hg_round/etgi_v2_laplace.py`
- `experiments/magi_hg_round/etgi_v2_p0_link.py`
- `experiments/magi_hg_round/etgi_v2_p0_grad.py`
- `experiments/magi_hg_round/etgi_v2_g_eval.py`
- `experiments/magi_hg_round/etgi_v2_score.py`
- `results/magi_hg/etgi_v2_protocol.json`
- `results/magi_hg/etgi_v2_p0_link.json`
- `results/magi_hg/etgi_v2_p0_grad.json`
- `results/magi_hg/etgi_v2_g_eval.json`
- `results/magi_hg/etgi_v2_p0_score.json`
- `results/magi_hg/etgi_v2_validation.json`

v1 冻结集合中至少包括 v1 design/plan/results/protocol/score/validation、v1 D 结果、v1 D/common/laplace 源码；这些文件在 D1 前后必须逐字节不变。

## 2. 合成网格与固定随机命名空间

- truth 顺序沿用 v1 D：`exp_poisson`、`exp_nb`、`softplus_poisson`、`softplus_nb`、`gain_softplus_nb`、`exp_linear_nb`；每组 truth 对应 `(link, family)`。
- `d ∈ {1, 2, 4}`；`m = 3`；`d = 4 = m + 1` 是 canonical 隐藏维特例。
- `seed ∈ {100, 101, 102, 103, 104}`；拟合数据长度 `T = 200`。
- 独立平稳测试长度 `T_test = 100`；矩匹配与测试预测均使用 GH 阶数 `128`。
- 种子一律由 `etgi_v2_common.etgi_seed` 生成（自动带 `"ETGI_V2|"` 前缀），原始前缀字段如下：

| 用途 | 原始前缀 | 有效载荷前缀 | 组成部分 |
|---|---|---|---|
| truth 参数 | `d1.init` | `ETGI_V2\|d1.init` | `(truth_name, d, seed)` |
| 拟合计数 | `d1.synth` | `ETGI_V2\|d1.synth` | `(truth_name, d, seed)` |
| 独立测试计数 | `d1.test` | `ETGI_V2\|d1.test` | `(truth_name, d, seed)` |
| 初值扰动 | `d1.perturb` | `ETGI_V2\|d1.perturb` | `(truth_name, d, seed)` |
| FD 方向 | `d1.fd` | `ETGI_V2\|d1.fd` | `(truth_name, d, seed, dir_idx)` |
| 可辨识性方向 | `d1.ident` | `ETGI_V2\|d1.ident` | `(truth_name, d, seed, dir_idx)` |

本文件不使用 v1 D 的种子前缀；v1 D 前缀仅作为历史文档存在，不得静默复用。

## 3. Truth 生成与生成律

参数抽样顺序与 v1 D 完全一致，仅替换种子命名空间：

1. `A ~ N(0,1)^{d×d}`；谱半径缩放到 `0.5`；逐元素护栏 `max|A| ≤ 2`；
2. `Q`、`V0` 由固定行序遍历的下三角 Cholesky 因子生成：`Q` 对角 `U(0.25,0.75)`、下三角 `U(-0.2,0.2)`；`V0` 对角 `U(0.30,0.80)`、下三角 `U(-0.15,0.15)`；当 `d=m+1` 时 `Q = blockdiag(Q_oo, 1.0)`（`PARAM_Q_HIDDEN_VAR=1.0`）；
3. `mu0 ~ U(-0.5,0.5)^d`；
4. `C` 采用 canonical 形状：`d≤m` 时上 `d×d` 块为 `I_d`，余下 `(m-d)×d` 块逐元素 `U(-0.7,0.7)`；`d=m+1` 时 `C=[I_m, 0]`；
5. `b ~ U(-2,2)^m`；
6. 仅 NB：`r_i = exp(U(log 0.5, log 20))`；
7. 仅 `gain_softplus`：`gain ~ U(0.5,2.0)`；
8. 仅 `exp_linear`：`tau ~ U(-1,1)`。

计数生成固定顺序为：每个时刻先用当前 `z_t` 计算 `eta_t = C z_t + b`，生成 `Y_t`，再生成 `z_{t+1} = A z_t + chol(Q) g`（`g ~ N(0,I)`）。

**唯一光滑律要求**：当 `link == "exp_linear"` 时，生成、似然、梯度、观测矩、配对矩、平稳预测和测试 NLL 全部使用 `etgi_v2_laplace.smooth_exp_linear_eval`（宽度 `0.05`）或对应的 v2 光滑辅助函数；不得调用 v1 精确 `C.link_eval` / `C.predictive_mixture` / `C.pair_softplus_expectation` 处理 v2 `exp_linear`。其他 link 沿用 `etgi_v1_common.link_eval` 及其矩/预测辅助函数，并在整个记录中保持一致。生成与似然共用同一光滑律，禁止精确/光滑混用。

## 4. 拟合设置

- 使用 `etgi_v2_laplace.v2_problem(Y, base, family, link, fit_flags, d=d, gauge_mode="canonical")` 得到 `V2LaplaceProblem`。
- `fit_flags`：`A,Q,V0,mu0,C,b` 全部为真；`r` 仅 NB 为真；`gain` 仅 `gain_softplus` 为真；`tau` 仅 `exp_linear` 为真。
- `base` 为对应 truth 参数（含适用时的 `r/gain/tau`）。
- 初值：先由 `problem.init_raw(base)` 得到 truth raw；再用 `d1.perturb` 前缀抽取标准正态向量 `g`，按
  `raw0 = clip(raw_truth + 0.05 * (hi - lo) * g, lo, hi)`
  构造，其中 `[lo, hi]` 为冻结的 raw 参数边界。不得改用替身初值、多起点或外部暖启动。记录 `n_clipped`、扰动范数与是否全部有限。
- 固定 L-BFGS 预算与阈值沿用 v1 D，禁止放宽：`D1_LBFGS_MAXITER=2000`、`D1_LBFGS_FTOL=0.0`、`D1_LBFGS_GTOL=1e-4`、`FIT_LBFGS_MEMORY=50`、`FIT_STEP_CAP_RAW=10.0`。
- 拟合结果不裁剪、不替换、不插值、不丢弃失败记录；异常/非有限值保留在记录中并置显式失败布尔量。JSON 中非有限数值记为 `null`，不得伪造有限值。

## 5. FD、mode、KKT 与最终数值门

- 在初值 `raw0` 上执行 v2 紧模式 FD：解析梯度来自 `eval_laplace_tight(..., require_converged=True)` 的 `grad_raw`；每个方向 `(g·d)_analytic` 与中心差商 `(F(raw0+εd)-F(raw0-εd))/(2ε)` 比较，方向为 `d1.fd` 抽出的归一化高斯向量，`d ∈ R^{n_raw}`；ε 固定为 `(1e-4, 1e-5, 1e-6)`，每记录 3 个方向。
- 相对误差定义为 `|fd - analytic| / max(1e-8, |fd|, |analytic|)`；容差 `D_FD_TOL=1e-4` 不变。两侧紧模式求解使用 `eval_laplace_tight`（`grad_tol=V.MODE_TIGHT_GRAD_TOL`、`step_tol=V.MODE_TIGHT_STEP_TOL`、`max_iter=V.MODE_TIGHT_MAX_ITER`），从 `raw0` 的紧模式 `z` 作为初值、`warm=False`、`require_converged=True`。任一侧失败或非有限，该 FD 行记录失败，记录 FD 门失败。
- 拟合结束后在 `raw_final` 上再次独立执行 `eval_laplace_tight(..., require_converged=True)`，以该独立结果为最终数值判定来源；同时保留 L-BFGS 报告字段。判定项：
  - `fd_ok`：3 个方向均满足全部 ε 的相对误差容差且方向、行均有限；
  - `final_eval_ok`：L-BFGS 报告 `final_eval_ok=true` 且独立紧模式最终评估 `ok=true`；
  - `mode_converged`：报告与独立紧模式最终评估均 `mode_converged=true`；
  - `mode_max_grad_ok`：报告与独立紧模式最终评估的 `mode_max_grad` 均有限且 `≤ D_MODE_GRAD_TOL=1e-7`；
  - `optimizer_gtol_reached`：L-BFGS 报告 `optimizer_gtol_reached=true`；
  - `kkt_ok`：独立紧模式最终评估的 `projected_grad_inf` 有限且 `≤ D_KKT_TOL=1e-3`；
  - 说明：`eval_laplace_tight` 不直接返回 `projected_grad_inf`；D1 从独立紧模式的 `grad_raw`、最终 `raw_final` 与 `problem.raw_bounds` 通过 `etgi_v1_laplace.project_gradient` 计算该投影梯度（与 v1 `fit_laplace` 的投影规则一致），并据此判定 `kkt_ok`。
  - `result_all_finite`：报告 `all_finite=true` 且独立紧模式最终评估的 objective/gradient/mode 状态全部有限；
  - `params_finite`：最终解码参数全部有限，且 `raw_final` 可用、解码参数与 raw 往返均有限（`params_finite_parts` 保留分项）；
  - `fd_all_finite`：FD 全部有限。
- 每个记录的数值门为上述各项全真；任何一项失败，记录 `numeric_ok=false`，并在总体门 `all_fit_numeric_ok/mode_all_ok/kkt_all_ok/fd_all_ok` 中如实反映。

## 6. 观测矩、预测 NLL 与可辨识性诊断

- 真值矩与拟合矩均计算 `init`（`loc=C mu0+b`, `Sig=C V0 C^T`）与 `stationary`（`loc=b`, `Sig=C P_inf C^T`, `P_inf` 由离散 Lyapunov 方程求得）两套观测域均值、方差、协方差，GH 阶数 `128`。
- 当 `link == "exp_linear"` 时，观测域均值与潜在率二阶矩由 `smooth_link_nodes` 的 GH 节点计算；观测方差必须包含计数族条件方差：Poisson 为 `mean + (second - mean^2)`，NB 为 `mean + E[lam^2 / r] + (second - mean^2)`（`E[lam^2 / r]` 按 GH 节点与权重计算）。协方差由 `smooth_pair_expectation_tau` 的 `E[lam_i lam_j] - E[lam_i]E[lam_j]` 计算；不得把 `smooth_link_nodes["var"]`（仅潜在率方差）直接当作观测方差。
- `exp_linear` 的均值、潜在率二阶矩与潜在率方差由 `smooth_link_nodes`（或 `smooth_link_moments_1d`）计算，观测方差按上条加上计数族条件方差；配对协方差由 `smooth_pair_expectation_tau` 计算。其他 link 由 v1 `predictive_mixture` / `pair_softplus_expectation` 计算。
- 矩恢复相对误差：向量逐元素相对误差 `max_i |fit_i - truth_i| / max(1e-12, |truth_i|)`；协方差相对 Frobenius 误差 `||fit - truth||_F / max(1e-12, ||truth||_F)`。冻结阈值（与 v1 D 完全一致，不得放宽）：
  - `mean_rel_max ≤ 0.10`；
  - `var_rel_max ≤ 0.25`；
  - `cov_frob_rel_max ≤ 0.35`。
- 测试 NLL：用 `d1.test` 生成独立平稳 `(100, 3)` 计数矩阵；真值与拟合分别在 `stationary` 边缘预测分布下计算平均负对数似然（GH128，`exp_linear` 用光滑节点，其他 link 用各自节点）；要求 `|nll_fit - nll_true| ≤ 0.03`。
- 每记录 `recovery_pass = recovery_ok and test_nll.ok and recovery.all_finite and test_nll.all_finite`。
- 可辨识性诊断（只报告，不设门）：对每个参数有限的拟合，用 `d1.ident` 抽取 3 个归一化高斯 raw 方向，步长 `delta = 0.05 * (hi - lo)`，在裁剪到 raw 边界后的 `raw_fit ± delta*g` 两点解码，计算 `init/stationary` 观测矩相对差的最大绝对值与测试 NLL 绝对差；记录每方向明细、`total_max_relative_difference`、`all_finite`、`error`。不得将该项作为放宽或修改恢复阈值的依据。

## 7. 总体门与失败语义

- 每组 `(truth_name, d)` 固定 5 个 seed；`D1_REC_MIN_SEED_FRAC=0.8`，即至少 `ceil(0.8 * 5) = 4` 个 seed 的 `recovery_pass=true`。
- 总体门（全部为真才 `all_ok=true`）：
  - `p0_prerequisite_ok`：P0 前置校验全真；
  - `protocol_ok`：D1 协议 schema、canonical body SHA、文件存在与冻结常量/文档 SHA 校验全真；
  - `complete_all_records`：`90` 条唯一 `(truth, d, seed)` 记录完整；
  - `all_fit_numeric_ok`、`fd_all_ok`、`mode_all_ok`、`kkt_all_ok`、`finite_all_ok`：所有记录的对应数值/有限性门全真；
  - `all_groups_complete`：所有 `6 × 3 = 18` 组种子齐全；
  - `recovery_fraction_all_ok`：所有组的恢复通过比例满足 `≥4/5`；
  - `all_ok`：以上全部为真。
- 任一失败都是真实审计结果：保留失败记录、非有限标记与 `gates=false`，不得改写、删除、插值、截断或替换；不得事后更改阈值或协议。

## 8. 冻结常量、输出与 schema

- 设计文档：`docs/MAGI_HG_ETGI_V2_D1_DESIGN.zh-CN.md`
- 计划文档：`docs/MAGI_HG_ETGI_V2_D1_EXPERIMENT_PLAN.zh-CN.md`
- 协议：`results/magi_hg/etgi_v2_d1_protocol.json`（schema `magi_hg.etgi_v2.d1_protocol.v1`）
- 结果：`results/magi_hg/etgi_v2_d1_synthetic.json`（schema `magi_hg.etgi_v2.d1_synthetic.v1`）
- 验证：`results/magi_hg/etgi_v2_d1_validation.json`（schema `magi_hg.etgi_v2.d1_validation.v1`）
- 评分：`results/magi_hg/etgi_v2_d1_score.json`（schema `magi_hg.etgi_v2.d1_score.v1`）
- 模块：`experiments/magi_hg_round/etgi_v2_d1_common.py`、`etgi_v2_d1_synthetic.py`、`etgi_v2_d1_validation.py`、`etgi_v2_d1_score.py`；冻结脚本：`scripts/magi_hg_etgi_v2_d1_freeze_protocol.py`。

所有 D1 文档必须携带以下布尔/字符串声明：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`、`p1_authorized=false`、`p2_authorized=false`、`p1_p2_executed=false`、`v1_preserved_failed=true`，并保留 `same_mice_caveat`、`g_dev_caveat`。

D1 协议必须记录：D1 design/plan SHA、P0 冻结文件 SHA 与 P0 score/validation 状态摘要、v1 固定 pin、全部 D1 常量（truth/dim/seed/T/M/test_T/GH/seed prefixes/perturbation/thresholds）、输出路径、门顺序与合规声明；`protocol_sha256` 为排除自身字段后的 canonical body SHA，文件 SHA 单独记录。

## 9. 不做的事

- 不运行或授权 P1/P2；
- 不做真实面板联合拟合，不触碰真实动物/探针数据；
- 不生成 C2-v2、E、F、G 产物；
- 不做 promotion，不改写任何 v1 或 P0 冻结文件；
- D1 结束后停止，除非获得新的独立授权与对应冻结协议。
